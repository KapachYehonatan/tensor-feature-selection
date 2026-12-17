"""E20b: grouped testing with shared gene p-values, under shuffled labels and on the real labels.

Every gene is tested once (exact Mann-Whitney and exact two-part test). All methods share those p-values; a grouping
only decides which genes form a cluster: Identity, the two collapses, signed average linkage r = 0.7, signed
Bernoulli-join, and random clusters (average-linkage sizes, members shuffled within each bacterium). At q = 0.10:
- TreeBH, for every grouping: BH over the clusters' Simes p-values, then BH inside each selected cluster;
- TreeBH 2-level, for the three groupings with clusters inside bacteria: bacteria, clusters and genes, BH at each step.

With shuffled labels every discovery is false: error rate P(V >= 1), share of false discoveries, burst size. The
discoveries on the real labels are only counted. The first run also held ARI and the JER bound (dropped on 2026-12-16).

Spec: docs/research_log.md, E20b; definitions: docs/stages/3_test.md, "Grouped testing (E20b)".
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd

from datasets.catalog import COHORTS
from datasets.loading import load
from evaluation.correction import burst_size, label_permutations, p_value_cdf
from evaluation.selection import westfall_young
from experiments import global_null
from experiments.global_null import ALPHA, BATCH, N_SHUFFLES, QQ_EDGES, SEED, verdict
from experiments.nested_pipelines import METHODS
from experiments.nested_prediction import CORES
from experiments.runner import fit_clusters
from methods.clustering import FeatureContext
from methods.correction import simes, step_up, tree_bh, tree_bh_2_level
from methods.preprocessing import prevalence_filter
from methods.statistical_tests import mann_whitney_exact, two_part_exact
from reporting.plots import (plot_burst_size, plot_false_discovery_density, plot_false_rejection_tail, plot_global_null,
                             plot_qq)

TESTS = {"Mann-Whitney": mann_whitney_exact, "two-part": two_part_exact}  # in E20a: "<name> exact"
LINKAGE, RANDOM = "Signed average ρ² r = 0.7", "Random clusters"
GROUPINGS = [*METHODS, RANDOM]
TWO_LEVEL = (LINKAGE, "Signed Bernoulli-join - bacteria", RANDOM)  # clusters nested in bacteria; the others: baselines
PROCEDURES = {"TreeBH": ("clusters", "genes"), "TreeBH 2-level": ("clusters", "genes", "bacteria")}  # with its levels
VARIANTS = [(name, "TreeBH") for name in GROUPINGS] + [(name, "TreeBH 2-level") for name in TWO_LEVEL]
BURST_REFERENCE = 1 / (1 - ALPHA) ** 2  # mean number of false discoveries of BH given at least one, independent genes
KEYS = ["dataset", "method", "test", "procedure", "level"]
EXPERIMENT = replace(global_null.EXPERIMENT, name="grouped_testing")


def shuffle_within(labels, blocks, seed=SEED):
    """Random clusters: the labels shuffled among the genes of each block (bacterium), so every cluster keeps its size
    and its bacterium.

    Args:
        labels: Cluster label per gene.
        blocks: Block per gene.
        seed: Random seed.

    Returns:
        Shuffled label per gene.
    """
    by_block = np.argsort(blocks, kind="stable")
    at_random = np.lexsort((np.random.default_rng(seed).random(len(labels)), blocks))
    shuffled = np.empty_like(labels)
    shuffled[by_block] = labels[at_random]
    return shuffled


def prepare_cohort(dataset, experiment):
    """The genes, label rows and groupings of one cohort (shared with E21).

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        X (samples × genes, csr), Y (label rows × samples: the shuffles, then the real labels), groupings (name ->
        cluster 0..m-1 per gene, genes per cluster), parents (two-level groupings: name -> bacterium 0..B-1 per
        cluster, clusters per bacterium).
    """
    data = load(dataset)
    rows = np.arange(len(data.y))
    kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
    context = FeatureContext(axes=data.feature_axes[kept])
    # The real labels are the last row, left out of every null summary
    Y = label_permutations(data.y, dataset + "/full_data", N_SHUFFLES, SEED)
    Y = np.vstack([Y, np.asarray(data.y, dtype=Y.dtype)[None, :]])

    # Groupings on all samples (label-free)
    labels = {name: fit_clusters(data, "full", rows, kept, clustering, context, experiment)[0][:, column]
              for name, (clustering, column) in METHODS.items()}
    labels[RANDOM] = shuffle_within(labels[LINKAGE], context.axes[:, 0])
    groupings = {}
    for name in GROUPINGS:
        groups = np.unique(labels[name], return_inverse=True)[1]
        groupings[name] = groups, np.bincount(groups)
    bacteria = np.unique(context.axes[:, 0], return_inverse=True)[1]
    parents = {}
    for name in TWO_LEVEL:
        groups, sizes = groupings[name]
        parent = np.empty(len(sizes), dtype=int)
        parent[groups] = bacteria
        assert np.array_equal(parent[groups], bacteria), f"{name}: a cluster spans several bacteria"
        parents[name] = parent, np.bincount(parent)
    return data.X[:, kept].tocsr(), Y, groupings, parents


def cohort_task(dataset, experiment):
    """Every grouping, procedure and test on every label row of one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        counts (one row per grouping, test, procedure, level and shuffle: V false discoveries among n_units), qq (per
        grouping, test and procedure: null p-values at or below each QQ edge, of the clusters for TreeBH and of the
        bacteria for TreeBH 2-level), real (per grouping, test, procedure and level: the discoveries on the real labels).
    """
    start = time.time()
    X, Y, groupings, parents = prepare_cohort(dataset, experiment)
    n_genes, n_rows = X.shape[1], N_SHUFFLES + 1

    counts, qq, real = [], [], []
    for test_name, prepare in TESTS.items():
        test_start = time.time()
        test = prepare(X, workers=experiment.workers)
        V = {(*variant, level): np.zeros(n_rows, dtype=int) for variant in VARIANTS for level in PROCEDURES[variant[1]]}
        below = {variant: np.zeros(len(QQ_EDGES), dtype=np.int64) for variant in VARIANTS}
        for first in range(0, n_rows, BATCH):
            for row, p in enumerate(test(Y[first:first + BATCH]), start=first):
                order = np.argsort(p)
                for name, (groups, sizes) in groupings.items():
                    # TreeBH
                    P = simes(p, order, groups, sizes)
                    hits = step_up(P, ALPHA)
                    selected = np.zeros(len(sizes), dtype=bool)
                    selected[hits] = True
                    level = np.full(len(sizes), ALPHA * len(hits) / len(sizes))
                    V[name, "TreeBH", "clusters"][row] = len(hits)
                    V[name, "TreeBH", "genes"][row] = tree_bh(p, order, groups, sizes, selected, level).sum()
                    if row < N_SHUFFLES:
                        below[name, "TreeBH"] += p_value_cdf(P, QQ_EDGES)
                    # TreeBH 2-level
                    if name in TWO_LEVEL:
                        Q, n_bacteria, kept_clusters, kept_genes = tree_bh_2_level(p, order, groups, sizes, P,
                                                                                   *parents[name], ALPHA)
                        V[name, "TreeBH 2-level", "bacteria"][row] = n_bacteria
                        V[name, "TreeBH 2-level", "clusters"][row] = np.count_nonzero(kept_clusters)
                        V[name, "TreeBH 2-level", "genes"][row] = kept_genes.sum()
                        if row < N_SHUFFLES:
                            below[name, "TreeBH 2-level"] += p_value_cdf(Q, QQ_EDGES)

        for name, procedure in VARIANTS:
            units = dict(bacteria=len(parents[LINKAGE][1]), clusters=len(groupings[name][1]), genes=n_genes)
            variant = dict(dataset=dataset, method=name, test=test_name, procedure=procedure)
            for level in PROCEDURES[procedure]:
                values = V[name, procedure, level]
                key = dict(**variant, level=level, n_units=units[level])
                counts.append(pd.DataFrame(dict(**key, shuffle=np.arange(N_SHUFFLES), V=values[:N_SHUFFLES])))
                real.append(dict(**key, discoveries=values[-1]))
            tested = units["clusters" if procedure == "TreeBH" else "bacteria"]
            qq.append(pd.DataFrame(dict(**variant, edge=QQ_EDGES, at_or_below=below[name, procedure],
                                        total=N_SHUFFLES * tested)))
        print(f"{dataset} {test_name}: {time.time() - test_start:.0f} s", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{dataset}: {time.time() - start:.0f} s, peak {peak:.1f} GB", flush=True)
    return pd.concat(counts, ignore_index=True), pd.concat(qq, ignore_index=True), pd.DataFrame(real)


def summarise(counts):
    """Shuffled labels, per cohort, grouping, test, procedure and level: error rate (M1), mean share of false
    discoveries (M2), burst size (M3) and the largest number of false discoveries.

    Args:
        counts: One row per method and shuffle.

    Returns:
        DataFrame with the columns rate, mean_share, burst_size, max_V.
    """
    rows = []
    for key, part in counts.groupby(KEYS, sort=False):
        V = part.V.to_numpy()
        rows.append(dict(zip(KEYS, key), n_units=part.n_units.iloc[0], rate=np.mean(V > 0),
                         mean_share=V.mean() / part.n_units.iloc[0],
                         burst_size=burst_size(V, BURST_REFERENCE), max_V=V.max()))
    return pd.DataFrame(rows)


def paired_tests(summary):
    """The pre-specified comparisons over the cohorts, per test (two-sided paired sign-flip tests, Westfall-Young
    adjusted where several groupings share one rule).

    D2: false genes of TreeBH, each grouping against Identity. D3: log10 burst size of TreeBH in clusters, average
    linkage against random clusters. T2: false genes, TreeBH 2-level against TreeBH for the same grouping. T3: as D3,
    for TreeBH 2-level. D2, D3 and T3 pass if the result is "lower".

    Args:
        summary: Output of summarise.

    Returns:
        DataFrame, one row per rule, test and comparison.
    """
    others = [name for name in GROUPINGS if name != "Identity"]
    rules = []
    for test in TESTS:
        wide = lambda procedure, level, value: summary[
            summary.test.eq(test) & summary.procedure.eq(procedure) & summary.level.eq(level)
            ].pivot(index="dataset", columns="method", values=value)
        share, share_2_level = [wide(procedure, "genes", "mean_share") for procedure in PROCEDURES]
        burst, burst_2_level = [np.log10(wide(procedure, "clusters", "burst_size")) for procedure in PROCEDURES]
        rules += [
            ("D2, false genes", test, "Identity", share[others].sub(share["Identity"], axis=0)),
            ("D3, burst size", test, RANDOM, burst[[LINKAGE]].sub(burst[RANDOM], axis=0)),
            ("T2, false genes, 2-level", test, "TreeBH", share_2_level[list(TWO_LEVEL)] - share[list(TWO_LEVEL)]),
            ("T3, burst size, 2-level", test, RANDOM, burst_2_level[[LINKAGE]].sub(burst_2_level[RANDOM], axis=0))]
    return compare(rules)


def compare(rules):
    """Two-sided paired sign-flip tests over the cohorts, Westfall-Young adjusted within each rule and test.

    Args:
        rules: List of (rule, test, baseline, differences), differences a cohorts × methods DataFrame.

    Returns:
        DataFrame, one row per rule, test and method, with the result "lower", "higher" or "no difference".
    """
    rows = []
    for rule, test, baseline, differences in rules:
        differences = differences.dropna()  # a cohort without any false discovery has no burst size
        raw_p, adjusted = westfall_young(differences.to_numpy())
        for method, p, p_adjusted in zip(differences, raw_p, adjusted):
            difference = differences[method]
            result = "no difference" if p_adjusted >= .05 else "lower" if difference.mean() < 0 else "higher"
            rows.append(dict(rule=rule, test=test, method=method, baseline=baseline, n_cohorts=len(difference),
                             mean_difference=difference.mean(), median_difference=difference.median(),
                             cohorts_lower=int(np.sum(difference < 0)), raw_p=p, adjusted_p=p_adjusted,
                             result=result))
    return pd.DataFrame(rows).sort_values("rule", kind="stable")


def checks(counts, real):
    """Reproduction of E20a (Identity with BH: every shuffle and the real labels), and the identity that all levels of
    a procedure have a false discovery in exactly the same shuffles.

    Args:
        counts: One row per method and shuffle.
        real: One row per cohort and method on the real labels.

    Returns:
        DataFrame, one row per cohort, test and check with its number of mismatches.
    """
    tables, keys = global_null.EXPERIMENT.tables, ["dataset", "test"]
    old_counts, old_real = [
        table[table.method.eq("Identity") & table.correction.eq("BH") & table.test.str.endswith(" exact")]
        .assign(test=lambda t: t.test.str.removesuffix(" exact"))
        for table in (pd.read_csv(tables / "null_counts.csv.gz"), pd.read_csv(tables / "real_labels.csv"))]
    identity_counts, identity_real = [table[table.method.eq("Identity") & table.procedure.eq("TreeBH")]
                                      for table in (counts, real)]
    shuffles = identity_counts.merge(old_counts[[*keys, "shuffle", "R"]], on=[*keys, "shuffle"], how="left")
    labels = identity_real.merge(old_real[[*keys, "R"]], on=keys, how="left")
    levels = (counts.assign(any=counts.V > 0).groupby([*keys, "method", "procedure", "shuffle"], sort=False)["any"]
              .agg(["min", "max"]).reset_index())
    mismatches = {
        "Identity + TreeBH equals E20a's BH, shuffles": shuffles.assign(bad=shuffles.V != shuffles.R),
        "Identity + TreeBH equals E20a's BH, real labels": labels.assign(bad=labels.discoveries != labels.R),
        "all levels are wrong in the same shuffles": levels.assign(bad=levels["min"] != levels["max"])}
    return pd.concat([table.groupby(keys, sort=False).bad.sum().rename("mismatches").reset_index().assign(check=check)
                      for check, table in mismatches.items()], ignore_index=True)


def main():
    """Command line: run the missing cohorts (unless --plot-only; finished ones are kept in tables/parts), then
    summarise, check and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--processes", type=int, default=12, help="Cohorts run at once.")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, name="grouped_testing_pilot" if args.pilot else EXPERIMENT.name,
                         datasets=tuple(args.datasets))
    parts = experiment.tables / "parts"
    part_name = lambda dataset, kind: parts / f"{dataset}_{kind}.csv.gz"
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        worker = replace(experiment, workers=max(1, CORES // args.processes))
        pending = [dataset for dataset in args.datasets if not part_name(dataset, "real").exists()]
        print(f"{len(pending)} cohorts to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = {pool.submit(cohort_task, dataset, worker): dataset for dataset in pending}
            for future in as_completed(futures):
                counts, qq, real = future.result()
                counts.to_csv(part_name(futures[future], "counts"), index=False)
                qq.to_csv(part_name(futures[future], "qq"), index=False)
                real.to_csv(part_name(futures[future], "real"), index=False)  # last: marks the cohort as done

    # Gather the finished cohorts, then summarise
    done = [dataset for dataset in args.datasets if part_name(dataset, "real").exists()]
    counts, qq, real = [pd.concat([pd.read_csv(part_name(dataset, kind)) for dataset in done], ignore_index=True)
                        for kind in ("counts", "qq", "real")]
    summary, checked = summarise(counts), checks(counts, real)
    # The error rate is the same at all levels (checked), so each procedure gets one verdict
    rates = summary[summary.level.eq("clusters")].rename(columns=dict(procedure="correction"))
    verdicts, tested = verdict(rates), paired_tests(summary)
    for name, table in {"null_counts.csv.gz": counts, "qq.csv.gz": qq, "real_labels.csv": real, "summary.csv": summary,
                        "checks.csv": checked, "validity.csv": verdicts, "paired_tests.csv": tested}.items():
        table.to_csv(experiment.tables / name, index=False)
    pd.set_option("display.width", 250)
    for table in (verdicts, tested):
        print(table.round(4).to_string(index=False), flush=True)
    print(f"checks: {len(checked)} rows, {int((checked.mismatches > 0).sum())} with mismatches", flush=True)

    plot_global_null(experiment, rates, GROUPINGS, ALPHA)
    plot_false_rejection_tail(experiment, counts.assign(panel=counts.procedure + ", " + counts.level,
                                                        share=counts.V / counts.n_units), GROUPINGS)
    plot_qq(experiment, qq[qq.procedure.eq("TreeBH")], GROUPINGS, "clusters (Simes p-values) of each grouping")
    plot_qq(experiment, qq[qq.procedure.eq("TreeBH 2-level")], TWO_LEVEL,
            "bacteria (Simes over their clusters) of each grouping", "_2_level")
    genes = counts[counts.level.eq("genes")]
    plot_burst_size(experiment, genes, GROUPINGS)
    plot_false_discovery_density(experiment, genes[genes.procedure.eq("TreeBH")], GROUPINGS)
    # The 2-level variants next to the baselines, which have TreeBH only
    plot_false_discovery_density(
        experiment, genes[genes.procedure.eq("TreeBH 2-level") | ~genes.method.isin(TWO_LEVEL)], GROUPINGS,
        "TreeBH 2-level (baselines: TreeBH)", "_2_level")


if __name__ == "__main__":
    main()
