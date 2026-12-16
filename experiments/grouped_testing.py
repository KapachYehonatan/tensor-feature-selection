"""E20b: grouped testing with shared gene p-values, under shuffled labels and on the real labels.

Every gene is tested once (exact Mann-Whitney and exact two-part test). All methods share those p-values; a grouping
only decides which genes form a cluster: Identity, the two collapses, signed average linkage r = 0.7, signed
Bernoulli-join, and random clusters (average-linkage sizes, members shuffled within each bacterium). Two procedures at
q = 0.10, each reported in clusters and in genes:
- TreeBH: BH over the clusters' Simes p-values, then BH inside each selected cluster;
- ARI: a guaranteed number of associated genes for every cluster, from the permutation-calibrated Simes template.

With shuffled labels every discovery is false: error rate P(V >= 1), share of false discoveries, burst size. On the real
labels: the discoveries guaranteed by the JER bound.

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
from methods.correction import guaranteed_genes, jer_bound, jer_calibrate, simes, simes_lambda, step_up, tree_bh
from methods.preprocessing import prevalence_filter
from methods.statistical_tests import mann_whitney_exact, two_part_exact
from reporting.plots import (plot_burst_size, plot_false_discovery_density, plot_false_rejection_tail, plot_global_null,
                             plot_guaranteed, plot_qq)

TESTS = {"Mann-Whitney": mann_whitney_exact, "two-part": two_part_exact}  # in E20a: "<name> exact"
LINKAGE, RANDOM = "Signed average ρ² r = 0.7", "Random clusters"
GROUPINGS = [*METHODS, RANDOM]
LEVELS = ("clusters", "genes")
# Mean number of false discoveries given at least one, for independent genes: BH, and ARI (simulated, both levels)
BURST_REFERENCE = {"TreeBH": 1 / (1 - ALPHA) ** 2, "ARI": 1.05}
LAMBDA_CAP = .5  # ARI keeps the gene p-values that can matter for λ up to this (E20a: at most 0.35)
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


def cohort_task(dataset, experiment):
    """Both procedures for every grouping and test on every label row of one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        counts (one row per grouping, test, procedure, level and shuffle: V false discoveries among n_units), qq (per
        grouping and test: null cluster p-values at or below each QQ edge), real (per grouping, test, procedure and
        level: the discoveries on the real labels, their JER bound and the guaranteed ones).
    """
    start = time.time()
    data = load(dataset)
    rows = np.arange(len(data.y))
    kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
    context = FeatureContext(axes=data.feature_axes[kept])
    X = data.X[:, kept].tocsr()
    n_genes = X.shape[1]
    # The real labels are the last row: they join the λ calibration bank and are left out of every null summary
    Y = label_permutations(data.y, dataset + "/full_data", N_SHUFFLES, SEED)
    Y = np.vstack([Y, np.asarray(data.y, dtype=Y.dtype)[None, :]])
    n_rows = N_SHUFFLES + 1

    # Groupings on all samples (label-free): cluster 0..m-1 per gene, genes per cluster
    labels = {name: fit_clusters(data, "full", rows, kept, clustering, context, experiment)[0][:, column]
              for name, (clustering, column) in METHODS.items()}
    labels[RANDOM] = shuffle_within(labels[LINKAGE], context.axes[:, 0])
    groupings = {}
    for name in GROUPINGS:
        groups = np.unique(labels[name], return_inverse=True)[1]
        groupings[name] = groups, np.bincount(groups)
    largest = max(sizes.max() for _, sizes in groupings.values())
    small_p = LAMBDA_CAP * largest / n_genes  # a larger gene p-value cannot change any guaranteed number

    counts, qq, real = [], [], []
    for test_name, prepare in TESTS.items():
        test_start = time.time()
        test = prepare(X, workers=experiment.workers)
        V = {(name, procedure, level): np.zeros(n_rows, dtype=int)
             for name in GROUPINGS for procedure in BURST_REFERENCE for level in LEVELS}
        gene_lambda, cluster_lambda = np.empty(n_rows), {name: np.empty(n_rows) for name in GROUPINGS}
        below = {name: np.zeros(len(QQ_EDGES), dtype=np.int64) for name in GROUPINGS}
        small = []  # per label row: the genes with a small p-value, sorted by it, and these p-values
        found = {}  # real labels: p-values of the selected clusters and of the kept genes, per grouping
        for first in range(0, n_rows, BATCH):
            for row, p in enumerate(test(Y[first:first + BATCH]), start=first):
                order = np.argsort(p)
                gene_lambda[row] = simes_lambda(p)
                n_small = np.searchsorted(p[order], small_p, side="right")
                small.append((order[:n_small].astype(np.int32), p[order[:n_small]]))
                for name, (groups, sizes) in groupings.items():
                    P = simes(p, order, groups, sizes)
                    cluster_lambda[name][row] = simes_lambda(P)
                    hits = step_up(P, ALPHA)
                    selected = np.zeros(len(sizes), dtype=bool)
                    selected[hits] = True
                    level = ALPHA * len(hits) / len(sizes)
                    genes_kept = tree_bh(p, order, groups, sizes, selected, level)
                    V[name, "TreeBH", "clusters"][row] = len(hits)
                    V[name, "TreeBH", "genes"][row] = genes_kept.sum()
                    if row < N_SHUFFLES:
                        below[name] += p_value_cdf(P, QQ_EDGES)
                    else:
                        in_list = selected[groups] & (p <= level * genes_kept[groups] / sizes[groups])
                        assert in_list.sum() == genes_kept.sum()
                        found[name] = P[hits], p[in_list]

        # ARI: λ for each half of the shuffles from the other half, and for the real labels from all rows
        half = N_SHUFFLES // 2
        lam = np.empty(n_rows)
        lam[:half] = jer_calibrate(gene_lambda[half:N_SHUFFLES], ALPHA)
        lam[half:N_SHUFFLES] = jer_calibrate(gene_lambda[:half], ALPHA)
        lam[-1] = jer_calibrate(gene_lambda, ALPHA)
        assert lam.max() <= LAMBDA_CAP, f"λ = {lam.max():.3f} needs larger gene p-values than were kept"
        for row, (genes, p) in enumerate(small):
            for name, (groups, sizes) in groupings.items():
                guaranteed = guaranteed_genes(p, np.arange(len(p)), groups[genes], len(sizes), n_genes, lam[row])
                V[name, "ARI", "clusters"][row] = np.count_nonzero(guaranteed)
                V[name, "ARI", "genes"][row] = guaranteed.sum()

        for name, (groups, sizes) in groupings.items():
            units = dict(clusters=len(sizes), genes=n_genes)
            lambdas = dict(clusters=jer_calibrate(cluster_lambda[name], ALPHA), genes=lam[-1])
            for procedure in BURST_REFERENCE:
                for index, level in enumerate(LEVELS):
                    key = dict(dataset=dataset, method=name, test=test_name, procedure=procedure, level=level,
                               n_units=units[level])
                    values = V[name, procedure, level]
                    counts.append(pd.DataFrame(dict(**key, shuffle=np.arange(N_SHUFFLES), V=values[:N_SHUFFLES])))
                    # TreeBH: discoveries minus their JER bound; every ARI discovery is already guaranteed
                    bound = (jer_bound(found[name][index], units[level], lambdas[level]) if procedure == "TreeBH"
                             else 0)
                    real.append(dict(**key, jer_lambda=lambdas[level] if procedure == "TreeBH" else lam[-1],
                                     discoveries=values[-1], jer_bound=bound, guaranteed=values[-1] - bound))
            qq.append(pd.DataFrame(dict(dataset=dataset, method=name, test=test_name, edge=QQ_EDGES,
                                        at_or_below=below[name], total=N_SHUFFLES * len(sizes))))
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
                         burst_size=burst_size(V, BURST_REFERENCE[key[3]]), max_V=V.max()))
    return pd.DataFrame(rows)


def paired_tests(summary, real):
    """The pre-specified comparisons over the cohorts, per test (paired sign-flip tests, Westfall-Young adjusted where
    several groupings share one rule).

    D2: false genes of TreeBH, each grouping against Identity (passes if lower). D3: log10 burst size of TreeBH in
    clusters, average linkage against random clusters (lower). D4: log10(1 + guaranteed genes of ARI) on the real
    labels, average linkage against random clusters (higher).

    Args:
        summary: Output of summarise.
        real: One row per cohort and method on the real labels.

    Returns:
        DataFrame, one row per rule, test and comparison.
    """
    others = [name for name in GROUPINGS if name != "Identity"]
    tree, ari = summary[summary.procedure.eq("TreeBH")], real[real.procedure.eq("ARI") & real.level.eq("genes")]
    rules = [("D2, fewer false genes", tree[tree.level.eq("genes")].assign(value=lambda t: t.mean_share), others,
              "Identity", -1),
             ("D3, smaller bursts", tree[tree.level.eq("clusters")].assign(value=lambda t: np.log10(t.burst_size)),
              [LINKAGE], RANDOM, -1),
             ("D4, signal gathered", ari.assign(value=np.log10(1 + ari.guaranteed)), [LINKAGE], RANDOM, 1)]
    rows = []
    for (rule, table, methods, baseline, sign), test in ((rule, test) for rule in rules for test in TESTS):
        wide = table[table.test.eq(test)].pivot(index="dataset", columns="method", values="value")
        # A cohort without any false discovery has no burst size
        differences = wide[methods].sub(wide[baseline], axis=0).dropna()
        raw_p, adjusted = westfall_young(differences.to_numpy())
        for method, p, p_adjusted in zip(methods, raw_p, adjusted):
            difference = differences[method]
            rows.append(dict(rule=rule, test=test, method=method, baseline=baseline, n_cohorts=len(difference),
                             mean_difference=difference.mean(), median_difference=difference.median(),
                             cohorts_in_favour=int(np.sum(sign * difference > 0)), raw_p=p, adjusted_p=p_adjusted,
                             passes=bool(p_adjusted < .05 and sign * difference.mean() > 0)))
    return pd.DataFrame(rows)


def checks(counts, real):
    """Reproduction of E20a (Identity with BH: every shuffle, the real labels and λ), and the identity that a false
    gene occurs exactly in the shuffles with a false cluster.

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
        for table in (pd.read_csv(tables / "null_counts.csv.gz"), pd.read_csv(tables / "real_data_jer.csv"))]
    identity_counts, identity_real = [table[table.method.eq("Identity") & table.procedure.eq("TreeBH")]
                                      for table in (counts, real)]
    shuffles = identity_counts.merge(old_counts[[*keys, "shuffle", "R"]], on=[*keys, "shuffle"], how="left")
    labels = identity_real.merge(old_real[[*keys, "R", "jer_bound", "jer_lambda"]], on=keys, how="left",
                                 suffixes=("", "_old"))
    any_false = (counts.assign(any=counts.V > 0)
                 .pivot(index=[*keys, "method", "procedure", "shuffle"], columns="level", values="any").reset_index())
    mismatches = {
        "Identity + TreeBH equals E20a's BH, shuffles": shuffles.assign(bad=shuffles.V != shuffles.R),
        "Identity + TreeBH equals E20a's BH, real labels": labels.assign(
            bad=(labels.discoveries != labels.R) | (labels.jer_bound != labels.jer_bound_old)),
        "λ equals E20a's": labels.assign(bad=~np.isclose(labels.jer_lambda, labels.jer_lambda_old, rtol=1e-9)),
        "a false gene iff a false cluster": any_false.assign(bad=any_false.clusters != any_false.genes)}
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
    real["fdp_bound"] = (real.jer_bound / real.discoveries).where(real.procedure.eq("TreeBH"))
    summary, checked = summarise(counts), checks(counts, real)
    # The error rate is the same at both levels (checked), so each procedure gets one verdict
    rates = summary[summary.level.eq("clusters")].rename(columns=dict(procedure="correction"))
    verdicts, tested = verdict(rates, "rate"), paired_tests(summary, real)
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
    plot_qq(experiment, qq, GROUPINGS, "clusters (Simes p-values) of each grouping")
    genes = counts[counts.level.eq("genes")]
    plot_burst_size(experiment, genes, GROUPINGS)
    plot_false_discovery_density(experiment, genes[genes.procedure.eq("TreeBH")], GROUPINGS)
    plot_guaranteed(experiment, real, GROUPINGS)


if __name__ == "__main__":
    main()
