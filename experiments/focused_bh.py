"""E21: Focused BH with one discovery per cluster, under shuffled labels and on the real labels.

Every gene is tested once, as in E20b. Focused BH (Katsevich, Sabatti & Bogomolov 2023) keeps one gene per cluster, the
lead gene (smallest p-value), while it chooses the p-value threshold t, so the FDR holds for the kept list. Two versions
of the expected number of false discoveries at t:
- Focused BH: (number of genes) × t, the paper's main version;
- Permutation Focused BH: the mean number of clusters hit under shuffled labels (no proof of FDR control).

With shuffled labels every discovery is false: error rate, share of false discoveries, burst size, against E20b's TreeBH.
On the real labels: the redundancy of the discovery lists (Top-K NNR, redundancy reduction).

Spec: docs/research_log.md, E21; definitions: docs/stages/3_test.md, "Focused BH (E21)".
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd

from datasets.catalog import COHORTS
from evaluation.clustering import inflation, redundancy_reduction
from evaluation.correction import p_value_cdf
from evaluation.selection import set_redundancy
from experiments import grouped_testing
from experiments.global_null import ALPHA, BATCH, N_SHUFFLES, QQ_EDGES, verdict
from experiments.grouped_testing import (GROUPINGS, KEYS, LINKAGE, RANDOM, TESTS, TWO_LEVEL, compare, prepare_cohort,
                                         summarise)
from experiments.nested_prediction import CORES
from methods.clustering.aggregation import standardized_ranks
from methods.correction import (cluster_leads, focused_bh, focused_bh_permutation, simes, step_up, tree_bh,
                                tree_bh_2_level)
from reporting.plots import (plot_burst_size, plot_false_discovery_density, plot_false_rejection_tail, plot_global_null,
                             plot_redundancy_summary, plot_topk_redundancy_curves)

FOCUSED, PERMUTATION = "Focused BH", "Permutation Focused BH"
PROCEDURES = ("TreeBH", FOCUSED, PERMUTATION)  # display order
TOP_K = (10, 20, 50, 100, 200, 500, 1000)
PRIMARY_K = 50
EXPERIMENT = replace(grouped_testing.EXPERIMENT, name="focused_bh")


def tree_clusters(p, name, groupings, parents):
    """The clusters that TreeBH and TreeBH 2-level select.

    Args:
        p: P-value per gene.
        name: Grouping name.
        groupings, parents: Output of prepare_cohort.

    Returns:
        Dict procedure -> (boolean mask of the clusters, number of genes kept).
    """
    (groups, sizes), order = groupings[name], np.argsort(p)
    P = simes(p, order, groups, sizes)
    selected = np.zeros(len(sizes), dtype=bool)
    selected[step_up(P, ALPHA)] = True
    level = np.full(len(sizes), ALPHA * selected.sum() / len(sizes))
    found = {"TreeBH": (selected, tree_bh(p, order, groups, sizes, selected, level).sum())}
    if name in TWO_LEVEL:
        _, _, selected, genes = tree_bh_2_level(p, order, groups, sizes, P, *parents[name], ALPHA)
        found["TreeBH 2-level"] = selected, genes.sum()
    return found


def list_redundancy(X, genes):
    """Redundancy of one discovery list: NNR and λ of its Top-K, and λ of the whole list.

    Args:
        X: Samples × genes csc matrix.
        genes: The listed genes, in increasing order of p.

    Returns:
        List of dicts (measure, K, value, chance): NNR and Top-K λ per K with at least K genes, then λ of the whole list
        (K = its length; NaN for fewer than two genes).
    """
    rows = []
    ranks = standardized_ranks(X[:, genes].toarray()) if len(genes) else np.empty((X.shape[0], 0))
    for k in TOP_K:
        if len(genes) >= k:
            nnr, chance = set_redundancy(X, genes[:k])
            rows += [dict(measure="NNR", K=k, value=nnr, chance=chance),
                     dict(measure="Top-K lambda", K=k, value=inflation(ranks[:, :k]), chance=1.)]
    return rows + [dict(measure="lambda", K=len(genes), value=inflation(ranks), chance=1.)]


def cohort_task(dataset, experiment):
    """Focused BH with every grouping and test on every label row of one cohort, and the redundancy of the lists found on
    the real labels.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        counts (one row per grouping, test, version, level and shuffle: V false discoveries among n_units), real (the
        discoveries of every procedure on the real labels), redundancy (per list on the real labels: NNR at each K, λ).
    """
    start = time.time()
    X, Y, groupings, parents = prepare_cohort(dataset, experiment)
    by_gene = X.tocsc()
    n_rows, n_genes = len(Y), X.shape[1]

    counts, real, redundancy = [], [], []
    for test_name, prepare in TESTS.items():
        test_start = time.time()
        test = prepare(X, workers=experiment.workers)
        V = {(name, version, level): np.zeros(n_rows, dtype=int)
             for name in GROUPINGS for version in (FOCUSED, PERMUTATION) for level in ("clusters", "genes")}
        # Clusters with a gene at or below each threshold; for Identity these are the genes
        hits = {name: np.zeros((n_rows, len(QQ_EDGES)), dtype=np.int64) for name in GROUPINGS}
        thresholds = {}
        for first in range(0, n_rows, BATCH):
            for row, p in enumerate(test(Y[first:first + BATCH]), start=first):
                for name, (groups, sizes) in groupings.items():
                    leads = cluster_leads(p, groups, len(sizes))
                    hits[name][row] = p_value_cdf(leads, QQ_EDGES)
                    t = focused_bh(leads, n_genes, ALPHA)
                    V[name, FOCUSED, "clusters"][row] = np.count_nonzero(leads <= t)
                    V[name, FOCUSED, "genes"][row] = np.count_nonzero(p <= t)
                    thresholds[name, FOCUSED] = t  # the last row stays: the real labels
        # Permutation version. Reference: all shuffles; for the real labels, the shuffles and the real labels
        for name in GROUPINGS:
            expected = np.tile(hits[name][:-1].mean(axis=0), (n_rows, 1))
            expected[-1] = hits[name].mean(axis=0)
            t = focused_bh_permutation(hits[name], expected, QQ_EDGES, ALPHA)
            at_t = np.searchsorted(QQ_EDGES, t)
            for level, table in (("clusters", hits[name]), ("genes", hits["Identity"])):
                V[name, PERMUTATION, level] = np.where(t > 0, table[np.arange(n_rows), at_t], 0)
            thresholds[name, PERMUTATION] = t[-1]

        # Real labels: p holds their p-values after the loop
        order = np.argsort(p, kind="stable")
        for name, (groups, sizes) in groupings.items():
            lead_genes = order[np.unique(groups[order], return_index=True)[1]]  # first gene of each cluster in order
            found = tree_clusters(p, name, groupings, parents)
            for version in (FOCUSED, PERMUTATION):
                t = thresholds[name, version]
                found[version] = p[lead_genes] <= t, np.count_nonzero(p <= t)
            for procedure, (selected, genes_found) in found.items():
                key = dict(dataset=dataset, method=name, test=test_name, procedure=procedure)
                real += [dict(**key, level="clusters", n_units=len(sizes), discoveries=np.count_nonzero(selected)),
                         dict(**key, level="genes", n_units=n_genes, discoveries=genes_found)]
                if name != RANDOM:
                    genes = lead_genes[selected]
                    genes = genes[np.argsort(p[genes], kind="stable")]
                    redundancy += [dict(**key, **row) for row in list_redundancy(by_gene, genes)]
        counts += [pd.DataFrame(dict(dataset=dataset, method=name, test=test_name, procedure=version, level=level,
                                     n_units=n_genes if level == "genes" else len(groupings[name][1]),
                                     shuffle=np.arange(N_SHUFFLES), V=values[:N_SHUFFLES]))
                   for (name, version, level), values in V.items()]
        print(f"{dataset} {test_name}: {time.time() - test_start:.0f} s", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{dataset}: {time.time() - start:.0f} s, peak {peak:.1f} GB", flush=True)
    return pd.concat(counts, ignore_index=True), pd.DataFrame(real), pd.DataFrame(redundancy)


def paired_tests(summary):
    """The pre-specified comparisons over the cohorts, per test. F2: share of false clusters, Permutation Focused BH against
    TreeBH, for our two clusterings. F3: log10 burst size in clusters, average linkage against random clusters,
    Permutation Focused BH.

    Args:
        summary: Output of summarise, with TreeBH's rows.

    Returns:
        Output of compare.
    """
    ours = [LINKAGE, "Signed Bernoulli-join - bacteria"]
    rules = []
    for test in TESTS:
        wide = lambda procedure, value: summary[
            summary.test.eq(test) & summary.procedure.eq(procedure) & summary.level.eq("clusters")
            ].pivot(index="dataset", columns="method", values=value)
        burst = np.log10(wide(PERMUTATION, "burst_size"))
        rules += [("F2, false clusters", test, "TreeBH",
                   wide(PERMUTATION, "mean_share")[ours] - wide("TreeBH", "mean_share")[ours]),
                  ("F3, burst size", test, RANDOM, burst[[LINKAGE]].sub(burst[RANDOM], axis=0))]
    return compare(rules)


def checks(counts, real, tree_counts, tree_real):
    """Identities that must hold in every shuffle and on the real labels.

    Args:
        counts, real: Output of cohort_task.
        tree_counts, tree_real: The saved tables of E20b for the same cohorts.

    Returns:
        DataFrame, one row per cohort, test and check with its number of mismatches.
    """
    keys = ["dataset", "test"]
    # Real labels as one more shuffle, so every check covers them too
    stack = lambda shuffles, labels: pd.concat([shuffles, labels.rename(columns=dict(discoveries="V")).assign(
        shuffle=N_SHUFFLES)], ignore_index=True)
    new, old = stack(counts, real), stack(tree_counts, tree_real)
    bh = old[old.method.eq("Identity") & old.procedure.eq("TreeBH") & old.level.eq("genes")][[*keys, "shuffle", "V"]]
    focused = new[new.procedure.eq(FOCUSED)].merge(bh, on=[*keys, "shuffle"], how="left", suffixes=("", "_bh"))
    tree = real[real.procedure.str.startswith("TreeBH")].merge(tree_real, on=KEYS, how="left", suffixes=("", "_e20b"))
    levels = (new[~new.procedure.str.startswith("TreeBH")].assign(any=lambda t: t.V > 0)
              .groupby([*keys, "method", "procedure", "shuffle"], sort=False)["any"].agg(["min", "max"]).reset_index())
    identity, genes = focused[focused.method.eq("Identity")], focused[focused.level.eq("genes")]
    mismatches = {
        "Identity + Focused BH equals BH": identity.assign(bad=identity.V != identity.V_bh),
        "Focused BH never rejects more genes than BH": genes.assign(bad=~(genes.V <= genes.V_bh)),
        "clusters and genes are wrong in the same shuffles": levels.assign(bad=levels["min"] != levels["max"]),
        "TreeBH's lists have the sizes of E20b": tree.assign(bad=tree.discoveries != tree.discoveries_e20b)}
    return pd.concat([table.groupby(keys, sort=False).bad.sum().rename("mismatches").reset_index().assign(check=check)
                      for check, table in mismatches.items()], ignore_index=True)


def redundancy_summary(redundancy, real):
    """Top-K NNR at the primary K and redundancy reduction of the whole list, per cohort, test, grouping and procedure.

    Args:
        redundancy: Output of cohort_task.
        real: Discoveries on the real labels.

    Returns:
        DataFrame with discoveries (clusters), nnr, nnr_chance (NaN with fewer than K discoveries) and reduction: the share
        of the excess λ - 1 of plain BH's list (Identity + Focused BH) that the list removes.
    """
    keys = ["dataset", "test", "method", "procedure"]
    lam = redundancy[redundancy.measure.eq("lambda")].rename(columns=dict(value="lam"))[[*keys, "lam"]]
    nnr = (redundancy[redundancy.measure.eq("NNR") & redundancy.K.eq(PRIMARY_K)]
           .rename(columns=dict(value="nnr", chance="nnr_chance"))[[*keys, "nnr", "nnr_chance"]])
    bh = (lam[lam.method.eq("Identity") & lam.procedure.eq(FOCUSED)]
          .rename(columns=dict(lam="lam_bh"))[["dataset", "test", "lam_bh"]])
    found = real[real.level.eq("clusters")][[*keys, "discoveries"]]
    table = lam.merge(found, on=keys).merge(nnr, on=keys, how="left").merge(bh, on=["dataset", "test"], how="left")
    return table.assign(reduction=redundancy_reduction(table.lam, table.lam_bh))


def main():
    """Command line: run the missing cohorts (unless --plot-only; finished ones are kept in tables/parts), then
    summarise, check and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--processes", type=int, default=12, help="Cohorts run at once.")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, name="focused_bh_pilot" if args.pilot else EXPERIMENT.name,
                         datasets=tuple(args.datasets))
    parts = experiment.tables / "parts"
    part_name = lambda dataset, kind: parts / f"{dataset}_{kind}.csv.gz"
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        worker = replace(experiment, workers=max(1, CORES // args.processes))
        pending = [dataset for dataset in args.datasets if not part_name(dataset, "redundancy").exists()]
        print(f"{len(pending)} cohorts to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = {pool.submit(cohort_task, dataset, worker): dataset for dataset in pending}
            for future in as_completed(futures):
                for kind, table in zip(("counts", "real", "redundancy"), future.result()):  # the last marks it done
                    table.to_csv(part_name(futures[future], kind), index=False)

    # Gather the finished cohorts, with E20b's TreeBH on the same cohorts
    done = [dataset for dataset in args.datasets if part_name(dataset, "redundancy").exists()]
    counts, real, redundancy = [pd.concat([pd.read_csv(part_name(dataset, kind)) for dataset in done], ignore_index=True)
                                for kind in ("counts", "real", "redundancy")]
    tree_counts, tree_real = [pd.read_csv(grouped_testing.EXPERIMENT.tables / name).query("dataset in @done")
                              for name in ("null_counts.csv.gz", "real_labels.csv")]
    checked = checks(counts, real, tree_counts, tree_real)
    both = pd.concat([tree_counts, counts], ignore_index=True)
    summary = summarise(both)
    # The error rate is the same for clusters and genes (checked), so each procedure gets one verdict
    rates = summary[summary.level.eq("clusters")].rename(columns=dict(procedure="correction"))
    rates = rates[rates.correction.isin(PROCEDURES)]
    verdicts, tested = verdict(rates[rates.correction.ne("TreeBH")]), paired_tests(summary)
    lists = redundancy_summary(redundancy, real)
    for name, table in {"null_counts.csv.gz": counts, "real_labels.csv": real, "redundancy.csv": redundancy,
                        "redundancy_summary.csv": lists, "summary.csv": summary, "checks.csv": checked,
                        "validity.csv": verdicts, "paired_tests.csv": tested}.items():
        table.to_csv(experiment.tables / name, index=False)
    pd.set_option("display.width", 250)
    for table in (verdicts, tested, lists.groupby(["test", "procedure", "method"], sort=False)[
            ["discoveries", "nnr", "nnr_chance", "reduction"]].median().reset_index()):
        print(table.round(4).to_string(index=False), flush=True)
    print(f"checks: {len(checked)} rows, {int((checked.mismatches > 0).sum())} with mismatches", flush=True)

    plot_global_null(experiment, rates, GROUPINGS, ALPHA)
    plot_false_rejection_tail(experiment, counts.assign(panel=counts.procedure + ", " + counts.level,
                                                        share=counts.V / counts.n_units), GROUPINGS)
    genes = both[both.level.eq("genes") & both.procedure.isin(PROCEDURES)]
    plot_burst_size(experiment, genes, GROUPINGS)
    for procedure, suffix in ((FOCUSED, "_focused"), (PERMUTATION, "_permutation")):
        plot_false_discovery_density(experiment, genes[genes.procedure.eq(procedure)], GROUPINGS, procedure, suffix)
    listed = [name for name in GROUPINGS if name != RANDOM]
    curves = redundancy[redundancy.measure.eq("NNR") & redundancy.procedure.eq(PERMUTATION)]
    plot_topk_redundancy_curves(experiment, curves, listed, PERMUTATION)
    plot_redundancy_summary(experiment, lists[lists.procedure.isin(PROCEDURES)], listed, PROCEDURES, PRIMARY_K)


if __name__ == "__main__":
    main()
