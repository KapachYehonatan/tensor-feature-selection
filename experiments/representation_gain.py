"""E14: representation gain. Is the column that represents a raw feature more strongly associated with y than the
raw feature itself? Medoid against mean aggregation, for 5 clustering methods, on the full data of 16 cohorts
(cached partitions). Statistics: AUROC effect and balanced information, centred on the 20 E13 label permutations.

Spec and decision rule: docs/research_log.md, E14.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from datasets.catalog import REAL_DATASETS
from evaluation.selection import marginal_statistics, representation_gain, set_summaries
from experiments.marginal_summaries import CORES, EXPERIMENT as E13, N_PERMUTATIONS
from experiments.merge_criterion import holm
from experiments.parallel import scope_data
from experiments.runner import fit_clusters
from methods.clustering import FeatureContext, represent
from methods.clustering.aggregation import mean, medoid
from reporting.plots import plot_representation_gain

EXPERIMENT = replace(E13, name="representation_gain")
STATISTICS = ("auroc", "information")
AGGREGATIONS = {"medoid": medoid, "mean": mean}
SIZE_BINS = {"all": (2, np.inf), "2-20": (2, 21), "21-1000": (21, 1001), ">1000": (1001, np.inf)}
DEVELOPMENT = ("JoS_2022", "QinJ_2012")  # motivated the question: reported, not used in the decision
MIN_RELATIVE = .10  # smallest median relative gain that counts
WEIGHTINGS = ("feature", "cluster")  # D (E14): each raw feature once; D'' (E14b): each cluster once


def scored(X, labels, rows, aggregation, Y, workers):
    """Effects of the represented columns on all label rows, the real-label p-values, and each feature's column.

    Args:
        X: Samples × kept features.
        labels: Cluster label of each kept feature.
        rows: Fitting rows of the aggregation (all samples).
        aggregation: medoid or mean.
        Y: Label rows (real first, then permutations).
        workers: Threads.

    Returns:
        effects (statistic -> rows × columns), p-values (statistic -> columns), column of each feature (-1 if its
        cluster column was dropped as constant).
    """
    Z, ids = represent(X, labels, rows, aggregation)
    test = marginal_statistics(Z, workers)
    effects, _ = test(Y, p_values=False, ks=False)
    _, p = test(Y[0], ks=False)
    column_of = pd.Series(np.arange(len(ids)), index=ids).reindex(labels).fillna(-1).to_numpy().astype(int)
    return effects, {name: p[name][0] for name in STATISTICS}, column_of


def cohort_rows(dataset, experiment):
    """Representation gain and per-column summaries of every method and aggregation on one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment.

    Returns:
        Gain rows, summary rows.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, -1, experiment)
    X = data.X[:, kept].tocsr()
    context = FeatureContext(axes=data.feature_axes[kept])
    rows = np.arange(len(data.y))
    rng = np.random.default_rng(experiment.seed)  # the E13 permutations: the first is E13's null check
    permutations = np.array([rng.permutation(data.y) for _ in range(N_PERMUTATIONS + 1)])[1:]
    Y = np.vstack((data.y, permutations))
    identity, *methods = experiment.methods

    # The raw features themselves (Identity: one column per kept feature)
    identity_labels = fit_clusters(data, scope, train, kept, identity.clustering, context, experiment)[0]
    own, _, own_column = scored(X, identity_labels[:, identity.level], rows, medoid, Y, experiment.workers)

    gains, summaries = [], []
    for method in methods:
        labels = fit_clusters(data, scope, train, kept, method.clustering, context, experiment)[0][:, method.level]
        size = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy()
        for name, aggregation in AGGREGATIONS.items():
            effects, p, column_of = scored(X, labels, rows, aggregation, Y, experiment.workers)
            valid = (column_of >= 0) & (own_column >= 0)
            for statistic in STATISTICS:
                own_effects = own[statistic][:, own_column[valid]]
                for size_bin, (low, high) in SIZE_BINS.items():
                    members = (size[valid] >= low) & (size[valid] < high)
                    if not members.any():
                        continue
                    for weighting in WEIGHTINGS:
                        gains.append(dict(dataset=dataset, method=method.name, aggregation=name,
                                          statistic=statistic, cluster_size=size_bin, weighting=weighting,
                                          **representation_gain(own_effects, effects[statistic], column_of[valid],
                                                                members, per_cluster=weighting == "cluster")))
                summaries.append(dict(dataset=dataset, method=method.name, aggregation=name, statistic=statistic,
                                      n_columns=effects[statistic].shape[1],
                                      **set_summaries(effects[statistic][0], effects[statistic][1:], p[statistic])))
    print(f"{dataset}: {time.time() - start:.0f} s", flush=True)
    return gains, summaries


def relative(table):
    """Relative gain (represented / own - 1), only where the own excess is above 2 null SD.

    Args:
        table: Gain rows.

    Returns:
        Series of relative gains (NaN where the own excess is within noise).
    """
    return (table.represented / table.own - 1).where(table.own > 2 * table.own_null_sd)


def decision_table(gains, weighting):
    """Apply the E14 rule per method on the decision cohorts (AUROC effect, all clusters of >= 2 members).

    Mean strengthens: Wilcoxon on D_mean, Holm over the methods, p < 0.05, median relative gain >= +10%.
    Mean beats medoid: Wilcoxon on D_mean - D_medoid, Holm, p < 0.05, median of
    (represented_mean - represented_medoid) / own >= +10%.

    Args:
        gains: All gain rows.
        weighting: "feature" (D, E14) or "cluster" (D'', E14b).

    Returns:
        The decision table.
    """
    part = gains[gains.statistic.eq("auroc") & gains.cluster_size.eq("all") & gains.weighting.eq(weighting)
                 & ~gains.dataset.isin(DEVELOPMENT)]
    wide = part.pivot_table(index=["method", "dataset"], columns="aggregation",
                            values=["gain", "represented", "own", "own_null_sd"])
    rows = []
    for method, cohort in wide.groupby(level="method"):
        gain_mean, gain_medoid = cohort["gain"]["mean"], cohort["gain"]["medoid"]
        own, noise = cohort["own"]["mean"], cohort["own_null_sd"]["mean"]
        signal = own > 2 * noise
        rows.append(dict(weighting=weighting, method=method, n_cohorts=len(cohort), n_cohorts_with_signal=int(signal.sum()),
                         strengthen_p=wilcoxon(gain_mean).pvalue,
                         strengthen_median_relative=(gain_mean / own)[signal].median(),
                         beats_medoid_p=wilcoxon(gain_mean - gain_medoid).pvalue,
                         beats_medoid_median_relative=((gain_mean - gain_medoid) / own)[signal].median(),
                         medoid_median_relative=(gain_medoid / own)[signal].median()))
    decision = pd.DataFrame(rows)
    for claim in ("strengthen", "beats_medoid"):
        decision[f"{claim}_holm_p"] = holm(decision[f"{claim}_p"].to_numpy())
        decision[claim] = (decision[f"{claim}_holm_p"].lt(.05)
                           & decision[f"{claim}_median_relative"].ge(MIN_RELATIVE))
    return decision


def main():
    """Command line: score the cohorts (unless --plot-only), decide, draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(REAL_DATASETS), help="Cohorts (default: all 16).")
    parser.add_argument("--processes", type=int, default=6, help="Cohorts scored at once.")
    parser.add_argument("--plot-only", action="store_true", help="Decide and redraw from saved tables.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    tables = experiment.tables
    if not args.plot_only:
        processes = min(args.processes, len(args.datasets))
        worker = replace(experiment, workers=max(1, CORES // processes))
        with ProcessPoolExecutor(processes) as pool:
            results = list(pool.map(cohort_rows, args.datasets, [worker] * len(args.datasets)))
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row for gains, _ in results for row in gains]).to_csv(tables / "representation_gain.csv",
                                                                            index=False)
        pd.DataFrame([row for _, summaries in results for row in summaries]).to_csv(
            tables / "set_summaries_mean.csv", index=False)
    gains = pd.read_csv(tables / "representation_gain.csv")
    gains["relative_gain"] = relative(gains)
    if set(REAL_DATASETS) <= set(gains.dataset):
        decision = pd.concat([decision_table(gains, weighting) for weighting in WEIGHTINGS])
        decision.to_csv(tables / "decision.csv", index=False)
        pd.set_option("display.width", 250)
        print(decision.round(4).to_string(index=False), flush=True)
    for weighting in WEIGHTINGS:
        plot_representation_gain(experiment, gains[gains.weighting.eq(weighting)],
                                 "" if weighting == "feature" else "_per_cluster")


if __name__ == "__main__":
    main()
