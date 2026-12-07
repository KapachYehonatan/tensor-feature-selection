"""E16: signed against unsigned average linkage at r = 0.7. Do the partitions differ, does the unsigned partition put
anticorrelated features in one cluster, and what do the stage 1 metrics say? Full data of 16 cohorts plus fold_0 of
JoS_2022 and QinJ_2012; the unsigned partitions come from the cache (E11b).

Spec and decision rule: docs/research_log.md, E16.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from datasets.catalog import REAL_DATASETS
from evaluation.clustering import member_mean_correlation
from experiments.parallel import scope_data
from experiments.pipeline_comparison import stage1_metrics
from experiments.runner import Experiment, fit_clusters
from methods.clustering import AverageLinkage, FeatureContext, SignedAverageLinkage
from methods.clustering.aggregation import cluster_members, standardized_ranks

LEVEL = .7
UNSIGNED, SIGNED = AverageLinkage(level=LEVEL), SignedAverageLinkage(level=LEVEL)
NAMES = {UNSIGNED: "Average ρ² - bacteria, r = 0.7", SIGNED: "Signed average ρ² - bacteria, r = 0.7"}
SCOPES = [(dataset, -1) for dataset in REAL_DATASETS] + [("JoS_2022", 0), ("QinJ_2012", 0)]
CORES = 90
EXPERIMENT = Experiment("signed_average_linkage", REAL_DATASETS, methods=(), workers=12)


def negative_pairs(X, labels, block=2000):
    """Member pairs with a negative Spearman correlation, over all clusters of at least two members.

    Args:
        X: Samples × features (the fitting rows).
        labels: Cluster label per feature.
        block: Members whose correlations are computed at once.

    Returns:
        Negative pairs, all member pairs, clusters with at least one negative pair.
    """
    negative = total = clusters = 0
    for members in cluster_members(labels)[1]:
        if len(members) < 2:
            continue
        ranks = standardized_ranks(X[:, members].toarray())
        found = 0
        for start in range(0, len(members), block):
            rho = ranks[:, start:start + block].T @ ranks[:, start:]
            upper = np.triu(np.ones(rho.shape, dtype=bool), k=1)  # pairs (i, j) with j after i
            found += int(np.sum((rho < 0) & upper))
        negative += found
        total += len(members) * (len(members) - 1) // 2
        clusters += found > 0
    return negative, total, clusters


def differing_features(first, second):
    """Features outside the best one-to-one overlap of the clusters of two partitions (0 if identical).

    Args:
        first, second: Cluster label per feature.

    Returns:
        Number of features.
    """
    pairs = pd.DataFrame(dict(a=first, b=second)).value_counts().reset_index(name="count")
    matched = pairs.sort_values("count", ascending=False).drop_duplicates("a").drop_duplicates("b")["count"].sum()
    return int(len(first) - matched)


def scope_row(dataset, scope_index, experiment):
    """Both partitions of one scope (the signed one fitted and cached), compared.

    Args:
        dataset: Dataset name.
        scope_index: Position in runner.scopes (-1: full data).
        experiment: The Experiment.

    Returns:
        One row of the comparison table.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, scope_index, experiment)
    context = FeatureContext(axes=data.feature_axes[kept])
    unsigned, unsigned_info = fit_clusters(data, scope, train, kept, UNSIGNED, context, experiment)
    signed, signed_info = fit_clusters(data, scope, train, kept, SIGNED, context, experiment)
    unsigned, signed = unsigned[:, 0], signed[:, 0]
    X = data.X[train][:, kept].tocsc()
    unsigned_negative, unsigned_pairs, unsigned_clusters = negative_pairs(X, unsigned)
    signed_negative, signed_pairs, signed_clusters = negative_pairs(X, signed)
    sizes = lambda labels: np.bincount(np.unique(labels, return_inverse=True)[1].ravel())
    row = dict(dataset=dataset, scope=scope, n_features=len(kept),
               clusters_unsigned=len(sizes(unsigned)), clusters_signed=len(sizes(signed)),
               largest_unsigned=int(sizes(unsigned).max()), largest_signed=int(sizes(signed).max()),
               adjusted_rand_index=adjusted_rand_score(unsigned, signed),
               differing_features=differing_features(unsigned, signed),
               negative_pairs_unsigned=unsigned_negative, member_pairs_unsigned=unsigned_pairs,
               clusters_with_negative_unsigned=unsigned_clusters,
               negative_pairs_signed=signed_negative, member_pairs_signed=signed_pairs,
               clusters_with_negative_signed=signed_clusters,
               fit_seconds_unsigned=unsigned_info.get("seconds"), fit_seconds_signed=signed_info.get("seconds"),
               peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, seconds=time.time() - start)
    print(f"{dataset}/{scope}: ARI {row['adjusted_rand_index']:.6f}, {row['differing_features']} features differ, "
          f"{unsigned_negative} negative pairs (unsigned), {time.time() - start:.0f} s", flush=True)
    return row


def member_check_row(dataset, scope_index, experiment):
    """Corrected check (E16): Spearman correlation of every cluster member with its cluster's mean column, for both
    partitions of one scope (labels from the cache).

    Args:
        dataset: Dataset name.
        scope_index: Position in runner.scopes (-1: full data).
        experiment: The Experiment.

    Returns:
        One row per partition.
    """
    data, scope, train, _, kept = scope_data(dataset, scope_index, experiment)
    context = FeatureContext(axes=data.feature_axes[kept])
    X = data.X[train][:, kept].tocsc()
    rows = []
    for clustering, name in NAMES.items():
        labels = fit_clusters(data, scope, train, kept, clustering, context, experiment)[0][:, 0]
        correlation = member_mean_correlation(X, labels)
        members = correlation[~np.isnan(correlation)]
        rows.append(dict(dataset=dataset, scope=scope, partition=name, members=len(members),
                         negative_members=int(np.sum(members < 0)), below_0_1=int(np.sum(members < .1)),
                         share_below_0_1=np.mean(members < .1), smallest=members.min(),
                         q01=np.quantile(members, .01), median=np.median(members)))
    print(f"{dataset}/{scope}: negative members {[row['negative_members'] for row in rows]}, "
          f"smallest {[round(row['smallest'], 3) for row in rows]}", flush=True)
    return rows


def main():
    """Command line: fit and compare (unless --summary-only), stage 1 metrics, print the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=5, help="Scopes run at once (fits peak at about 30 GB).")
    parser.add_argument("--summary-only", action="store_true", help="Print the summary from saved tables.")
    parser.add_argument("--member-check", action="store_true", help="Run only the corrected member check.")
    args = parser.parse_args()
    tables = EXPERIMENT.tables
    if args.member_check:
        worker = replace(EXPERIMENT, workers=max(1, CORES // args.processes))
        with ProcessPoolExecutor(args.processes) as pool:
            rows = [row for scope_rows in pool.map(member_check_row, *zip(*SCOPES), [worker] * len(SCOPES))
                    for row in scope_rows]
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tables / "member_sign_check.csv", index=False)
        pd.set_option("display.width", 250)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        return
    if not args.summary_only:
        worker = replace(EXPERIMENT, workers=max(1, CORES // args.processes))
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:  # one process per scope: clean peak
            rows = list(pool.map(scope_row, *zip(*SCOPES), [worker] * len(SCOPES)))
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tables / "partition_comparison.csv", index=False)
        stage1_metrics(EXPERIMENT, args.processes, [(clustering, {0: name}) for clustering, name in NAMES.items()])
        metrics = pd.concat([pd.read_csv(path) for path in sorted(tables.glob("clustering_metrics_*.csv"))])
        metrics.to_csv(tables / "clustering_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.read_csv(tables / "partition_comparison.csv").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
