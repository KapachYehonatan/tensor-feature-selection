"""E19: held-out Top-K feature-target metrics across feature sets (descriptive, no decision rule).

For every E18 outer fold (5 repeats × 5 folds, 15 cohorts) and feature set (Identity, Bacteria collapse, Gene
collapse, signed average linkage r = 0.7, signed Bernoulli-join - bacteria; mean aggregation), three per-column
metrics are computed on the training rows: the signed AUROC deviation, the Pearson correlation and the balanced
information of the zero / low / high bins, centred on its exact permutation expectation. The Top-K columns of each
metric are measured with the same metric on the test rows (signed metrics in the training direction), with K capped
at the set's number of columns. A second label row, permuted within the training and within the test rows, is the
null check.

All-samples pass (no CV): the same Top-K means with the partitions fitted, the columns chosen and the metrics measured
on all samples of a cohort (in-sample, as in E15).

Spec: docs/research_log.md, E19; definitions: docs/stages/2_selection.md, "Held-out Top-K metrics (E19)".
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import combinations
import argparse
import resource
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from datasets.catalog import COHORTS
from datasets.loading import load
from evaluation.selection import (HELD_OUT_METRICS, PIPELINE_K_GRID, SIGNED_METRICS, column_metrics, top_k_means,
                                  top_k_order)
from experiments import nested_pipelines
from experiments.nested_pipelines import METHODS, fold_setup
from experiments.nested_prediction import CORES, N_OUTER, SEEDS
from experiments.runner import fit_clusters
from methods.clustering import FeatureContext, represent
from methods.clustering.aggregation import mean
from methods.preprocessing import prevalence_filter
from methods.statistical_tests import nonzero_median
from reporting.plots import plot_metric_boxes

K_GRID = PIPELINE_K_GRID  # E18's grid; each K is capped at the set's number of columns
FIGURE_K = (5, 20, 100, 1000)  # the K values shown in the figures
LABELS = ("real", "permuted")
EXPERIMENT = replace(nested_pipelines.EXPERIMENT, name="heldout_top_k")  # E18's prevalence settings: cached partitions


def set_top_k(Z, train, test, Y_train, Y_test, workers):
    """Training and test Top-K means of one feature set, for every metric, label row and K.

    Args:
        Z: Samples × columns representation (all rows).
        train, test: Rows that choose the Top-K and rows that measure it (the same rows for the all-samples pass).
        Y_train, Y_test: Label rows (real, permuted) on those rows.
        workers: Threads over column chunks.

    Returns:
        DataFrame, one row per metric, label row and K.
    """
    Z = Z.tocsc()
    Z_train, Z_test = Z[train], Z[test]
    thresholds = nonzero_median(Z_train)  # bins are fixed on the training rows
    train_values = column_metrics(Z_train, Y_train, thresholds, workers)

    # The test rows are needed only for the top columns of each metric and label row
    orders = {(metric, row): top_k_order(train_values[metric][row], max(K_GRID), metric in SIGNED_METRICS)
              for metric in HELD_OUT_METRICS for row in range(len(LABELS))}
    columns = np.unique(np.concatenate(list(orders.values())))
    test_values = column_metrics(Z_test[:, columns], Y_test, thresholds[columns], workers)
    rows = []
    for (metric, row), order in orders.items():
        at = np.searchsorted(columns, order)
        k_used, train_mean, test_mean = top_k_means(train_values[metric][row][order], test_values[metric][row][at],
                                                    K_GRID, metric in SIGNED_METRICS)
        # The uncentred information of the same columns shows the bias that the centring removes
        plugin = np.nan
        if metric == "information":
            plugin = top_k_means(train_values["information_plugin"][row][order],
                                 test_values["information_plugin"][row][at], K_GRID, False)[2]
        rows.append(pd.DataFrame(dict(metric=metric, labels=LABELS[row], K=K_GRID, k_used=k_used, n_columns=Z.shape[1],
                                      train_mean=train_mean, test_mean=test_mean, test_mean_plugin=plugin)))
    return pd.concat(rows, ignore_index=True)


def fold_task(dataset, repeat, fold, experiment):
    """Training and held-out Top-K means of every feature set, metric and K on one outer fold, for the real labels
    and one permutation.

    Args:
        dataset: Dataset name.
        repeat: Repeat index (seed SEEDS[repeat]).
        fold: Outer fold index.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        DataFrame, one row per set, metric, label row and K.
    """
    start = time.time()
    data, train, test, scope, kept, context = fold_setup(dataset, repeat, fold, experiment)
    X = data.X[:, kept].tocsr()
    # Real labels, and one permutation within the training rows and within the test rows
    rng = np.random.default_rng([SEEDS[repeat], fold])
    Y_train = np.vstack((data.y[train], rng.permutation(data.y[train])))
    Y_test = np.vstack((data.y[test], rng.permutation(data.y[test])))
    tables, set_seconds = [], {}
    for name, (clustering, column) in METHODS.items():
        set_start = time.time()
        labels = fit_clusters(data, scope, train, kept, clustering, context, experiment)[0][:, column]
        Z = represent(X, labels, train, mean)[0]
        table = set_top_k(Z, train, test, Y_train, Y_test, experiment.workers)
        tables.append(table.assign(dataset=dataset, repeat=repeat, fold=fold, n_samples=len(data.y), method=name))
        set_seconds[name] = time.time() - set_start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    per_set = ", ".join(f"{name} {seconds:.0f}" for name, seconds in set_seconds.items())
    print(f"{dataset} r{repeat} f{fold}: {time.time() - start:.0f} s ({per_set}), peak {peak:.1f} GB", flush=True)
    return pd.concat(tables, ignore_index=True)


def all_samples_task(dataset, experiment):
    """In-sample Top-K means of every feature set, metric and K on all samples of one cohort (no CV): prevalence
    filter, partition, Top-K and metric all on the same rows, for the real labels and one permutation.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        DataFrame, one row per set, metric, label row and K; score is the in-sample Top-K mean.
    """
    start = time.time()
    data = load(dataset)
    rows = np.arange(len(data.y))
    kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
    context = FeatureContext(axes=data.feature_axes[kept])
    X = data.X[:, kept].tocsr()
    Y = np.vstack((data.y, np.random.default_rng(SEEDS[0]).permutation(data.y)))
    tables, set_seconds = [], {}
    for name, (clustering, column) in METHODS.items():
        set_start = time.time()
        labels = fit_clusters(data, "full", rows, kept, clustering, context, experiment)[0][:, column]
        Z = represent(X, labels, rows, mean)[0]
        table = set_top_k(Z, rows, rows, Y, Y, experiment.workers)
        tables.append(table.assign(dataset=dataset, n_samples=len(data.y), method=name))
        set_seconds[name] = time.time() - set_start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    per_set = ", ".join(f"{name} {seconds:.0f}" for name, seconds in set_seconds.items())
    print(f"{dataset} all samples: {time.time() - start:.0f} s ({per_set}), peak {peak:.1f} GB", flush=True)
    # On the same rows the training and test means are equal: keep one as the score
    return (pd.concat(tables, ignore_index=True)
            .rename(columns=dict(train_mean="score", test_mean_plugin="score_plugin")).drop(columns="test_mean"))


def with_identity_difference(table, column):
    """Add each row's value minus Identity's at the same cohort, metric, label row and requested K.

    Args:
        table: Rows with dataset, method, metric, labels, K and the column.
        column: Value column.

    Returns:
        The table with a difference column.
    """
    keys = ["dataset", "metric", "labels", "K"]
    identity = table[table.method.eq("Identity")].set_index(keys)[column].rename("identity")
    table = table.join(identity, on=keys)
    return table.assign(difference=table[column] - table.identity).drop(columns="identity")


def cohort_summary(folds):
    """Per cohort, set, metric, label row and K: the CV score (mean held-out value over the folds), its fold SD, the
    training mean, the inflation, the mean K used and the difference to Identity at the same requested K.

    Args:
        folds: Rows of fold_values.

    Returns:
        Summary table.
    """
    summary = (folds.groupby(["dataset", "method", "metric", "labels", "K"])
               .agg(cv_score=("test_mean", "mean"), fold_sd=("test_mean", "std"), train_mean=("train_mean", "mean"),
                    cv_score_plugin=("test_mean_plugin", "mean"), k_used=("k_used", "mean"),
                    n_folds=("test_mean", "size"))
               .reset_index())
    summary["inflation"] = summary.train_mean - summary.cv_score
    return with_identity_difference(summary, "cv_score")


def set_summary(summary, columns):
    """Per set, metric and K (real labels): the mean over cohorts of each value column, the mean difference to
    Identity and the number of cohorts above Identity.

    Args:
        summary: Per-cohort table with the value columns and a difference column.
        columns: Value columns to average (e.g. cv_score and inflation).

    Returns:
        Summary table.
    """
    real = summary[summary.labels.eq("real")]
    return (real.groupby(["method", "metric", "K"])
            .agg(**{f"mean_{column}": (column, "mean") for column in columns},
                 mean_difference=("difference", "mean"),
                 cohorts_above_identity=("difference", lambda d: int((d > 0).sum())),
                 n_cohorts=("difference", "size"))
            .reset_index())


def null_check(folds):
    """Permuted labels: per set, metric and K, the mean held-out value over all folds, its SE (fold SD / sqrt(folds))
    and whether it lies within 2 SE of 0; also the mean uncentred information.

    Args:
        folds: Rows of fold_values.

    Returns:
        Null-check table.
    """
    null = folds[folds.labels.eq("permuted")]
    table = (null.groupby(["method", "metric", "K"])
             .agg(mean=("test_mean", "mean"), sd=("test_mean", "std"), n_folds=("test_mean", "size"),
                  mean_plugin=("test_mean_plugin", "mean"))
             .reset_index())
    table["se"] = table.sd / np.sqrt(table.n_folds)
    table["within_2_se"] = table["mean"].abs() <= 2 * table.se
    return table


def agreement(summary):
    """E15 rule: per cohort and K, the Spearman correlation over the feature sets between the CV scores of two
    metrics; then the median over cohorts (at least 0.8: interchangeable).

    Args:
        summary: Output of cohort_summary.

    Returns:
        One row per K and metric pair.
    """
    rows = []
    for (dataset, k), part in summary[summary.labels.eq("real")].groupby(["dataset", "K"]):
        wide = part.pivot(index="method", columns="metric", values="cv_score")
        for first, second in combinations(HELD_OUT_METRICS, 2):
            rows.append(dict(dataset=dataset, K=k, first=first, second=second,
                             spearman=spearmanr(wide[first], wide[second]).statistic))
    return (pd.DataFrame(rows).groupby(["K", "first", "second"]).spearman.median().rename("median_spearman")
            .reset_index())


def shared_limits(tables, ks):
    """Per metric, y-limits that cover the values of several tables at the figure's K, so their figures compare.

    Args:
        tables: (table, value column) pairs, real labels only.
        ks: K values shown.

    Returns:
        Dict metric -> (low, high).
    """
    values = pd.concat([table.loc[table.K.isin(ks), ["metric", column]].rename(columns={column: "value"})
                        for table, column in tables])
    limits = values.groupby("metric").value.agg(["min", "max"])
    pad = .05 * (limits["max"] - limits["min"])
    return {metric: (low, high) for metric, low, high in
            zip(limits.index, np.minimum(limits["min"] - pad, 0), limits["max"] + pad)}


def run_tasks(task, arguments, processes, done):
    """Run tasks in a process pool and save each result as soon as it finishes (so a stopped run keeps them).

    Args:
        task: Function of one task.
        arguments: List of argument tuples, one per task.
        processes: Tasks run at once.
        done: Function of an argument tuple -> path of its saved part.
    """
    print(f"{len(arguments)} {task.__name__} tasks to run", flush=True)
    with ProcessPoolExecutor(processes, max_tasks_per_child=1) as pool:
        futures = {pool.submit(task, *argument): argument for argument in arguments}
        for future in as_completed(futures):
            future.result().to_csv(done(futures[future]), index=False)


def main():
    """Command line: run the missing outer folds and all-samples cohorts (unless --plot-only; finished ones are kept
    in tables/parts and tables/all_samples_parts), then summarise and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--repeats", type=int, default=len(SEEDS), help="Outer repeats (seeds 42, 43, ...).")
    parser.add_argument("--processes", type=int, default=12, help="Outer folds run at once.")
    parser.add_argument("--workers", type=int, default=None, help="Threads per process (default: CORES // processes).")
    parser.add_argument("--fit-processes", type=int, default=4,
                        help="All-samples cohorts run at once (each may fit a partition on all samples, up to ~50 GB).")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    name = "heldout_top_k_pilot" if args.pilot else EXPERIMENT.name
    experiment = replace(EXPERIMENT, name=name, datasets=tuple(args.datasets))
    tables, parts, all_parts = experiment.tables, experiment.tables / "parts", experiment.tables / "all_samples_parts"
    fold_name = lambda task: parts / "{}_r{}_f{}.csv".format(*task[:3])
    cohort_name = lambda task: all_parts / f"{task[0]}.csv"
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        all_parts.mkdir(parents=True, exist_ok=True)
        # Outer folds, cohorts interleaved so the folds running at once are of different sizes (memory)
        worker = replace(experiment, workers=args.workers or max(1, CORES // args.processes))
        folds = [(dataset, repeat, fold, worker) for repeat in range(args.repeats) for fold in range(N_OUTER)
                 for dataset in args.datasets]
        run_tasks(fold_task, [task for task in folds if not fold_name(task).exists()], args.processes, fold_name)
        # All-samples pass, fewer at once: a partition fitted on all samples can need tens of GB
        worker = replace(experiment, workers=max(1, CORES // args.fit_processes))
        cohorts = [(dataset, worker) for dataset in args.datasets]
        run_tasks(all_samples_task, [task for task in cohorts if not cohort_name(task).exists()], args.fit_processes,
                  cohort_name)

    # Gather the finished folds of the chosen cohorts, then summarise
    folds = pd.concat([pd.read_csv(path) for path in sorted(parts.glob("*.csv"))
                       if path.name.split("_r")[0] in args.datasets], ignore_index=True)
    folds.to_csv(tables / "fold_values.csv.gz", index=False)
    summary = cohort_summary(folds)
    summary.to_csv(tables / "cohort_summary.csv", index=False)
    sets, null, agree = set_summary(summary, ["cv_score", "inflation"]), null_check(folds), agreement(summary)
    sets.to_csv(tables / "set_summary.csv", index=False)
    null.to_csv(tables / "null_check.csv", index=False)
    agree.to_csv(tables / "agreement.csv", index=False)
    pd.set_option("display.width", 250)
    for table in (sets, null, agree):
        print(table.round(4).to_string(index=False), flush=True)

    # All-samples pass, where finished
    paths = [cohort_name((dataset,)) for dataset in args.datasets if cohort_name((dataset,)).exists()]
    all_samples = None
    if paths:
        all_samples = with_identity_difference(pd.concat([pd.read_csv(path) for path in paths], ignore_index=True),
                                               "score")
        all_samples.to_csv(tables / "all_samples.csv", index=False)
        all_sets = set_summary(all_samples, ["score"])
        all_sets.to_csv(tables / "all_samples_set_summary.csv", index=False)
        print(all_sets.round(4).to_string(index=False), flush=True)

    # Figures: the cohorts' CV scores, inflation and all-samples scores at FIGURE_K
    real = summary[summary.labels.eq("real")]
    n_cohorts = real.dataset.nunique()
    plot_metric_boxes(experiment, real, "inflation", "(training minus held-out mean of the Top-K)",
                      HELD_OUT_METRICS, list(METHODS), FIGURE_K, "inflation_by_k.png",
                      f"Inflation: training minus held-out Top-K mean, {n_cohorts} cohorts")
    if all_samples is None:
        plot_metric_boxes(experiment, real, "cv_score", "(held-out mean of the Top-K, mean of 25 folds)",
                          HELD_OUT_METRICS, list(METHODS), FIGURE_K, "heldout_by_k.png",
                          f"Held-out Top-K mean, {n_cohorts} cohorts")
        return
    # The held-out and all-samples figures share their y-axes, so the two can be compared directly
    all_real = all_samples[all_samples.labels.eq("real")]
    limits = shared_limits([(real, "cv_score"), (all_real, "score")], FIGURE_K)
    plot_metric_boxes(experiment, real, "cv_score", "(held-out mean of the Top-K, mean of 25 folds)",
                      HELD_OUT_METRICS, list(METHODS), FIGURE_K, "heldout_by_k.png",
                      f"Held-out Top-K mean, {n_cohorts} cohorts", limits)
    plot_metric_boxes(experiment, real, "difference", "(held-out Top-K mean minus Identity's, per cohort)",
                      HELD_OUT_METRICS, list(METHODS)[1:], FIGURE_K, "heldout_diff_by_k.png",
                      f"Held-out Top-K mean, difference to Identity, {n_cohorts} cohorts")
    plot_metric_boxes(experiment, all_real, "score", "(Top-K chosen and measured on all samples)",
                      HELD_OUT_METRICS, list(METHODS), FIGURE_K, "all_samples_by_k.png",
                      f"All-samples Top-K mean (no CV), {all_real.dataset.nunique()} cohorts", limits,
                      null=all_samples[all_samples.labels.eq("permuted")])


if __name__ == "__main__":
    main()
