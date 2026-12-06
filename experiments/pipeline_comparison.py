"""E9 (exploratory): the stage 1 procedures through stages 2-4 on 16 cohorts, with four rules for the merge level
of Ward ρ² and PC1 ρ² (fixed 0.5, fitted-fixed, adaptive, adaptive-floor).

Stages 2-4 are fixed: medoid aggregation, flat selection, Mann-Whitney, BY at 0.10. Runs as parallel tasks
(experiments/parallel.py), then adds the E6 stage 1 metrics of the Ward and PC1 partitions on the full data.
Setup and results: docs/research_log.md, E9.
"""
from collections import defaultdict
from dataclasses import replace
from functools import partial
import argparse
import time

import pandas as pd

from datasets.annotations import load_annotations
from datasets.catalog import REAL_DATASETS
from evaluation.clustering import go_null, inflation
from experiments.parallel import evaluation_gb, report, run_parallel, run_tasks, scope_data, Task
from experiments.runner import Experiment, fit_clusters, level_rows, output_folder
from methods.clustering import (AxisCollapse, BacteriumJoin, BernoulliJoin, FeatureContext, Identity,
                                LatentComponentJoin, SquaredWard)
from methods.clustering.agglomerative import RULES
from methods.clustering.aggregation import medoid, standardized_ranks
from methods.correction import by
from methods.method import Method
from methods.statistical_tests import mann_whitney
from reporting.plots import method_colors, plot_clustering, plot_comparison, plot_pipeline_summary

PROCEDURES = {"Identity": Identity(), "Bacteria collapse": AxisCollapse("bacteria"),
              "Gene collapse": AxisCollapse("gene"), "Bernoulli-join": BernoulliJoin(),
              "Bernoulli-join - bacteria": BacteriumJoin()}
RULE_PROCEDURES = {"Ward ρ² - bacteria": SquaredWard(), "PC1 ρ² - bacteria": LatentComponentJoin()}
BY_10 = partial(by, alpha=.10)
METHODS = tuple([Method(name, clustering, mann_whitney, BY_10, aggregation=medoid)
                 for name, clustering in PROCEDURES.items()]
                + [Method(f"{name}, {rule}", clustering, mann_whitney, BY_10, aggregation=medoid, level=column)
                   for name, clustering in RULE_PROCEDURES.items() for column, rule in enumerate(RULES)])
E3_METHOD = Method("Bernoulli-join, mean (E3)", BernoulliJoin(), mann_whitney, BY_10)  # pilot: reproduces E3
EXPERIMENT = Experiment("pipeline_comparison", REAL_DATASETS, METHODS, coarse_k=tuple(range(20, 101, 10)))
E6_TABLES = output_folder("clustering_comparison") / "tables"  # stage 1 metrics of the other procedures
# Stage 1 partitions whose metrics this experiment computes: (clustering, {label column: method name})
PARTITIONS = [(clustering, {column: f"{name}, {rule}" for column, rule in enumerate(RULES)})
              for name, clustering in RULE_PROCEDURES.items()]


def stage1_metrics(experiment, processes, partitions, cores=90):
    """E6 stage 1 metrics (medoid) of full-data partitions, one parallel task per cohort and clustering.

    Writes tables/clustering_metrics_<dataset>.csv.

    Args:
        experiment: The Experiment.
        processes: Largest number of tasks running at once.
        partitions: List of (clustering, {label column: method name}).
        cores: Threads shared by the processes.
    """
    threads = max(1, cores // processes)
    worker = replace(experiment, workers=threads)
    tasks = []
    for dataset in experiment.datasets:
        data, _, _, _, kept = scope_data(dataset, -1, experiment)
        tasks += [Task(1.5 * evaluation_gb(len(data.y), len(kept)), (dataset, "stage 1 metrics"), metrics_task,
                       (dataset, clustering, names, worker)) for clustering, names in partitions]
    print(f"stage 1 metrics: {len(tasks)} tasks", flush=True)
    rows = defaultdict(list)
    for task, task_rows in zip(tasks, run_tasks(tasks, processes, 180, threads)):
        rows[task.args[0]] += task_rows
    experiment.tables.mkdir(parents=True, exist_ok=True)
    for dataset, dataset_rows in rows.items():
        pd.DataFrame(dataset_rows).to_csv(experiment.tables / f"clustering_metrics_{dataset}.csv", index=False)


def metrics_task(dataset, clustering, names, experiment):
    """Stage 1 metrics of one clustering's partitions on one cohort's full data (labels from the cache).

    Args:
        dataset: Dataset name.
        clustering: The clustering.
        names: Label column -> method name.
        experiment: The Experiment (worker threads).

    Returns:
        Metric rows, progress report.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, -1, experiment)
    X = data.X[:, kept].tocsr()
    annotations = load_annotations(dataset)
    axes = data.feature_axes[kept]
    context = FeatureContext(axes=axes, taxonomy=annotations.taxonomy[axes[:, 0]])
    labels, _ = fit_clusters(data, scope, train, kept, clustering, context, experiment)
    ranks = standardized_ranks(X.toarray())
    shared = dict(ranks=ranks, raw_lambda=inflation(ranks), go=annotations.go,
                  go_null=go_null(axes[:, 1], annotations.go))
    rows = [row for column, name in names.items()
            for row in level_rows(dataset, name, column, labels[:, column], X, context, shared, {"medoid": medoid})]
    return rows, report(f"{dataset} stage 1 metrics {type(clustering).__name__}", start)


def plot_stage1(experiment, folders=(E6_TABLES,)):
    """Draw the E6 stage 1 figures for the experiment's procedures, from its own and earlier stage 1 tables.

    Args:
        experiment: The Experiment (its tables hold the metrics of the partitions it computed).
        folders: Earlier stage 1 table folders with the other procedures' rows.
    """
    tables = [pd.read_csv(path) for folder in (*folders, experiment.tables)
              for path in sorted(folder.glob("clustering_metrics_*.csv"))]
    metrics = pd.concat(tables)
    metrics = metrics[metrics.procedure.isin([method.name for method in experiment.methods])
                      & metrics.dataset.isin(experiment.datasets)]
    # One partition per name: the rule is part of the name, so every row gets the same marker
    metrics["level"] = 0
    plot_clustering(experiment, metrics, method_colors(experiment))


def main():
    """Command line: run all phases on all cohorts (or the chosen ones), then draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(EXPERIMENT.datasets))
    parser.add_argument("--processes", type=int, default=24, help="Largest number of parallel tasks.")
    parser.add_argument("--pilot", action="store_true", help="Write to the E9 pilot folder and add the E3 method.")
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from saved tables.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    if args.pilot:
        experiment = replace(experiment, name="pipeline_comparison_pilot", methods=METHODS + (E3_METHOD,))
    if not args.plot_only:
        run_parallel(experiment, args.processes)
        stage1_metrics(experiment, args.processes, PARTITIONS)
    plot_comparison(experiment)
    plot_pipeline_summary(experiment, (E6_TABLES,))
    plot_stage1(experiment)


if __name__ == "__main__":
    main()
