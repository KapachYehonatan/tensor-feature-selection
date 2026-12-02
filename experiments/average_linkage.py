"""E11b: average linkage on 1 - ρ² at the fixed level r = 0.7 against the current Ward ρ² and PC1 ρ² (fitted-fixed),
through stages 2-4 on 16 cohorts; plus full-data trade-off curves of Ward and average linkage across merge levels.

Average linkage merges two clusters of one bacterium iff the mean ρ² between their members is at least r² = 0.49,
whatever their sizes. Only it runs; the current procedures and the other E9 methods are copied from the E9 tables,
and the stage 1 metrics of Ward / PC1 fitted-fixed are recomputed from the cache for the fidelity 10th percentile.
JoS_2022 and QinJ_2012 chose r = 0.7 (exploratory look, 2026-12-02), so the decision uses the other 14 cohorts.
Spec and decision rule: docs/research_log.md, E11b.
"""
from dataclasses import replace
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from datasets.catalog import REAL_DATASETS
from evaluation.clustering import feature_fidelity, inflation, redundancy_reduction
from evaluation.selection import set_redundancy
from experiments.merge_criterion import BASELINES, PC1, WARD, add_baselines, holm
from experiments.parallel import (Task, evaluation_gb, loaded_gb, report, run_parallel, run_tasks, scope_data,
                                  stage1_gb)
from experiments.pipeline_comparison import BY_10, E6_TABLES, EXPERIMENT as E9, plot_stage1, stage1_metrics
from experiments.runner import Experiment, fit_clusters, prepare_test
from methods.clustering import AverageLinkage, FeatureContext, LatentComponentJoin, SquaredWard, represent
from methods.clustering.agglomerative import FITTED, average_levels, per_bacterium, ward_levels
from methods.clustering.aggregation import cluster_members, medoid, standardized_ranks
from methods.method import Method, family_size, select_features
from methods.statistical_tests import mann_whitney
from reporting.plots import (method_colors, pipeline_table, plot_comparison, plot_pipeline_summary,
                             plot_tradeoff_curves)

LEVEL = .7
AVERAGE = f"Average ρ² - bacteria, r = {LEVEL}"
NEW_METHOD = Method(AVERAGE, AverageLinkage(level=LEVEL), mann_whitney, BY_10, aggregation=medoid, level=0)
E9_METHODS = {method.name: method for method in E9.methods}
ORDER = BASELINES[:5] + (WARD, AVERAGE, PC1)
EXPERIMENT = Experiment("average_linkage", REAL_DATASETS,
                        tuple({**E9_METHODS, AVERAGE: NEW_METHOD}[name] for name in ORDER), coarse_k=E9.coarse_k)
# Stage 1 metrics computed here: the new partition, and the two current ones again for the fidelity 10th percentile
PARTITIONS = [(AverageLinkage(level=LEVEL), {0: AVERAGE}), (SquaredWard(), {FITTED: WARD}),
              (LatentComponentJoin(), {FITTED: PC1})]
STAGE1_TABLES = (E6_TABLES,)  # the other procedures' stage 1 metrics
REFERENCES = (WARD, PC1)
DEVELOPMENT = ("JoS_2022", "QinJ_2012")  # chose r = 0.7: reported, not used in the decision
CURVE_LEVELS = (.3, .4, .5, .6, .7, .8, .9)
CURVE_THREADS = 4  # threads of the Mann-Whitney ranks in the curve tasks


def decision_table(experiment):
    """Apply the E11b decision rule against each current procedure; writes tables/decision.csv.

    Primary: per-cohort Top-50 NNR difference over the 14 decision cohorts (Wilcoxon signed-rank, two-sided, Holm
    over the 2 references, p < 0.05, median <= -0.05). Guards: median differences of mean fidelity and of its 10th
    percentile >= -0.05, of the mean fold AUROC at K = 10 >= -0.01.

    Args:
        experiment: The Experiment.

    Returns:
        The decision table.
    """
    table = pipeline_table(experiment, STAGE1_TABLES)[["dataset", "method", "auroc_cv_mean"]]
    topk = pd.read_csv(experiment.tables / "topk_redundancy.csv")
    stage1 = pd.concat([pd.read_csv(path) for path in sorted(experiment.tables.glob("clustering_metrics_*.csv"))])
    table = (table.merge(topk.loc[topk.requested_k.eq(50), ["dataset", "method", "redundancy"]], on=["dataset", "method"])
             .merge(stage1.rename(columns=dict(procedure="method"))[["dataset", "method", "fidelity", "fidelity_q10"]],
                    on=["dataset", "method"])
             .rename(columns=dict(redundancy="nnr_top50")))
    table = table[~table.dataset.isin(DEVELOPMENT)]
    rows = []
    for reference in REFERENCES:
        wide = table[table.method.isin([AVERAGE, reference])].pivot(index="dataset", columns="method")
        difference = {metric: (wide[metric][AVERAGE] - wide[metric][reference]).dropna()
                      for metric in ("nnr_top50", "fidelity", "fidelity_q10", "auroc_cv_mean")}
        rows.append(dict(method=AVERAGE, reference=reference, n_cohorts=len(difference["nnr_top50"]),
                         wilcoxon_p=wilcoxon(difference["nnr_top50"]).pvalue,
                         **{f"median_{metric}_difference": values.median() for metric, values in difference.items()}))
    decision = pd.DataFrame(rows)
    decision["holm_p"] = holm(decision.wilcoxon_p.to_numpy())
    primary = decision.holm_p.lt(.05) & decision.median_nnr_top50_difference.le(-.05)
    guards = (decision.median_fidelity_difference.ge(-.05) & decision.median_fidelity_q10_difference.ge(-.05)
              & decision.median_auroc_cv_mean_difference.ge(-.01))
    decision["verdict"] = np.where(primary & guards, "better",
                                   np.where(primary, "better on redundancy, at a cost", "not better"))
    decision.to_csv(experiment.tables / "decision.csv", index=False)
    return decision


def curve_rows(dataset, criterion, r, labels, X, raw_ranks, raw_lambda, y, n_catalog, marked):
    """Full-data metrics of one cut: compression, largest cluster, fidelity (mean, 10th percentile), RR,
    Top-50 NNR with its chance level, and BY 0.10 discoveries (medoid, Mann-Whitney)."""
    Z, ids = represent(X, labels, np.arange(X.shape[0]), medoid)
    ranks = standardized_ranks(Z.toarray())
    per_feature = feature_fidelity(raw_ranks, labels, ranks, ids)
    sizes = np.bincount(np.unique(labels, return_inverse=True)[1].ravel())
    evidence = prepare_test(mann_whitney, Z, CURVE_THREADS)(y)[0]
    ranking, discoveries = select_features(NEW_METHOD, Z, ids, evidence, family_size(NEW_METHOD, len(ids), n_catalog), 50)
    nnr, chance = set_redundancy(Z, ranking[:50])
    return dict(dataset=dataset, criterion=criterion, r=r, marked=marked, n_clusters=len(sizes),
                compression=len(sizes) / len(labels), largest_cluster=int(sizes.max()), fidelity=per_feature.mean(),
                fidelity_q10=np.quantile(per_feature, .1), rr=redundancy_reduction(inflation(ranks), raw_lambda),
                nnr_top50=nnr, nnr_top50_chance=chance, discoveries=len(discoveries))



def curve_task(dataset, experiment):
    """Trade-off curves of one cohort: Ward and average linkage cut at CURVE_LEVELS (Ward also at r_D), full data.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (worker threads).

    Returns:
        Rows, progress report.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, -1, experiment)
    X = data.X[:, kept].tocsr()
    bacterium = data.feature_axes[kept][:, 0]
    raw_ranks = standardized_ranks(X.toarray())
    raw_lambda = inflation(raw_ranks)
    r_d = fit_clusters(data, scope, train, kept, SquaredWard(), FeatureContext(axes=data.feature_axes[kept]),
                       experiment)[1]["fitted_level"]
    n_bacteria = len(cluster_members(bacterium)[0])
    rows = []
    for criterion, cut, levels, marked in (("Ward", ward_levels, sorted(set(CURVE_LEVELS) | {r_d}), r_d),
                                           ("Average", average_levels, CURVE_LEVELS, LEVEL)):
        labels = per_bacterium(X, bacterium, cut, [tuple(levels)] * n_bacteria)
        rows += [curve_rows(dataset, criterion, r, labels[:, column], X, raw_ranks, raw_lambda, data.y,
                            data.X.shape[1], r == marked) for column, r in enumerate(levels)]
    return rows, report(f"{dataset} trade-off curves", start)


def tradeoff_curves(experiment, processes, cores=90):
    """Trade-off curves of every cohort, one parallel task per cohort; writes tables/tradeoff_curves.csv.

    Args:
        experiment: The Experiment.
        processes: Largest number of tasks running at once.
        cores: Threads shared by the processes.
    """
    threads = max(1, cores // processes)
    worker = replace(experiment, workers=threads)
    tasks = []
    for dataset in experiment.datasets:
        data, _, _, _, kept = scope_data(dataset, -1, experiment)
        d_max = int(np.bincount(data.feature_axes[kept][:, 0]).max())
        memory = stage1_gb(SquaredWard(), loaded_gb(data.X.nnz), d_max, None) + evaluation_gb(len(data.y), len(kept))
        tasks.append(Task(memory, None, curve_task, (dataset, worker)))
    print(f"trade-off curves: {len(tasks)} tasks", flush=True)
    rows = [row for task_rows in run_tasks(tasks, processes, 180, threads) for row in task_rows]
    pd.DataFrame(rows).to_csv(experiment.tables / "tradeoff_curves.csv", index=False)


def main():
    """Command line: run average linkage, add the baselines, stage 1 metrics and curves, decide, draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=24, help="Largest number of parallel tasks.")
    parser.add_argument("--plot-only", action="store_true", help="Decide and redraw figures from saved tables.")
    args = parser.parse_args()
    if not args.plot_only:
        run_parallel(replace(EXPERIMENT, methods=(NEW_METHOD,)), args.processes)
        add_baselines(EXPERIMENT)
        stage1_metrics(EXPERIMENT, args.processes, PARTITIONS)
        tradeoff_curves(EXPERIMENT, args.processes)
    print(decision_table(EXPERIMENT).to_string(index=False), flush=True)
    plot_comparison(EXPERIMENT)
    plot_pipeline_summary(EXPERIMENT, STAGE1_TABLES, [(AVERAGE, reference) for reference in REFERENCES],
                          "Average linkage minus current procedure")
    plot_stage1(EXPERIMENT, STAGE1_TABLES)
    colors = method_colors(EXPERIMENT)
    plot_tradeoff_curves(EXPERIMENT, pd.read_csv(EXPERIMENT.tables / "tradeoff_curves.csv"),
                         {"Ward": colors[WARD], "Average": colors[AVERAGE]},
                         {"Ward": "r_D, the current fitted-fixed", "Average": f"r = {LEVEL}, the method tested"})


if __name__ == "__main__":
    main()
