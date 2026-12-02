"""E11: size-consistent merge criteria for Ward ρ² and PC1 ρ² (fitted-fixed level), through stages 2-4 on 16 cohorts.

Ward's merge height and PC1's homogeneity loss grow with cluster size, so large correlated clusters of one
bacterium stay apart at the single-feature level r. Three variants make the criterion size-consistent
(methods/clustering/agglomerative.py): average linkage on 1 - ρ², and the criterion |ρ(PC1 scores)| >= r as a merge
pass over the cached Ward / PC1 fitted-fixed clusters. Stages 2-4 as in E9.

Only the variants run; the E9 methods (the current Ward / PC1 at fitted-fixed and the other procedures) are copied
from the E9 tables. Spec and decision rule: docs/research_log.md, E11.
"""
from dataclasses import replace
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from datasets.catalog import REAL_DATASETS
from experiments.parallel import run_parallel
from experiments.pipeline_comparison import BY_10, E6_TABLES, EXPERIMENT as E9, plot_stage1, stage1_metrics
from experiments.runner import Experiment
from methods.clustering import AverageLinkage, ClusterMerge, LatentComponentJoin, SquaredWard
from methods.clustering.aggregation import medoid
from methods.method import Method
from methods.statistical_tests import mann_whitney
from reporting.plots import pipeline_table, plot_comparison, plot_pipeline_summary

WARD, PC1 = "Ward ρ² - bacteria, fitted-fixed", "PC1 ρ² - bacteria, fitted-fixed"
VARIANTS = {"Average ρ² - bacteria, fitted-fixed": (AverageLinkage(), WARD),
            "Ward ρ² + merge - bacteria, fitted-fixed": (ClusterMerge(SquaredWard()), WARD),
            "PC1 ρ² + merge - bacteria, fitted-fixed": (ClusterMerge(LatentComponentJoin()), PC1)}
# Dropped (2026-12-02): CorrelationJoin() from single features chains whole bacteria into one cluster at r_D and
# outgrew its memory reservation (two out-of-memory stops); see the E11 log entry.
NEW_METHODS = {name: Method(name, clustering, mann_whitney, BY_10, aggregation=medoid, level=0)
               for name, (clustering, _) in VARIANTS.items()}
BASELINES = ("Identity", "Bacteria collapse", "Gene collapse", "Bernoulli-join", "Bernoulli-join - bacteria", WARD, PC1)
E9_METHODS = {method.name: method for method in E9.methods}
ORDER = BASELINES[:5] + (WARD, *list(NEW_METHODS)[:2], PC1, *list(NEW_METHODS)[2:])  # each family together
EXPERIMENT = Experiment("merge_criterion", REAL_DATASETS,
                        tuple({**E9_METHODS, **NEW_METHODS}[name] for name in ORDER), coarse_k=E9.coarse_k)
PARTITIONS = [(clustering, {0: name}) for name, (clustering, _) in VARIANTS.items()]
STAGE1_TABLES = (E6_TABLES, E9.tables)  # stage 1 metrics of the baselines
PAIRS = [(name, reference) for name, (_, reference) in VARIANTS.items()]
TABLES = ("clustering.csv", "predictions.csv.gz", "prediction_summary.csv", "topk_redundancy.csv", "discoveries.csv")


def add_baselines(experiment):
    """Append the baselines' rows of the E9 tables to this experiment's tables (replacing earlier copies).

    Args:
        experiment: The Experiment.
    """
    for name in TABLES:
        table = pd.read_csv(experiment.tables / name)
        baselines = pd.read_csv(E9.tables / name)
        baselines = baselines[baselines.method.isin(BASELINES)]
        pd.concat([baselines, table[~table.method.isin(BASELINES)]]).to_csv(experiment.tables / name, index=False)


def holm(p_values):
    """Holm-adjusted p-values.

    Args:
        p_values: Array of p-values.

    Returns:
        Adjusted p-values in the same order.
    """
    order = np.argsort(p_values)
    steps = (len(p_values) - np.arange(len(p_values))) * p_values[order]
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(steps))
    return adjusted


def decision_table(experiment):
    """Apply the E11 decision rule to each variant against its current procedure; writes tables/decision.csv.

    Primary: per-cohort Top-50 NNR difference (Wilcoxon signed-rank, two-sided, Holm over the variants, p < 0.05,
    median <= -0.05). Guards: median fidelity difference >= -0.05 and median AUROC difference at K = 10 >= -0.01.

    Args:
        experiment: The Experiment.

    Returns:
        The decision table.
    """
    table = pipeline_table(experiment, STAGE1_TABLES)
    topk = pd.read_csv(experiment.tables / "topk_redundancy.csv")
    table = table.merge(topk.loc[topk.requested_k.eq(50), ["dataset", "method", "redundancy"]],
                        on=["dataset", "method"]).rename(columns=dict(redundancy="nnr_top50"))
    rows = []
    for variant, reference in PAIRS:
        wide = table[table.method.isin([variant, reference])].pivot(index="dataset", columns="method")
        difference = {metric: (wide[metric][variant] - wide[metric][reference]).dropna()
                      for metric in ("nnr_top50", "fidelity", "auroc_cv_mean", "redundancy_reduction")}
        rows.append(dict(variant=variant, reference=reference, n_cohorts=len(difference["nnr_top50"]),
                         wilcoxon_p=wilcoxon(difference["nnr_top50"]).pvalue,
                         **{f"median_{metric}_difference": values.median() for metric, values in difference.items()}))
    decision = pd.DataFrame(rows)
    decision["holm_p"] = holm(decision.wilcoxon_p.to_numpy())
    primary = decision.holm_p.lt(.05) & decision.median_nnr_top50_difference.le(-.05)
    guards = decision.median_fidelity_difference.ge(-.05) & decision.median_auroc_cv_mean_difference.ge(-.01)
    decision["verdict"] = np.where(primary & guards, "fixes the issue",
                                   np.where(primary, "fixes at a cost", "does not fix"))
    decision.to_csv(experiment.tables / "decision.csv", index=False)
    return decision


def main():
    """Command line: run the variants, add the baselines and the stage 1 metrics, decide, draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=24, help="Largest number of parallel tasks.")
    parser.add_argument("--plot-only", action="store_true", help="Decide and redraw figures from saved tables.")
    args = parser.parse_args()
    if not args.plot_only:
        run_parallel(replace(EXPERIMENT, methods=tuple(NEW_METHODS.values())), args.processes)
        add_baselines(EXPERIMENT)
        stage1_metrics(EXPERIMENT, args.processes, PARTITIONS)
    print(decision_table(EXPERIMENT).to_string(index=False), flush=True)
    plot_comparison(EXPERIMENT)
    plot_pipeline_summary(EXPERIMENT, STAGE1_TABLES, PAIRS, "Variant minus current procedure (same family)")
    plot_stage1(EXPERIMENT, STAGE1_TABLES)


if __name__ == "__main__":
    main()
