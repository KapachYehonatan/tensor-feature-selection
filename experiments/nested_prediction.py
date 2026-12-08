"""E17: nested-CV prediction on the 15-cohort set. Feature sets: signed average linkage r = 0.7 (the default, E16)
and the baselines Identity, Bacteria collapse and Gene collapse, all with mean aggregation. Two pipelines with one model
family (scaled, class-balanced L2 logistic): the whole feature set (C tuned) and Top-K by Mann-Whitney (K and C tuned).
Outer: 5 repeats × stratified 5-fold; inner: stratified 10-fold, tuned on the pooled inner balanced log-loss.

Spec and decision rule: docs/research_log.md, E17; protocol: docs/stages/2_selection.md.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from datasets.catalog import COHORTS
from datasets.loading import load
from evaluation.selection import balanced_log_loss, calibration_slope, nested_fold
from experiments.merge_criterion import holm
from experiments.runner import Experiment, fit_clusters
from methods.clustering import AxisCollapse, FeatureContext, Identity, SignedAverageLinkage, represent
from methods.clustering.aggregation import mean
from methods.preprocessing import prevalence_filter
from reporting.plots import plot_nested_prediction

METHODS = {"Identity": (Identity(), -1), "Bacteria collapse": (AxisCollapse("bacteria"), -1),
           "Gene collapse": (AxisCollapse("gene"), -1), "Signed average ρ² r = 0.7": (SignedAverageLinkage(level=.7), 0)}
# (clustering, label column), as in the E12 shortlist
SEEDS = (42, 43, 44, 45, 46)  # outer repeats; 42 gives the E9-E15 folds
N_OUTER, N_INNER = 5, 10
PARKINSON = ("JoS_2022", "WallenZD_2022", "BoktorJC_2023", "NishiwakiH_2024")
MIN_DIFFERENCE = .01
CORES = 48  # at most 48 of the server's 96 cores (user, 2026-12-07); run_limited --cpus 48 enforces it
EXPERIMENT = Experiment("nested_prediction", COHORTS, methods=(), workers=8)


def outer_splits(y, seed):
    """Stratified outer folds of one repeat (seed 42 equals runner.scopes).

    Args:
        y: Labels.
        seed: Repeat seed.

    Returns:
        List of (training rows, test rows).
    """
    return list(StratifiedKFold(N_OUTER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def inner_splits(y_train, seed):
    """Stratified inner folds, as positions within the outer training rows.

    Args:
        y_train: Labels of the outer training rows.
        seed: Seed.

    Returns:
        List of (inner training positions, inner validation positions).
    """
    return list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(np.zeros(len(y_train)), y_train))


def fold_task(dataset, repeat, fold, experiment):
    """Nested CV of every feature set on one outer fold.

    Args:
        dataset: Dataset name.
        repeat: Repeat index (seed SEEDS[repeat]).
        fold: Outer fold index.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        Fold rows (settings, AUROC, loss), prediction rows.
    """
    start = time.time()
    data = load(dataset)
    seed = SEEDS[repeat]
    train, test = outer_splits(data.y, seed)[fold]
    scope = f"fold_{fold}" if seed == 42 else f"r{repeat}_fold_{fold}"
    kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
    X = data.X[:, kept].tocsr()
    context = FeatureContext(axes=data.feature_axes[kept])
    splits = inner_splits(data.y[train], seed + 1000 * fold)
    fold_rows, predictions = [], []
    for name, (clustering, column) in METHODS.items():
        method_start = time.time()
        labels = fit_clusters(data, scope, train, kept, clustering, context, experiment)[0][:, column]
        Z, _ = represent(X, labels, train, mean)
        for pipeline, result in nested_fold(Z, data.y, train, test, splits, experiment.workers).items():
            fold_rows.append(dict(dataset=dataset, repeat=repeat, fold=fold, method=name, pipeline=pipeline,
                                  n_columns=Z.shape[1], C=result["C"], K=result["K"], inner_loss=result["inner_loss"],
                                  auroc=roc_auc_score(data.y[test], result["probability"]),
                                  loss=balanced_log_loss(data.y[test], result["probability"]),
                                  seconds=time.time() - method_start))
            predictions.append(pd.DataFrame(dict(dataset=dataset, repeat=repeat, fold=fold, method=name,
                                                 pipeline=pipeline, sample=test, y=data.y[test],
                                                 probability=result["probability"])))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    for row in fold_rows:
        row["peak_gb"] = peak
    print(f"{dataset} r{repeat} f{fold}: {time.time() - start:.0f} s, peak {peak:.1f} GB", flush=True)
    return fold_rows, pd.concat(predictions, ignore_index=True)


def cohort_summary(folds, predictions):
    """Per cohort, method and pipeline: mean outer AUROC and loss, calibration slope (mean over repeats of the slope on
    the pooled outer predictions), the paired difference to Identity with a Nadeau-Bengio corrected interval.

    Args:
        folds: Fold rows.
        predictions: Outer prediction rows.

    Returns:
        Summary table.
    """
    slopes = (predictions.groupby(["dataset", "method", "pipeline", "repeat"])
              .apply(lambda part: calibration_slope(part.y.to_numpy(), part.probability.to_numpy()), include_groups=False)
              .groupby(["dataset", "method", "pipeline"]).mean().rename("calibration_slope"))
    summary = (folds.groupby(["dataset", "method", "pipeline"])
               .agg(auroc=("auroc", "mean"), auroc_fold_sd=("auroc", "std"), loss=("loss", "mean"),
                    median_C=("C", "median"), median_K=("K", "median"), n_folds=("auroc", "size"))
               .join(slopes).reset_index())
    identity = folds[folds.method.eq("Identity")].set_index(["dataset", "pipeline", "repeat", "fold"]).auroc
    rows = []
    for (dataset, method, pipeline), part in folds.groupby(["dataset", "method", "pipeline"]):
        difference = part.set_index(["dataset", "pipeline", "repeat", "fold"]).auroc - identity
        d = difference.dropna().to_numpy()
        # Nadeau-Bengio: the variance of a CV mean is about (1 / J + n_test / n_train) s^2
        half_width = stats.t.ppf(.975, len(d) - 1) * np.sqrt((1 / len(d) + 1 / (N_OUTER - 1)) * d.var(ddof=1))
        rows.append(dict(dataset=dataset, method=method, pipeline=pipeline, difference=d.mean(),
                         difference_low=d.mean() - half_width, difference_high=d.mean() + half_width))
    return summary.merge(pd.DataFrame(rows), on=["dataset", "method", "pipeline"])


def decision_table(summary):
    """The E17 rule per pipeline: each set against Identity over cohorts, Wilcoxon signed-rank, Holm over the 3 sets;
    better if p < 0.05 and median difference >= +0.01, worse if p < 0.05 and median <= -0.01. Sensitivity: the four
    Parkinson's cohorts averaged into one unit.

    Args:
        summary: Output of cohort_summary.

    Returns:
        Decision table.
    """
    rows = []
    for pipeline, part in summary[~summary.method.eq("Identity")].groupby("pipeline"):
        block = []
        for method, cohorts in part.groupby("method"):
            difference = cohorts.set_index("dataset").difference
            parkinson = difference[difference.index.isin(PARKINSON)].mean()
            merged = pd.concat([difference[~difference.index.isin(PARKINSON)], pd.Series({"Parkinson": parkinson})])
            block.append(dict(pipeline=pipeline, method=method, n_cohorts=len(difference),
                              median_difference=difference.median(), cohorts_above=int((difference > 0).sum()),
                              wilcoxon_p=stats.wilcoxon(difference).pvalue,
                              parkinson_merged_median=merged.median(),
                              parkinson_merged_p=stats.wilcoxon(merged).pvalue))
        block = pd.DataFrame(block)
        block["holm_p"] = holm(block.wilcoxon_p.to_numpy())
        block["verdict"] = np.select(
            [block.holm_p.lt(.05) & block.median_difference.ge(MIN_DIFFERENCE),
             block.holm_p.lt(.05) & block.median_difference.le(-MIN_DIFFERENCE)],
            ["better", "worse"], "no clear difference")
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def main():
    """Command line: run the outer folds (unless --plot-only; finished folds are kept in tables/parts), then summarise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--repeats", type=int, default=len(SEEDS), help="Outer repeats (seeds 42, 43, ...).")
    parser.add_argument("--processes", type=int, default=6, help="Outer folds run at once (partitions peak ~30 GB).")
    parser.add_argument("--workers", type=int, default=None, help="Threads per process (default: CORES // processes).")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    tables, parts = experiment.tables, experiment.tables / "parts"
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        worker = replace(experiment, workers=args.workers or max(1, CORES // args.processes))
        tasks = [(dataset, repeat, fold) for repeat in range(args.repeats) for dataset in args.datasets
                 for fold in range(N_OUTER) if not (parts / f"{dataset}_r{repeat}_f{fold}.csv").exists()]
        print(f"{len(tasks)} outer folds to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = [(task, pool.submit(fold_task, *task, worker)) for task in tasks]
            for (dataset, repeat, fold), future in futures:
                fold_rows, predictions = future.result()
                predictions.to_csv(parts / f"{dataset}_r{repeat}_f{fold}_predictions.csv.gz", index=False)
                pd.DataFrame(fold_rows).to_csv(parts / f"{dataset}_r{repeat}_f{fold}.csv", index=False)
    names = [path for path in sorted(parts.glob("*_f[0-9].csv")) if path.name.split("_r")[0] in args.datasets]
    folds = pd.concat([pd.read_csv(path) for path in names], ignore_index=True)
    predictions = pd.concat([pd.read_csv(str(path).replace(".csv", "_predictions.csv.gz")) for path in names],
                            ignore_index=True)
    folds.to_csv(tables / "fold_results.csv", index=False)
    predictions.to_csv(tables / "outer_predictions.csv.gz", index=False)
    summary = cohort_summary(folds, predictions)
    summary.to_csv(tables / "cohort_summary.csv", index=False)
    pd.set_option("display.width", 250)
    if folds.dataset.nunique() >= 5:
        decision = decision_table(summary)
        decision.to_csv(tables / "decision.csv", index=False)
        print(decision.round(4).to_string(index=False), flush=True)
    print(summary.round(4).to_string(index=False), flush=True)
    plot_nested_prediction(experiment, summary, folds, list(METHODS))


if __name__ == "__main__":
    main()
