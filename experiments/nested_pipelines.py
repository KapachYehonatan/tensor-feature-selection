"""E18: nested-CV pipelines and held-out replication of discoveries on the 15-cohort set.

Feature sets (mean aggregation): Identity, Bacteria collapse, Gene collapse, signed average linkage r = 0.7 and signed
Bernoulli-join - bacteria. Six pipelines with one model family (scaled, class-balanced kernel L2 logistic): the whole
set (C tuned) and five label-based orderings cut at K (K and C tuned): Mann-Whitney, pooled t, mRMR with max and with
mean redundancy, and the L1 path. Stages 3-4 per outer fold: Mann-Whitney + BY (q = 0.10) on the outer training rows,
one-sided held-out p-values of the discoveries on the outer test rows, pooled per cohort into pi1.

Spec and decision rules: docs/research_log.md, E18; protocol: docs/stages/2_selection.md and docs/stages/3_test.md.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from datasets.catalog import COHORTS
from datasets.loading import load
from evaluation.clustering import member_mean_correlation
from evaluation.correction import replication_fold, replication_rate
from evaluation.selection import ORDERINGS, balanced_log_loss, nested_pipelines_fold, westfall_young
from experiments.nested_prediction import CORES, N_OUTER, PARKINSON, SEEDS, inner_splits, outer_splits
from experiments.runner import Experiment, fit_clusters
from methods.clustering import (AxisCollapse, FeatureContext, Identity, SignedAverageLinkage, SignedBacteriumJoin,
                                represent)
from methods.clustering.aggregation import mean
from methods.preprocessing import prevalence_filter
from reporting.plots import plot_nested_pipelines

METHODS = {"Identity": (Identity(), -1), "Bacteria collapse": (AxisCollapse("bacteria"), -1),
           "Gene collapse": (AxisCollapse("gene"), -1), "Signed average ρ² r = 0.7": (SignedAverageLinkage(level=.7), 0),
           "Signed Bernoulli-join - bacteria": (SignedBacteriumJoin(), 0)}  # (clustering, label column)
CLUSTERINGS = ("Signed average ρ² r = 0.7", "Signed Bernoulli-join - bacteria")  # the decision family
COLLAPSES = ("Bacteria collapse", "Gene collapse")  # baselines, raw p only
PIPELINES = ("Whole set", *ORDERINGS)
PREDICTION_MARGIN, REPLICATION_MARGIN = .01, .05
MIN_COHORTS = 8  # fewest cohorts with pi1 defined for the replication rule
EXPERIMENT = Experiment("nested_pipelines", COHORTS, methods=(), workers=4)  # 12 fold processes × 4 threads


def fold_setup(dataset, repeat, fold, experiment):
    """Data, outer split and prevalence-kept features of one outer fold (as E17).

    Args:
        dataset: Dataset name.
        repeat: Repeat index (seed SEEDS[repeat]).
        fold: Outer fold index.
        experiment: The Experiment.

    Returns:
        data, train, test, scope (cache key), kept columns, FeatureContext.
    """
    data = load(dataset)
    seed = SEEDS[repeat]
    train, test = outer_splits(data.y, seed)[fold]
    scope = f"fold_{fold}" if seed == 42 else f"r{repeat}_fold_{fold}"
    kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
    return data, train, test, scope, kept, FeatureContext(axes=data.feature_axes[kept])


def fold_task(dataset, repeat, fold, experiment):
    """Nested CV of every feature set and pipeline on one outer fold, and the held-out replication of discoveries.

    Args:
        dataset: Dataset name.
        repeat: Repeat index.
        fold: Outer fold index.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        Dict of tables: folds, curve, discoveries, predictions, held_out.
    """
    start = time.time()
    data, train, test, scope, kept, context = fold_setup(dataset, repeat, fold, experiment)
    X = data.X[:, kept].tocsr()
    splits = inner_splits(data.y[train], SEEDS[repeat] + 1000 * fold)
    key = dict(dataset=dataset, repeat=repeat, fold=fold)
    tables = {name: [] for name in ("folds", "curve", "discoveries", "predictions", "held_out")}
    n_samples = len(data.y)
    set_seconds = {}  # nested CV seconds per feature set, for the log line
    for name, (clustering, column) in METHODS.items():
        method_start = time.time()
        labels = fit_clusters(data, scope, train, kept, clustering, context, experiment)[0][:, column]
        Z, ids = represent(X, labels, train, mean)
        results, curve, path_length = nested_pipelines_fold(Z, data.y, train, test, splits, experiment.workers)
        seconds = time.time() - method_start
        set_seconds[name] = seconds
        for pipeline, result in results.items():
            tables["folds"].append(dict(key, n_samples=n_samples, method=name, pipeline=pipeline,
                                        n_columns=Z.shape[1], C=result["C"],
                                        K=result["K"], inner_loss=result["inner_loss"],
                                        auroc=roc_auc_score(data.y[test], result["probability"]),
                                        loss=balanced_log_loss(data.y[test], result["probability"]),
                                        path_length=path_length if pipeline == "L1 ordering" else np.nan,
                                        seconds=seconds))
            tables["predictions"].append(pd.DataFrame(dict(key, method=name, pipeline=pipeline, sample=test,
                                                           y=data.y[test], probability=result["probability"])))
        for row in curve:
            tables["curve"].append(dict(key, method=name, pipeline=row["pipeline"], K=row["K"], C=row["C"],
                                        inner_loss=row["inner_loss"],
                                        auroc=roc_auc_score(data.y[test], row["probability"])))

        # Stages 3-4: discoveries on the outer training rows, their evidence on the outer test rows
        discovered, p = replication_fold(Z[train], data.y[train], Z[test], data.y[test], workers=experiment.workers)
        unique, counts = np.unique(labels, return_counts=True)
        sizes = counts[np.searchsorted(unique, ids)][discovered]  # raw features per discovered column
        tables["discoveries"].append(dict(key, method=name, n_tested=Z.shape[1], n_discoveries=len(discovered),
                                          raw_features=int(sizes.sum()),
                                          median_size=float(np.median(sizes)) if len(sizes) else np.nan,
                                          n_held_out=int(np.sum(~np.isnan(p)))))
        tables["held_out"].append(pd.DataFrame(dict(key, method=name, p=p)))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    for row in tables["folds"]:
        row["peak_gb"] = peak
    per_set = ", ".join(f"{name} {seconds:.0f}" for name, seconds in set_seconds.items())
    print(f"{dataset} r{repeat} f{fold}: {time.time() - start:.0f} s ({per_set}), peak {peak:.1f} GB", flush=True)
    return {name: pd.concat(rows, ignore_index=True) if name in ("predictions", "held_out") else pd.DataFrame(rows)
            for name, rows in tables.items()}


def member_check(dataset, repeat, fold, experiment):
    """E16's rule on the signed Bernoulli-join partition of one outer fold: the Spearman correlation of every member
    of a cluster (of at least two members) with its cluster's mean column, on the outer training rows.

    Args:
        dataset, repeat, fold: The outer fold.
        experiment: The Experiment.

    Returns:
        Row with the member count, negative members and the smallest correlation.
    """
    data, train, _, scope, kept, context = fold_setup(dataset, repeat, fold, experiment)
    clustering, column = METHODS["Signed Bernoulli-join - bacteria"]
    labels = fit_clusters(data, scope, train, kept, clustering, context, experiment)[0][:, column]
    correlation = member_mean_correlation(data.X[train][:, kept], labels)
    members = correlation[~np.isnan(correlation)]
    return dict(dataset=dataset, repeat=repeat, fold=fold, clustered_members=len(members),
                negative_members=int(np.sum(members < 0)), min_correlation=members.min() if len(members) else np.nan)


def with_difference(table, keys):
    """Add each row's AUROC minus Identity's at the same cohort and keys (both are means over the same folds).

    Args:
        table: Rows with dataset, method, auroc and the keys.
        keys: Setting columns, e.g. ["pipeline"] or ["pipeline", "K"].

    Returns:
        The table with a difference column.
    """
    identity = table[table.method.eq("Identity")].set_index(["dataset", *keys]).auroc.rename("identity_auroc")
    table = table.join(identity, on=["dataset", *keys])
    return table.assign(difference=table.auroc - table.identity_auroc).drop(columns="identity_auroc")


def cohort_tables(folds, curve, discoveries, held_out):
    """Cohort-level tables: prediction summary, K curve and replication.

    Args:
        folds, curve, discoveries, held_out: The fold-level tables.

    Returns:
        summary (per cohort, set and pipeline), k_curve (per cohort, set, ordering and K), replication (per cohort and
        set).
    """
    summary = (folds.groupby(["dataset", "method", "pipeline"])
               .agg(auroc=("auroc", "mean"), auroc_fold_sd=("auroc", "std"), loss=("loss", "mean"),
                    median_C=("C", "median"), median_K=("K", "median"), median_path_length=("path_length", "median"),
                    n_columns=("n_columns", "median"), n_folds=("auroc", "size"))
               .reset_index())
    k_curve = curve.groupby(["dataset", "method", "pipeline", "K"]).agg(auroc=("auroc", "mean")).reset_index()
    pi1 = (held_out.groupby(["dataset", "method"]).p
           .agg(pi1=replication_rate, n_held_out=lambda p: int(p.notna().sum())))
    replication = (discoveries.groupby(["dataset", "method"])
                   .agg(discoveries_per_fold=("n_discoveries", "median"), raw_features_per_fold=("raw_features", "median"),
                        resolution=("median_size", "median"), n_tested=("n_tested", "median"))
                   .join(pi1).reset_index())
    return with_difference(summary, ["pipeline"]), with_difference(k_curve, ["pipeline", "K"]), replication


def merge_parkinson(differences):
    """Average the four Parkinson's cohorts into one unit (the sensitivity check).

    Args:
        differences: Cohorts × tests table.

    Returns:
        The table with the Parkinson's rows replaced by their mean.
    """
    parkinson = differences.index.isin(PARKINSON)
    if not parkinson.any():
        return differences
    return pd.concat([differences[~parkinson], differences[parkinson].mean().to_frame("Parkinson").T])


def family_rows(differences, rule, margin, labels=("better", "worse")):
    """Paired Wilcoxon signed-rank tests over cohorts with Westfall-Young adjusted p-values over the family, the verdict,
    and the same adjustment with the Parkinson's cohorts merged.

    Args:
        differences: Cohorts × tests table of differences to Identity; columns are (method, pipeline).
        rule: Name of the rule.
        margin: Smallest median difference that counts.
        labels: Verdicts for a positive and a negative difference.

    Returns:
        One row per test.
    """
    raw, adjusted = westfall_young(differences.to_numpy())
    merged = merge_parkinson(differences)
    _, merged_adjusted = westfall_young(merged.to_numpy())
    median = differences.median().to_numpy()
    rows = pd.DataFrame(dict(rule=rule, method=differences.columns.get_level_values(0),
                             pipeline=differences.columns.get_level_values(1), n_cohorts=len(differences),
                             median_difference=median, cohorts_above=(differences > 0).sum().to_numpy(), raw_p=raw,
                             adjusted_p=adjusted, parkinson_merged_median=merged.median().to_numpy(),
                             parkinson_merged_adjusted_p=merged_adjusted))
    rows["verdict"] = np.select([(adjusted < .05) & (median >= margin), (adjusted < .05) & (median <= -margin)],
                                labels, "no clear difference")
    return rows


def decision_table(summary, replication):
    """Both E18 rules. Prediction: the 2 clusterings × 6 pipelines against Identity (Westfall-Young over the 12), the
    collapse baselines with raw p only. Replication: pi1 of the 2 clusterings against Identity, over cohorts where all
    three are defined (not assessable with fewer than MIN_COHORTS).

    Args:
        summary: Output of cohort_tables (prediction summary).
        replication: Output of cohort_tables (replication).

    Returns:
        Decision table.
    """
    differences = summary.pivot(index="dataset", columns=["method", "pipeline"], values="difference")
    prediction = family_rows(differences[[(method, pipeline) for method in CLUSTERINGS for pipeline in PIPELINES]],
                             "prediction", PREDICTION_MARGIN)
    collapses = differences[[(method, pipeline) for method in COLLAPSES for pipeline in PIPELINES]]
    baselines = pd.DataFrame(dict(rule="prediction baseline", method=collapses.columns.get_level_values(0),
                                  pipeline=collapses.columns.get_level_values(1), n_cohorts=len(collapses),
                                  median_difference=collapses.median().to_numpy(),
                                  cohorts_above=(collapses > 0).sum().to_numpy(),
                                  raw_p=westfall_young(collapses.to_numpy())[0], verdict="raw p only"))
    pi1 = replication.pivot(index="dataset", columns="method", values="pi1")[["Identity", *CLUSTERINGS]].dropna()
    if len(pi1) < MIN_COHORTS:
        rows = pd.DataFrame(dict(rule="replication", method=list(CLUSTERINGS), pipeline="BY discoveries",
                                 n_cohorts=len(pi1), verdict="not assessable"))
    else:
        gain = pi1[list(CLUSTERINGS)].sub(pi1.Identity, axis=0)
        gain.columns = pd.MultiIndex.from_tuples([(method, "BY discoveries") for method in CLUSTERINGS])
        rows = family_rows(gain, "replication", REPLICATION_MARGIN, ("higher", "lower"))
    return pd.concat([prediction, baselines, rows], ignore_index=True)


def main():
    """Command line: run the outer folds (unless --plot-only; finished folds are kept in tables/parts), then summarise.
    --member-check instead fits (or loads) the signed Bernoulli-join partitions of the chosen folds and checks them;
    run it first with --processes 6: a partition fit is single-threaded but needs up to about 30 GB."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--repeats", type=int, default=len(SEEDS), help="Outer repeats (seeds 42, 43, ...).")
    parser.add_argument("--processes", type=int, default=12, help="Outer folds run at once.")
    parser.add_argument("--workers", type=int, default=None, help="Threads per process (default: CORES // processes).")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--member-check", action="store_true", help="Check the signed Bernoulli-join partitions.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    tables, parts = experiment.tables, experiment.tables / "parts"
    worker = replace(experiment, workers=args.workers or max(1, CORES // args.processes))
    # Cohorts interleaved, so the folds running at once are of different sizes (memory)
    tasks = [(dataset, repeat, fold) for repeat in range(args.repeats) for fold in range(N_OUTER)
             for dataset in args.datasets]
    if args.member_check:
        rows = []
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            for row in pool.map(member_check, *zip(*tasks), [worker] * len(tasks)):
                print(row, flush=True)
                rows.append(row)
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(tables / "member_check.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        return
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        tasks = [task for task in tasks if not (parts / "{}_r{}_f{}.csv".format(*task)).exists()]
        print(f"{len(tasks)} outer folds to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = {pool.submit(fold_task, *task, worker): task for task in tasks}
            # Write each fold as soon as it finishes, so a stopped run keeps every finished fold
            for future in as_completed(futures):
                stem = "{}_r{}_f{}".format(*futures[future])
                result = future.result()
                result["predictions"].to_csv(parts / f"{stem}_predictions.csv.gz", index=False)
                result["held_out"].to_csv(parts / f"{stem}_held_out.csv.gz", index=False)
                result["curve"].to_csv(parts / f"{stem}_curve.csv", index=False)
                result["discoveries"].to_csv(parts / f"{stem}_discoveries.csv", index=False)
                result["folds"].to_csv(parts / f"{stem}.csv", index=False)  # written last: marks the fold done

    # Gather the finished folds of the chosen cohorts
    stems = [path.name[:-len(".csv")] for path in sorted(parts.glob("*_f[0-9].csv"))
             if path.name.split("_r")[0] in args.datasets]
    gather = lambda suffix: pd.concat([pd.read_csv(parts / f"{stem}{suffix}") for stem in stems], ignore_index=True)
    folds, curve, discoveries = gather(".csv"), gather("_curve.csv"), gather("_discoveries.csv")
    held_out = gather("_held_out.csv.gz")
    folds.to_csv(tables / "fold_results.csv", index=False)
    curve.to_csv(tables / "k_curve_folds.csv", index=False)
    discoveries.to_csv(tables / "discoveries.csv", index=False)
    held_out.to_csv(tables / "held_out_p.csv.gz", index=False)
    gather("_predictions.csv.gz").to_csv(tables / "outer_predictions.csv.gz", index=False)
    summary, k_curve, replication = cohort_tables(folds, curve, discoveries, held_out)
    summary.to_csv(tables / "cohort_summary.csv", index=False)
    k_curve.to_csv(tables / "k_curve.csv", index=False)
    replication.to_csv(tables / "replication.csv", index=False)
    pd.set_option("display.width", 250)
    decision = None
    if folds.dataset.nunique() >= 5:
        decision = decision_table(summary, replication)
        decision.to_csv(tables / "decision.csv", index=False)
        print(decision.round(4).to_string(index=False), flush=True)
    print(summary.round(4).to_string(index=False), flush=True)
    print(replication.round(4).to_string(index=False), flush=True)
    plot_nested_pipelines(experiment, summary, folds, k_curve, replication, decision, list(METHODS), list(PIPELINES))


if __name__ == "__main__":
    main()
