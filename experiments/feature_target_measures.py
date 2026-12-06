"""E15: feature-target metrics from different families for the six shortlisted feature sets (mean aggregation) on 16
cohorts, one number per cohort and method.

All samples, centred on label permutations: AUROC effect density, balanced information density, concentration C(1%),
Chatterjee xi density, dispersion (Fligner-Killeen) density, direction balance; interaction information, ReliefF
density, factor-adjusted association density, non-linear GCM, synergy (PID), unique signal density. Seed-42 5-fold
CV with one model (`new_model`): Top-K AUROC (K chosen on held-out folds), whole-set AUROC, calibration slope, share
of the signal outside the Top-100, learning-curve ratio. The FOCI count was dropped after the pilot (research log).

Spec: docs/research_log.md, E15 and its enrichment; definitions: docs/stages/2_selection.md.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from datasets.catalog import REAL_DATASETS
from evaluation.selection import (calibration_slope, chatterjee_xi_chunk, factor_adjusted_chunk, fligner_chunk,
                                  held_out_k_auroc, interaction_information, marginal_statistics, new_model,
                                  nonlinear_gcm, pid_synergy, predict_top_k, rank_gram, relieff_chunk,
                                  relieff_neighbours, set_summaries, top_factors, unique_signal, value_bin_codes)
from experiments.marginal_summaries import CORES, EXPERIMENT as E13
from experiments.parallel import scope_data
from experiments.runner import fit_clusters, fit_methods, scopes
from methods.clustering import FeatureContext, represent
from methods.clustering.aggregation import mean
from methods.selection import rank_features, scaled_ranks
from reporting.plots import plot_feature_target_measures

CANDIDATE_K = (2, 5, 10, 20, 50, 100)  # E12 grid of the held-out choice of K
EXPERIMENT = replace(E13, name="feature_target_measures",
                     methods=tuple(replace(method, aggregation=mean) for method in E13.methods),
                     fine_k=CANDIDATE_K[:2], coarse_k=CANDIDATE_K[2:])
N_MARGINAL, N_SMALL = 20, 5  # label permutations: 20 for cheap metrics, 5 for ReliefF, Fligner-Killeen and GCM
TOP_PAIRS, TOP_COLUMNS, OUTSIDE_TOP, N_FACTORS = 10, 1000, 100, 5
MIN_SIGNAL = .02  # smallest whole-set AUROC above 1/2 for the two predictive ratios
METRICS = {"auroc_density": "AUROC effect density", "information_density": "Balanced information density",
           "concentration": "Concentration C(1%)", "xi_density": "Chatterjee ξ density",
           "dispersion_density": "Dispersion (Fligner-Killeen) density", "direction_balance": "Direction balance",
           "interaction_information": "Interaction information (Top-10)", "relieff_density": "ReliefF density",
           "factor_adjusted_density": "Factor-adjusted association density", "nonlinear_gcm": "Non-linear GCM (Top-10)",
           "synergy": "Synergy, PID (Top-10)", "unique_signal_density": "Unique signal density (Top-1000)",
           "auroc_top_k": "CV AUROC, Top-K (held-out K)", "auroc_whole_set": "CV AUROC, whole set",
           "calibration_slope": "Calibration slope", "signal_outside_top": "Signal outside the Top-100",
           "learning_curve_ratio": "Learning-curve ratio (half / full)"}
GROUPS = {"Marginal": list(METRICS)[:6], "Conditional": list(METRICS)[6:12], "Predictive": list(METRICS)[12:]}
REFERENCE_LINES = {**{metric: 0 for metric in ("auroc_density", "information_density", "xi_density",
                                               "dispersion_density", "interaction_information", "relieff_density",
                                               "factor_adjusted_density", "nonlinear_gcm", "synergy",
                                               "unique_signal_density")},
                   "direction_balance": .5, "calibration_slope": 1, "auroc_top_k": .5, "auroc_whole_set": .5}


def centred(values):
    """Real-label value minus the mean over permutations, and the permutation SD.

    Args:
        values: Real-label value first, then one value per permutation.

    Returns:
        Excess, null SD.
    """
    values = np.asarray(values, dtype=float)
    return values[0] - values[1:].mean(), values[1:].std(ddof=1)


def excess_share(part, total):
    """Share of the total excess (over permutations) held by a part; NaN if the total excess is below 2 null SD.

    Args:
        part, total: Real-label value first, then one per permutation.

    Returns:
        The share.
    """
    total_excess, total_sd = centred(total)
    return centred(part)[0] / total_excess if total_excess >= 2 * total_sd else np.nan


def all_sample_metrics(data, scope, train, kept, method, Y, experiment):
    """All-sample metrics of one feature set (row 0 of Y: real labels, then permutations).

    Args:
        data: The Dataset.
        scope, train, kept: The full-data scope, its rows and prevalence-kept features.
        method: The Method (partition and aggregation).
        Y: Label rows, real first.
        experiment: The Experiment.

    Returns:
        Dict of metric values, their null SDs and extras.
    """
    X = data.X[:, kept].tocsr()
    context = FeatureContext(axes=data.feature_axes[kept])
    labels = fit_clusters(data, scope, train, kept, method.clustering, context, experiment)[0][:, method.level]
    Z, ids = represent(X, labels, train, method.aggregation)
    Z = Z.tocsc()
    n, m = Z.shape

    # Marginal statistics on all label rows; today's order (Mann-Whitney p) per row
    test = marginal_statistics(Z, experiment.workers)
    auroc, signed, information, orders, real_p = [], [], [], [], None
    for batch in np.array_split(Y, 3):
        effects, p = test(batch, ks=False)
        auroc.append(effects["auroc"])
        signed.append(effects["auroc_signed"])
        information.append(effects["information"])
        orders += [rank_features(row, ids, False)[:TOP_COLUMNS] for row in p["auroc"]]
        real_p = p["auroc"][0] if real_p is None else real_p
    auroc, signed, information = np.vstack(auroc), np.vstack(signed), np.vstack(information)
    auroc_summary = set_summaries(auroc[0], auroc[1:], real_p)
    information_summary = set_summaries(information[0], information[1:], real_p)
    direction = excess_share(np.where(signed > 0, auroc, 0).sum(axis=1), auroc.sum(axis=1))
    del auroc, signed, information

    # One pass over the columns' scaled ranks: ReliefF, Chatterjee xi, Fligner-Killeen, factor-adjusted association
    gram = rank_gram(Z)
    neighbours = relieff_neighbours(gram, Y[:N_SMALL + 1])
    factors = top_factors(gram, N_FACTORS)
    rng = np.random.default_rng(experiment.seed)
    relieff, fligner = np.zeros(N_SMALL + 1), np.zeros(N_SMALL + 1)
    xi, factor = np.zeros(len(Y)), np.zeros(len(Y))
    chunk = max(32, 3_000_000 // (len(Y) * n))
    for start in range(0, m, chunk):
        ranks = scaled_ranks(Z[:, start:start + chunk].toarray())
        relieff += relieff_chunk(ranks, neighbours).sum(axis=1)
        fligner += fligner_chunk(ranks, Y[:N_SMALL + 1]).sum(axis=1)
        xi += chatterjee_xi_chunk(ranks, Y, rng).sum(axis=1)
        factor += factor_adjusted_chunk(ranks, factors, Y).sum(axis=1)

    # Top columns of each label row: interaction information, synergy and GCM (Top-10), unique signal (Top-1000)
    interaction, synergy, unique, gcm = [], [], [], []
    for row, (order, labels_row) in enumerate(zip(orders, Y)):
        bins = value_bin_codes(Z[:, order[:TOP_PAIRS]])
        interaction.append(interaction_information(bins, labels_row))
        synergy.append(pid_synergy(bins, labels_row))
        unique.append(unique_signal(scaled_ranks(Z[:, order].toarray()), labels_row))
        if row <= N_SMALL:
            gcm.append(nonlinear_gcm(scaled_ranks(Z[:, order[:TOP_PAIRS]].toarray()), labels_row,
                                     experiment.seed, experiment.workers))

    values = dict(n_columns=m,
                  auroc_density=auroc_summary["density"], auroc_density_null_sd=auroc_summary["density_null_sd"],
                  information_density=information_summary["density"],
                  information_density_null_sd=information_summary["density_null_sd"],
                  concentration=auroc_summary["concentration_0.01"], direction_balance=direction,
                  interaction_information_real=interaction[0])
    for name, row_values in (("interaction_information", interaction), ("relieff_density", relieff / m),
                             ("xi_density", xi / m), ("dispersion_density", fligner / m),
                             ("factor_adjusted_density", factor / m), ("nonlinear_gcm", gcm), ("synergy", synergy),
                             ("unique_signal_density", unique)):
        values[name], values[f"{name}_null_sd"] = centred(row_values)
    return values


def cv_predictions(data, experiment):
    """Top-K probabilities and whole-set fits of every method on the seed-42 folds (fitted on training rows).

    Args:
        data: The Dataset.
        experiment: The Experiment.

    Returns:
        Top-K prediction rows, whole-set rows (one per fold and method), whole-set out-of-fold probability rows.
    """
    predictions, whole, out_of_fold = [], [], []
    y = data.y
    for scope, train, valid in scopes(y, experiment.n_folds, experiment.seed)[:-1]:
        fold = int(scope.split("_")[1])
        half = train_test_split(train, train_size=.5, stratify=y[train], random_state=experiment.seed + fold)[0]
        for method in experiment.methods:
            fitted = fit_methods(data, scope, train, replace(experiment, methods=(method,)))[method]
            Z, ranking = fitted["Z"], fitted["ranking"]
            probabilities = predict_top_k(Z[train][:, ranking], y[train], Z[valid][:, ranking], CANDIDATE_K)
            predictions += [pd.DataFrame(dict(dataset=data.name, method=method.name, fold=fold, requested_k=k,
                                              y=y[valid], probability=probability))
                            for k, probability in probabilities.items()]
            # Whole set; the same without the training Top-100; the same on half the training rows
            probability = new_model().fit(Z[train], y[train]).predict_proba(Z[valid])[:, 1]
            outside = np.setdiff1d(np.arange(Z.shape[1]), ranking[:OUTSIDE_TOP])
            outside_probability = new_model().fit(Z[train][:, outside], y[train]).predict_proba(Z[valid][:, outside])[:, 1]
            half_probability = new_model().fit(Z[half], y[half]).predict_proba(Z[valid])[:, 1]
            whole.append(dict(dataset=data.name, method=method.name, fold=fold,
                              auroc=roc_auc_score(y[valid], probability),
                              auroc_outside_top=roc_auc_score(y[valid], outside_probability),
                              auroc_half=roc_auc_score(y[valid], half_probability)))
            out_of_fold.append(pd.DataFrame(dict(method=method.name, y=y[valid], probability=probability)))
    return predictions, whole, out_of_fold


def predictive_metrics(predictions, whole, out_of_fold):
    """Per-method CV metrics of one cohort from the fold results.

    Args:
        predictions, whole, out_of_fold: Outputs of cv_predictions.

    Returns:
        Dict method -> dict of metric values.
    """
    top_k = held_out_k_auroc(pd.concat(predictions, ignore_index=True), CANDIDATE_K).set_index("method")
    fold_means = pd.DataFrame(whole).groupby("method")[["auroc", "auroc_outside_top", "auroc_half"]].mean()
    pooled = pd.concat(out_of_fold, ignore_index=True)
    result = {}
    for method, row in fold_means.iterrows():
        signal = row.auroc - .5
        rows = pooled[pooled.method.eq(method)]
        result[method] = dict(auroc_top_k=top_k.loc[method, "auroc_selected_k"],
                              selected_k=top_k.loc[method, "selected_k"], auroc_whole_set=row.auroc,
                              calibration_slope=calibration_slope(rows.y.to_numpy(), rows.probability.to_numpy()),
                              signal_outside_top=(row.auroc_outside_top - .5) / signal if signal >= MIN_SIGNAL else np.nan,
                              learning_curve_ratio=(row.auroc_half - .5) / signal if signal >= MIN_SIGNAL else np.nan,
                              auroc_outside_top=row.auroc_outside_top, auroc_half=row.auroc_half)
    return result


def cohort_tables(dataset, experiment):
    """All metrics of every method on one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment.

    Returns:
        Measure rows, prediction table.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, -1, experiment)
    rng = np.random.default_rng(experiment.seed)  # E13's permutations: the first is skipped
    permutations = np.array([rng.permutation(data.y) for _ in range(N_MARGINAL + 1)])[1:]
    Y = np.vstack((data.y, permutations))
    rows = []
    for method in experiment.methods:
        method_start = time.time()
        rows.append(dict(dataset=dataset, method=method.name, n_samples=len(data.y),
                         **all_sample_metrics(data, scope, train, kept, method, Y, experiment)))
        print(f"{dataset} {method.name}: all-sample metrics {time.time() - method_start:.0f} s", flush=True)
    cv_start = time.time()
    predictions, whole, out_of_fold = cv_predictions(data, experiment)
    predictive = predictive_metrics(predictions, whole, out_of_fold)
    for row in rows:
        row.update(predictive[row["method"]])
    predictions = pd.concat(predictions, ignore_index=True)
    print(f"{dataset}: CV {time.time() - cv_start:.0f} s, total {time.time() - start:.0f} s", flush=True)
    return rows, predictions


def agreement_table(measures):
    """Spearman between every two metrics over the methods of each cohort.

    Args:
        measures: One row per cohort and method.

    Returns:
        One row per cohort and metric pair.
    """
    rows = []
    for dataset, cohort in measures.groupby("dataset"):
        for first, second in combinations(METRICS, 2):
            rho = spearmanr(cohort[first], cohort[second]).statistic
            rows.append(dict(dataset=dataset, first=first, second=second, spearman=rho))
    return pd.DataFrame(rows)


def method_summary(measures, reference="Identity"):
    """Median of each metric per method, and the paired difference to the reference (descriptive).

    Args:
        measures: One row per cohort and method.
        reference: Method the others are compared with.

    Returns:
        One row per method and metric.
    """
    wide = {metric: measures.pivot(index="dataset", columns="method", values=metric) for metric in METRICS}
    rows = []
    for metric, table in wide.items():
        for method in table:
            difference = (table[method] - table[reference]).dropna()
            nonzero = difference[difference != 0]
            rows.append(dict(metric=metric, method=method, median=table[method].median(),
                             median_difference_to_reference=difference.median(),
                             cohorts_above_reference=int((difference > 0).sum()), n_cohorts=len(difference),
                             wilcoxon_p=wilcoxon(nonzero).pvalue if method != reference and len(nonzero) > 1
                             else np.nan))
    return pd.DataFrame(rows)


def main():
    """Command line: score the cohorts (unless --plot-only), summarise, draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(REAL_DATASETS), help="Cohorts (default: all 16).")
    parser.add_argument("--processes", type=int, default=6, help="Cohorts scored at once.")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    tables = experiment.tables
    if not args.plot_only:
        processes = min(args.processes, len(args.datasets))
        worker = replace(experiment, workers=max(1, CORES // processes))
        with ProcessPoolExecutor(processes) as pool:
            results = list(pool.map(cohort_tables, args.datasets, [worker] * len(args.datasets)))
        tables.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row for rows, _ in results for row in rows]).to_csv(tables / "measures.csv", index=False)
        pd.concat([predictions for _, predictions in results]).to_csv(tables / "predictions.csv.gz", index=False)
    measures = pd.read_csv(tables / "measures.csv")
    agreement = agreement_table(measures)
    agreement.to_csv(tables / "agreement.csv", index=False)
    method_summary(measures).to_csv(tables / "method_summary.csv", index=False)
    plot_feature_target_measures(experiment, measures, agreement, METRICS, GROUPS, REFERENCE_LINES)


if __name__ == "__main__":
    main()
