"""Stage 2 evaluation: how good is the ranking? Top-K CV prediction and redundancy."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_SEED = 42
MAX_REDUNDANCY_FEATURES = 10_000


def new_model():
    """Scaled, class-balanced L2 logistic regression (C = 1), fitted on training rows only."""
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                                            random_state=MODEL_SEED, solver="liblinear"))


def predict_top_k(Z_train, y_train, Z_valid, ks):
    """Validation probabilities from the first K ranked columns, for each K.

    Args:
        Z_train, Z_valid: Training / validation rows, columns already in ranking order.
        y_train: Training labels.
        ks: Requested K values; K beyond the number of columns uses all columns.

    Returns:
        Dict K -> validation probabilities of label 1 (training prevalence if no columns).
    """
    probabilities = {}
    for k in ks:
        effective_k = min(k, Z_train.shape[1])
        if effective_k == 0:
            probabilities[k] = np.full(Z_valid.shape[0], np.mean(y_train))
            continue
        model = new_model().fit(Z_train[:, :effective_k], y_train)
        probabilities[k] = model.predict_proba(Z_valid[:, :effective_k])[:, 1]
    return probabilities


def point_metrics(y, probability):
    """Classification metrics of predicted probabilities.

    Args:
        y: Binary labels.
        probability: Predicted probability of label 1.

    Returns:
        Dict of AUROC, and precision, recall and F1 at the 0.5 cutoff.
    """
    predicted = probability >= .5
    return dict(auroc=roc_auc_score(y, probability), precision=precision_score(y, predicted, zero_division=0),
                recall=recall_score(y, predicted, zero_division=0), f1=f1_score(y, predicted, zero_division=0))


def summarize_predictions(predictions):
    """Per dataset, method and K: mean and SD of fold metrics, and metrics of pooled out-of-fold predictions.

    Args:
        predictions: One row per validation sample with dataset, method, fold, requested_k, y, probability.

    Returns:
        Summary dataframe.
    """
    rows = []
    for (dataset, method, k), group in predictions.groupby(["dataset", "method", "requested_k"]):
        folds = pd.DataFrame([point_metrics(fold.y, fold.probability) for _, fold in group.groupby("fold")])
        pooled = point_metrics(group.y, group.probability)
        rows.append(dict(dataset=dataset, method=method, requested_k=k, auroc_fold_sd=folds.auroc.std(),
                         **{f"{name}_cv_mean": folds[name].mean() for name in folds},
                         **{f"{name}_pooled_oof": value for name, value in pooled.items()}))
    return pd.DataFrame(rows)


def mean_absolute_correlation(Z, columns):
    """Redundancy of a feature set: average |Pearson r| over all pairs of its columns.

    Args:
        Z: Samples × clusters matrix.
        columns: Columns of the set.

    Returns:
        Mean absolute correlation; NaN for fewer than 2 or more than 10,000 columns.
    """
    k = len(columns)
    if k < 2 or k > MAX_REDUNDANCY_FEATURES:
        return np.nan
    correlation = np.abs(np.corrcoef(Z[:, list(columns)].toarray(), rowvar=False))
    return float((correlation.sum() - np.trace(correlation)) / (k * (k - 1)))
