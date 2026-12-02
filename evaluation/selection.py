"""Stage 2 evaluation: how good is the ranking? Top-K CV prediction and redundancy."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from methods.clustering.aggregation import standardized_ranks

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


def held_out_k_auroc(predictions, ks):
    """CV AUROC with K chosen on held-out folds, per dataset and method.

    For each fold, K is the candidate with the highest mean AUROC over the other folds (ties: the smallest K), and
    that K's AUROC on the fold is kept; the result is the mean over folds. The fold's own AUROC never chooses its K.

    Args:
        predictions: One row per validation sample with dataset, method, fold, requested_k, y, probability.
        ks: Candidate K values (values missing from the table are skipped).

    Returns:
        DataFrame with dataset, method, auroc_selected_k and selected_k (the median chosen K over folds).
    """
    part = predictions[predictions.requested_k.isin(ks)]
    folds = pd.DataFrame([dict(dataset=dataset, method=method, requested_k=k, fold=fold,
                               auroc=roc_auc_score(group.y, group.probability))
                          for (dataset, method, k, fold), group
                          in part.groupby(["dataset", "method", "requested_k", "fold"])])
    rows = []
    for (dataset, method), group in folds.groupby(["dataset", "method"]):
        auroc = group.pivot(index="fold", columns="requested_k", values="auroc")  # folds × K
        # Mean over the other folds: (sum over all folds - own fold) / (folds - 1)
        others = (auroc.to_numpy().sum(axis=0) - auroc.to_numpy()) / (len(auroc) - 1)
        chosen = others.argmax(axis=1)
        rows.append(dict(dataset=dataset, method=method,
                         auroc_selected_k=auroc.to_numpy()[np.arange(len(auroc)), chosen].mean(),
                         selected_k=int(np.median(auroc.columns[chosen]))))
    return pd.DataFrame(rows)


def nearest_rho2(ranks, queries):
    """Largest Spearman rho^2 of each query column with any other column.

    Args:
        ranks: Samples × columns standardized ranks.
        queries: Query column indices.

    Returns:
        Max rho^2 per query.
    """
    n, m = ranks.shape
    step = max(1, 50_000_000 // m)  # keeps each block × m matrix near 400 MB
    best = np.empty(len(queries))
    for start in range(0, len(queries), step):
        block = queries[start:start + step]
        rho2 = (ranks[:, block].T @ ranks / n) ** 2
        rho2[np.arange(len(block)), block] = -1  # exclude the column itself
        best[start:start + len(block)] = rho2.max(axis=1)
    return best


def set_redundancy(Z, columns, max_queries=MAX_REDUNDANCY_FEATURES):
    """Nearest-neighbour redundancy (NNR) of a feature set: the mean over its features of the largest
    Spearman rho^2 with another feature of the set; and its chance level.

    The chance level is the same statistic after shuffling each column's samples independently: same set
    size, sample size and marginals, no dependence. Above max_queries features, the mean is taken over a
    random max_queries of them (seed 42), each still against the whole set, which keeps it unbiased.

    Args:
        Z: Samples × clusters matrix.
        columns: Columns of the set.
        max_queries: Largest number of features whose nearest neighbour is computed.

    Returns:
        NNR, chance NNR; NaN for fewer than 2 columns that vary.
    """
    columns = np.asarray(columns)
    ranks = standardized_ranks(Z[:, columns].toarray()) if len(columns) else np.empty((Z.shape[0], 0))
    ranks = ranks[:, ranks.any(axis=0)]  # constant columns have no correlation
    m = ranks.shape[1]
    if m < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(MODEL_SEED)
    queries = np.sort(rng.choice(m, max_queries, replace=False)) if m > max_queries else np.arange(m)
    shuffled = rng.permuted(ranks, axis=0)
    return nearest_rho2(ranks, queries).mean(), nearest_rho2(shuffled, queries).mean()
