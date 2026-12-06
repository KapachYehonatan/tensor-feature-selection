"""Stage 2 evaluation: how good is the ranking? Top-K CV prediction and redundancy; marginal effect statistics of
every column and their feature-set summaries (docs/stages/2_selection.md)."""
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.special import kolmogorov, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from methods.clustering.aggregation import standardized_ranks
from methods.statistical_tests import WORKERS, log_likelihood_ratio, pooled_ranks, run_chunks, value_bins

MODEL_SEED = 42
MAX_REDUNDANCY_FEATURES = 10_000
MARGINAL_STATISTICS = {"auroc": "AUROC effect", "presence": "Presence effect",
                       "abundance": "Abundance-when-present effect", "information": "Balanced information",
                       "ks": "KS distance", "tail": "Upper-tail effect"}
TAIL_QUANTILE = .9  # tail cutoff: this quantile of each column's non-zero values
CONCENTRATION_Q = (.001, .01, .1)
STOREY_LAMBDA = .5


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


def marginal_statistics(Z, workers=WORKERS):
    """Prepare the marginal effect statistics of every column against binary labels (docs/stages/2_selection.md).

    The label-free work (ranks, bins, tail indicators) is done once; the returned function maps a batch of label
    vectors to effects, so label permutations reuse it.

    Args:
        Z: Samples × columns nonnegative sparse matrix without constant columns.
        workers: Threads over column chunks.

    Returns:
        test(Y, p_values=True, ks=True) -> (effects, p): dicts statistic -> batch × columns arrays (p is None if
        not requested; ks=False skips the KS distance, the only slow statistic). All label vectors of a batch must
        have the same number of cases (as permutations do).
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64, copy=True)
    Z.sum_duplicates()
    Z.eliminate_zeros()
    n = Z.shape[0]
    ranks, zero_ranks, tie_terms = pooled_ranks(Z, workers)
    presence, high, bin_sizes = value_bins(Z)
    tail = tail_indicator(Z, TAIL_QUANTILE)
    n_detected = np.diff(Z.indptr)
    n_zero = n - n_detected
    n_tail = np.diff(tail.indptr)
    nonzero_ties = tie_terms - (n_zero.astype(np.float64) ** 3 - n_zero)  # tie terms without the zero group

    def test(Y, p_values=True, ks=True):
        """Effects (and p-values) for label vectors Y (batch × samples)."""
        groups = np.atleast_2d(Y).astype(np.float64)
        n1 = groups[0].sum()
        n0 = n - n1
        rank_sum = np.asarray(groups @ ranks)
        cases_detected = np.asarray(groups @ presence, dtype=np.float64)
        cases_high = np.asarray(groups @ high, dtype=np.float64)
        cases_tail = np.asarray(groups @ tail, dtype=np.float64)
        effects, p = {}, {}

        # AUROC over all samples: zeros share one rank
        u = rank_sum + n1 * zero_ranks - n1 * (n1 + 1) / 2
        effects["auroc"] = (u / (n0 * n1) - .5) ** 2

        # Prevalence and upper tail: shares of cases and controls
        effects["presence"], presence_p = share_difference(cases_detected, n_detected, n1, n0)
        effects["tail"], tail_p = share_difference(cases_tail, n_tail, n1, n0)

        # AUROC among detected samples: a non-zero's rank among non-zeros is its pooled rank minus the zero count
        controls_detected = n_detected - cases_detected
        u_detected = rank_sum + cases_detected * (zero_ranks - n_zero) - cases_detected * (cases_detected + 1) / 2
        defined = (cases_detected >= 2) & (controls_detected >= 2)
        pairs = np.where(defined, cases_detected * controls_detected, np.nan)
        effects["abundance"] = (u_detected / pairs - .5) ** 2

        # Balanced information of the zero / low / high bins: Jensen-Shannon divergence of the class frequencies
        cases_bins = np.stack((n1 - cases_detected, cases_detected - cases_high, cases_high), axis=-1)
        case_freq = cases_bins / n1
        control_freq = (bin_sizes[None] - cases_bins) / n0
        mixture = (case_freq + control_freq) / 2
        effects["information"] = (.5 * xlogy(case_freq, case_freq) + .5 * xlogy(control_freq, control_freq)
                                  - xlogy(mixture, mixture)).sum(axis=-1)

        # Largest gap between the class distribution functions
        if ks:
            effects["ks"] = ks_distance(Z, groups, n1, n0, workers)
        if not p_values:
            return effects, None

        p["auroc"] = rank_p_values(u, n1 * n0, n + 0. * u, tie_terms)
        p["presence"], p["tail"] = presence_p, tail_p
        p["abundance"] = np.where(defined, rank_p_values(u_detected, pairs, n_detected + 0. * u, nonzero_ties), np.nan)
        g_test = 2 * log_likelihood_ratio(bin_sizes[None], cases_bins, n1)
        df = (bin_sizes > 0).sum(axis=1) - 1
        p["information"] = np.where(df > 0, stats.chi2.sf(g_test, np.maximum(df, 1)), 1.)
        if ks:
            p["ks"] = kolmogorov(effects["ks"] * np.sqrt(n1 * n0 / n))
        return effects, p

    return test


def share_difference(cases_count, total_count, n1, n0):
    """Squared difference of the share of cases and of controls with an indicator, and its two-proportion z p-value.

    Args:
        cases_count: Cases with the indicator, batch × columns.
        total_count: Samples with the indicator, per column.
        n1, n0: Numbers of cases and controls.

    Returns:
        Effect (batch × columns), two-sided p-value (1 where the indicator is constant).
    """
    difference = cases_count / n1 - (total_count - cases_count) / n0
    pooled = total_count / (n1 + n0)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(se > 0, 2 * stats.norm.sf(np.abs(difference) / se), 1.)
    return difference ** 2, p


def rank_p_values(u, pairs, n_ranked, tie_terms):
    """Two-sided asymptotic Mann-Whitney p-values with tie and continuity correction (as scipy's "asymptotic").

    Args:
        u: U statistics of the cases, batch × columns.
        pairs: Number of case-control pairs (n1 n0), broadcastable.
        n_ranked: Number of ranked samples, broadcastable.
        tie_terms: Sum of (t^3 - t) over tied groups among the ranked samples, per column.

    Returns:
        P-values (1 where the variance is 0).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = pairs / 12 * ((n_ranked + 1) - tie_terms / (n_ranked * (n_ranked - 1)))
        numerator = u - pairs / 2
        numerator = numerator - .5 * np.sign(numerator)
        p = np.where(variance > 0, 2 * stats.norm.sf(np.abs(numerator) / np.sqrt(variance)), 1.)
    return np.clip(p, 0, 1)


def tail_indicator(Z, quantile):
    """Indicator of values above a quantile of each column's non-zero values (linear interpolation).

    Args:
        Z: Samples × columns nonnegative CSC matrix without explicit zeros.
        quantile: Quantile of the non-zero values used as the cutoff.

    Returns:
        Samples × columns sparse 0/1 matrix (int8).
    """
    support = np.diff(Z.indptr)
    column = np.repeat(np.arange(Z.shape[1]), support)
    sorted_values = Z.data[np.lexsort((Z.data, column))]
    position = (support - 1) * quantile
    low, fraction = np.floor(position).astype(int), position - np.floor(position)
    high = np.minimum(low + 1, support - 1)
    start = Z.indptr[:-1]
    nonempty = support > 0
    cutoff = np.full(Z.shape[1], np.inf)
    cutoff[nonempty] = (sorted_values[start[nonempty] + low[nonempty]] * (1 - fraction[nonempty])
                        + sorted_values[start[nonempty] + high[nonempty]] * fraction[nonempty])
    above = (Z.data > cutoff[column]).astype(np.int8)
    indicator = sparse.csc_matrix((above, Z.indices.copy(), Z.indptr.copy()), shape=Z.shape)
    indicator.eliminate_zeros()
    return indicator


def ks_distance(Z, groups, n1, n0, workers):
    """Kolmogorov-Smirnov distance max_t |F1(t) - F0(t)| of every column, for each label vector.

    Args:
        Z: Samples × columns CSC matrix.
        groups: Label vectors, batch × samples (0/1 floats).
        n1, n0: Numbers of cases and controls.
        workers: Threads over column chunks.

    Returns:
        Distances, batch × columns.
    """
    n, n_columns = Z.shape
    distance = np.empty((len(groups), n_columns))
    chunk = max(16, 4_000_000 // (len(groups) * n))  # keeps each batch × n × chunk block near 32 MB

    def chunk_distance(start, end):
        """Fill distance for columns start:end."""
        values = Z[:, start:end].toarray()
        order = np.argsort(values, axis=0, kind="stable")
        sorted_values = np.take_along_axis(values, order, axis=0)
        # Distribution functions are compared only at the last sample of each run of equal values
        run_end = np.ones_like(sorted_values, dtype=bool)
        run_end[:-1] = sorted_values[1:] != sorted_values[:-1]
        cases_below = np.cumsum(groups[:, order], axis=1)  # batch × n × columns
        controls_below = np.arange(1, n + 1)[None, :, None] - cases_below
        gap = np.abs(cases_below / n1 - controls_below / n0)
        distance[:, start:end] = np.where(run_end[None], gap, 0).max(axis=1)

    run_chunks(chunk_distance, n_columns, chunk, workers)
    return distance


def storey_pi0(p_values, lam=STOREY_LAMBDA):
    """Storey's estimate of the share of null columns: #{p > lam} / ((1 - lam) m), capped at 1.

    Args:
        p_values: P-values (NaN entries are left out).
        lam: Cutoff lambda.

    Returns:
        Estimated share of nulls.
    """
    p_values = p_values[~np.isnan(p_values)]
    return min(1., np.mean(p_values > lam) / (1 - lam)) if len(p_values) else np.nan


def top_sums(effects, qs):
    """Per row: number of defined columns, their total and the sum of the ceil(q m) largest, for each q.

    Args:
        effects: Rows × columns effects (NaN = undefined).
        qs: Top fractions.

    Returns:
        count (rows), total (rows), dict q -> top sum (rows).
    """
    defined = ~np.isnan(effects)
    count = defined.sum(axis=1)
    descending = -np.sort(-np.where(defined, effects, -np.inf), axis=1)
    cumulative = np.cumsum(np.where(np.isinf(descending), 0, descending), axis=1)
    rows = np.arange(len(effects))
    top = {q: np.where(count > 0, cumulative[rows, np.maximum(np.ceil(q * count).astype(int), 1) - 1], np.nan)
           for q in qs}
    return count, cumulative[:, -1], top


def set_summaries(observed, shuffled, p_values, qs=CONCENTRATION_Q):
    """Signal density, concentration and non-null share of one statistic on one feature set.

    Args:
        observed: Effects on the real labels, per column (NaN = undefined).
        shuffled: Effects on B label permutations, B × columns.
        p_values: P-values on the real labels, per column.
        qs: Top fractions of the concentration.

    Returns:
        Dict: n_defined, density, density_null_sd, concentration_<q> (NaN if the total excess is below 2 null SD),
        nonnull_share.
    """
    count, total, top = top_sums(np.vstack((observed, shuffled)), qs)
    mean = total / count
    excess = total[0] - total[1:].mean()
    has_signal = excess >= 2 * total[1:].std(ddof=1)
    return dict(n_defined=int(count[0]), density=mean[0] - mean[1:].mean(), density_null_sd=mean[1:].std(ddof=1),
                **{f"concentration_{q:g}": (top[q][0] - top[q][1:].mean()) / excess if has_signal else np.nan
                   for q in qs},
                nonnull_share=1 - storey_pi0(p_values))


def representation_gain(own, represented, column_of, members):
    """Excess effect, over label permutations, of a set of raw features and of the columns that represent them.

    Each raw feature counts once, so a column standing for many raw features counts that many times.

    Args:
        own: Effects of the raw features, rows × raw features; row 0 real labels, the others permutations.
        represented: Effects of the representing columns on the same label rows, rows × columns.
        column_of: Column of each raw feature (integer array).
        members: Boolean mask of the raw features to average over.

    Returns:
        Dict: n_raw, own (excess), represented (excess), own_null_sd, represented_null_sd, gain (represented - own).
    """
    weights = np.bincount(column_of[members], minlength=represented.shape[1]) / members.sum()
    own_means = own[:, members].mean(axis=1)
    represented_means = represented @ weights
    own_excess = own_means[0] - own_means[1:].mean()
    represented_excess = represented_means[0] - represented_means[1:].mean()
    return dict(n_raw=int(members.sum()), own=own_excess, represented=represented_excess,
                own_null_sd=own_means[1:].std(ddof=1), represented_null_sd=represented_means[1:].std(ddof=1),
                gain=represented_excess - own_excess)
