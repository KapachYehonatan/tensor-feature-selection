"""Stage 2 evaluation: how good is the ranking? Top-K CV prediction and redundancy; marginal effect statistics of
every column and their feature-set summaries (docs/stages/2_selection.md)."""
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.special import kolmogorov, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from methods.clustering.aggregation import standardized_ranks
from methods.selection import l1_entry_order, mrmr_order, pooled_t_order, scaled_ranks
from methods.statistical_tests import (WORKERS, log_likelihood_ratio, mann_whitney, mann_whitney_p_values,
                                      pooled_ranks, run_chunks, value_bins)

MODEL_SEED = 42
MAX_REDUNDANCY_FEATURES = 10_000
MARGINAL_STATISTICS = {"auroc": "AUROC effect", "presence": "Presence effect",
                       "abundance": "Abundance-when-present effect", "information": "Balanced information",
                       "ks": "KS distance", "tail": "Upper-tail effect"}
TAIL_QUANTILE = .9  # tail cutoff: this quantile of each column's non-zero values
CONCENTRATION_Q = (.001, .01, .1)
STOREY_LAMBDA = .5


def new_model(C=1.0):
    """Scaled, class-balanced L2 logistic regression (C = 1 unless tuned), fitted on training rows only."""
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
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


def list_correlations(values, y):
    """Redundancy of a feature list (E22): the mean |Spearman rho| over its pairs, and the mean over its features of the
    largest |rho| with another listed feature (nearest neighbour), both plain and given y. Given y, rho is the partial
    correlation: the correlation left after removing what both features share only through y.

    Args:
        values: Samples × K dense array of the listed features.
        y: Binary labels.

    Returns:
        Dict with mean_abs, nnr_abs, mean_abs_given_y, nnr_abs_given_y (NaN for fewer than 2 columns that vary).
    """
    ranks = standardized_ranks(values)
    ranks = ranks[:, ranks.any(axis=0)]  # constant columns have no correlation
    n, k = ranks.shape
    if k < 2:
        return dict.fromkeys(("mean_abs", "nnr_abs", "mean_abs_given_y", "nnr_abs_given_y"), np.nan)
    rho = ranks.T @ ranks / n
    rho_y = ranks.T @ standardized_ranks(np.asarray(y, dtype=float)[:, None])[:, 0] / n
    unexplained = np.sqrt(np.clip(1 - rho_y ** 2, 1e-12, None))
    partial = (rho - np.outer(rho_y, rho_y)) / np.outer(unexplained, unexplained)
    out = {}
    for suffix, correlation in (("", rho), ("_given_y", partial)):
        absolute = np.abs(correlation)
        np.fill_diagonal(absolute, 0)
        out["mean_abs" + suffix] = absolute.sum() / (k * (k - 1))
        out["nnr_abs" + suffix] = absolute.max(axis=1).mean()
    return out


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
        effects["auroc_signed"] = u / (n0 * n1) - .5  # above 0: higher in cases
        effects["auroc"] = effects["auroc_signed"] ** 2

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


def representation_gain(own, represented, column_of, members, per_cluster=False):
    """Excess effect, over label permutations, of a set of raw features and of the columns that represent them.

    Feature weighting (default): each raw feature counts once, so a column standing for m raw features counts m
    times (D). Cluster weighting: each cluster counts once, its column against the mean of its members (D'').

    Args:
        own: Effects of the raw features, rows × raw features; row 0 real labels, the others permutations.
        represented: Effects of the representing columns on the same label rows, rows × columns.
        column_of: Column of each raw feature (integer array).
        members: Boolean mask of the raw features to average over.
        per_cluster: True for cluster weighting.

    Returns:
        Dict: n_raw, n_clusters, own (excess), represented (excess), own_null_sd, represented_null_sd,
        gain (represented - own).
    """
    counts = np.bincount(column_of[members], minlength=represented.shape[1])
    n_clusters = int((counts > 0).sum())
    if per_cluster:
        feature_weights = 1 / (n_clusters * counts[column_of[members]])
        column_weights = (counts > 0) / n_clusters
    else:
        feature_weights = np.full(members.sum(), 1 / members.sum())
        column_weights = counts / members.sum()
    own_means = own[:, members] @ feature_weights
    represented_means = represented @ column_weights
    own_excess = own_means[0] - own_means[1:].mean()
    represented_excess = represented_means[0] - represented_means[1:].mean()
    return dict(n_raw=int(members.sum()), n_clusters=n_clusters, own=own_excess, represented=represented_excess,
                own_null_sd=own_means[1:].std(ddof=1), represented_null_sd=represented_means[1:].std(ddof=1),
                gain=represented_excess - own_excess)


def balanced_pair_information(a, b, y):
    """Mutual information of two binned columns, with cases and controls weighted 1/2 each: I(a; b) under the
    balanced mixture, and I(a; b | y) as the mean of the two class-conditional informations.

    Args:
        a, b: Integer bins (0, 1, 2) per sample.
        y: Binary labels.

    Returns:
        I(a; b), I(a; b | y) in nats.
    """
    def information(joint):
        """Mutual information of a 3 × 3 joint probability table."""
        product = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
        mask = joint > 0
        return np.sum(joint[mask] * np.log(joint[mask] / product[mask]))

    tables = [np.bincount(3 * a[y == c] + b[y == c], minlength=9).reshape(3, 3) / np.sum(y == c) for c in (0, 1)]
    return information((tables[0] + tables[1]) / 2), (information(tables[0]) + information(tables[1])) / 2


def interaction_information(bins, y):
    """Mean interaction information over all pairs of columns: I(z_k; z_l | y) - I(z_k; z_l), balanced classes.

    Below 0 the columns repeat each other's information about y; above 0 they complement each other.

    Args:
        bins: Samples × columns integer bins (0 zero, 1 low, 2 high).
        y: Binary labels.

    Returns:
        Mean over the column pairs (nats).
    """
    values = []
    for k in range(bins.shape[1]):
        for l in range(k + 1, bins.shape[1]):
            marginal, conditional = balanced_pair_information(bins[:, k], bins[:, l], y)
            values.append(conditional - marginal)
    return float(np.mean(values))


def value_bin_codes(Z):
    """Zero / low / high bin of every value (the Bins e-value bins), as a dense integer array.

    Args:
        Z: Samples × columns nonnegative sparse matrix.

    Returns:
        Samples × columns array of 0 (zero), 1 (at most the column's non-zero median), 2 (above it).
    """
    presence, high, _ = value_bins(Z)
    return presence.toarray().astype(int) + high.toarray().astype(int)


def rank_gram(Z, chunk=2000):
    """Gram matrix (samples × samples) of the columns' ranks scaled to [0, 1], accumulated over column chunks.

    Args:
        Z: Samples × columns matrix (sparse or dense).
        chunk: Columns ranked at once.

    Returns:
        n × n array.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    gram = np.zeros((Z.shape[0], Z.shape[0]))
    for start in range(0, Z.shape[1], chunk):
        ranks = scaled_ranks(Z[:, start:start + chunk].toarray())
        gram += ranks @ ranks.T
    return gram


def relieff_neighbours(gram, Y, k=10):
    """Nearest hits and misses of every sample for each label vector, by Euclidean distance on scaled ranks.

    Among equally distant samples the lower index wins (ranks tie, so distances tie).

    Args:
        gram: Output of rank_gram.
        Y: Label vectors, batch × samples (or one vector).
        k: Neighbours of each class (reduced if a class is smaller).

    Returns:
        One (samples, hits, misses, k used) tuple of index arrays per label vector.
    """
    n = len(gram)
    squared_norm = np.diag(gram)
    distance = np.round(squared_norm[:, None] + squared_norm[None, :] - 2 * gram, 9)  # rounding keeps ties exact
    np.fill_diagonal(distance, np.inf)
    neighbours = []
    for labels in np.atleast_2d(Y):
        same = labels[:, None] == labels[None, :]
        k_used = min(k, np.bincount(labels.astype(int)).min() - 1)
        hits = np.argsort(np.where(same, distance, np.inf), axis=1, kind="stable")[:, :k_used]
        misses = np.argsort(np.where(same, np.inf, distance), axis=1, kind="stable")[:, :k_used]
        neighbours.append((np.repeat(np.arange(n), k_used), hits.ravel(), misses.ravel(), k_used))
    return neighbours


def relieff_chunk(ranks, neighbours):
    """ReliefF weights of a chunk of columns (scaled ranks) for each label vector's neighbours.

    W_f = (1 / (n k)) sum_i ( sum over the k nearest misses of |r_if - r_jf| - the same over the k nearest hits ).

    Args:
        ranks: Samples × chunk scaled ranks.
        neighbours: Output of relieff_neighbours.

    Returns:
        Weights, batch × chunk.
    """
    n = ranks.shape[0]
    return np.array([(np.abs(ranks[samples] - ranks[misses]).sum(axis=0)
                      - np.abs(ranks[samples] - ranks[hits]).sum(axis=0)) / (n * k_used)
                     for samples, hits, misses, k_used in neighbours])


def relieff_weights(Z, Y, k=10, chunk=2000):
    """ReliefF weight of every column for each label vector, on per-column ranks scaled to [0, 1].

    The distances do not depend on the labels, so one distance matrix serves every label vector.

    Args:
        Z: Samples × columns matrix (sparse or dense).
        Y: Label vectors, batch × samples (or one vector).
        k: Neighbours of each class (reduced if a class is smaller).
        chunk: Columns ranked at once.

    Returns:
        Weights, batch × columns.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    neighbours = relieff_neighbours(rank_gram(Z, chunk), Y, k)
    return np.hstack([relieff_chunk(scaled_ranks(Z[:, start:start + chunk].toarray()), neighbours)
                      for start in range(0, Z.shape[1], chunk)])


def chatterjee_xi_chunk(ranks, Y, rng):
    """Chatterjee's xi(z -> y) of a chunk of columns for binary label vectors (Chatterjee 2021).

    Samples are sorted by each column with ties broken at random; with binary y,
    xi = 1 - n S / (2 n1 n0), S the number of label changes between neighbours in that order.

    Args:
        ranks: Samples × chunk values (ranks; only their order is used).
        Y: Binary label vectors, batch × samples, all with the same number of cases.
        rng: Generator for the tie-breaking.

    Returns:
        xi, batch × chunk.
    """
    Y = np.atleast_2d(Y).astype(np.float64)
    n = Y.shape[1]
    n1 = Y[0].sum()
    order = np.argsort(ranks + rng.uniform(0, 1e-9, ranks.shape), axis=0)
    changes = np.abs(np.diff(Y[:, order], axis=1)).sum(axis=1)
    return 1 - n * changes / (2 * n1 * (n - n1))


def fligner_chunk(ranks, Y):
    """Fligner-Killeen statistic (centre: group medians) of a chunk of columns for each label vector.

    Equals scipy.stats.fligner(column[y == 0], column[y == 1]) for each column and label vector.

    Args:
        ranks: Samples × chunk values.
        Y: Binary label vectors, batch × samples.

    Returns:
        Statistic, batch × chunk.
    """
    Y = np.atleast_2d(Y).astype(bool)
    n = ranks.shape[0]
    out = np.empty((len(Y), ranks.shape[1]))
    for row, cases in enumerate(Y):
        medians = np.where(cases[:, None], np.median(ranks[cases], axis=0), np.median(ranks[~cases], axis=0))
        scores = stats.norm.ppf((1 + stats.rankdata(np.abs(ranks - medians), axis=0) / (n + 1)) / 2)
        mean = scores.mean(axis=0)
        between = (cases.sum() * (scores[cases].mean(axis=0) - mean) ** 2
                   + (~cases).sum() * (scores[~cases].mean(axis=0) - mean) ** 2)
        variance = scores.var(axis=0, ddof=1)
        out[row] = np.where(variance > 0, between / np.where(variance > 0, variance, 1), 0.)
    return out


def top_factors(gram, n_factors=5):
    """Leading principal components (samples × n_factors, orthonormal) of the centred scaled-rank columns.

    Args:
        gram: Output of rank_gram.
        n_factors: Number of components.

    Returns:
        n × n_factors array.
    """
    n = len(gram)
    centring = np.eye(n) - 1 / n
    values, vectors = np.linalg.eigh(centring @ gram @ centring)
    return vectors[:, np.argsort(values)[::-1][:n_factors]]


def factor_adjusted_chunk(ranks, factors, Y):
    """Squared partial correlation of each column's ranks with y given the principal components (FarmTest idea).

    Args:
        ranks: Samples × chunk scaled ranks.
        factors: Output of top_factors.
        Y: Label vectors, batch × samples.

    Returns:
        Squared partial correlations, batch × chunk (0 for columns explained by the factors).
    """
    labels = np.atleast_2d(Y).astype(np.float64)
    labels = labels - labels.mean(axis=1, keepdims=True)
    labels = labels - (labels @ factors) @ factors.T
    centred = ranks - ranks.mean(axis=0)
    column_norm = (centred ** 2).sum(axis=0) - ((factors.T @ centred) ** 2).sum(axis=0)
    label_norm = (labels ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        partial = (labels @ centred) ** 2 / (label_norm[:, None] * column_norm[None, :])
    return np.where(column_norm[None, :] > 1e-12, partial, 0.)


def pid_synergy(bins, y):
    """Mean synergistic information about y over all column pairs (Williams-Beer decomposition, I_min redundancy),
    with cases and controls weighted 1/2 each.

    Synergy = I(y; a, b) - I(y; a) - I(y; b) + I_min(y; a, b).

    Args:
        bins: Samples × columns integer bins (0, 1, 2).
        y: Binary labels.

    Returns:
        Mean synergy over pairs (nats).
    """
    def class_tables(a):
        """p(value | y = c) for c = 0, 1, values 0..8."""
        return np.array([np.bincount(a[y == c], minlength=9) / np.sum(y == c) for c in (0, 1)])

    def information(tables):
        """I(y; value) with p(y) = 1/2: Jensen-Shannon divergence of the two class tables."""
        mixture = tables.mean(axis=0)
        return 0.5 * sum(np.sum(xlogy(row, row) - xlogy(row, mixture)) for row in tables)

    def specific(tables):
        """Specific information I(y = c; value) for c = 0, 1."""
        mixture = tables.mean(axis=0)
        return np.array([np.sum(xlogy(row, row) - xlogy(row, mixture)) for row in tables])

    values = []
    for k in range(bins.shape[1]):
        for l in range(k + 1, bins.shape[1]):
            a, b = class_tables(bins[:, k]), class_tables(bins[:, l])
            joint = class_tables(3 * bins[:, k] + bins[:, l])
            redundancy = 0.5 * np.minimum(specific(a), specific(b)).sum()
            values.append(information(joint) - information(a) - information(b) + redundancy)
    return float(np.mean(values))


def unique_signal(ranks, y):
    """Mean over columns of the squared partial correlation with y given the column's most correlated other column.

    Args:
        ranks: Samples × columns ranks (Pearson on ranks = Spearman).
        y: Binary labels.

    Returns:
        Mean squared partial correlation (0 for a column with an exact duplicate).
    """
    if ranks.shape[1] < 2:
        return np.nan
    correlation = np.corrcoef(np.column_stack((ranks, y)).T)
    with_y, among = correlation[:-1, -1], correlation[:-1, :-1].copy()
    np.fill_diagonal(among, 0)
    nearest = np.abs(among).argmax(axis=1)
    r_kj = among[np.arange(len(among)), nearest]
    r_jy = with_y[nearest]
    denominator = (1 - r_kj ** 2) * (1 - r_jy ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        partial = np.where(denominator > 1e-12, (with_y - r_kj * r_jy) ** 2 / denominator, 0.)
    return float(np.mean(partial))


def nonlinear_gcm(ranks, y, seed=42, n_jobs=1):
    """Mean squared generalised covariance statistic of each column with y given the other columns (Shah & Peters
    2020), with random-forest regressions (out-of-bag predictions) for both the column and y.

    Args:
        ranks: Samples × columns (e.g. the Top-10 scaled ranks).
        y: Binary labels.
        seed: Forest seed.
        n_jobs: Forest threads.

    Returns:
        Mean of T_k^2, T_k = sqrt(n) mean(R) / sd(R), R = product of the two residuals.
    """
    from sklearn.ensemble import RandomForestRegressor
    n, p = ranks.shape
    statistics = []
    for k in range(p):
        others = np.delete(ranks, k, axis=1)
        residuals = []
        for target in (ranks[:, k], y.astype(float)):
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                                           random_state=seed, n_jobs=n_jobs).fit(others, target)
            residuals.append(target - forest.oob_prediction_)
        product = residuals[0] * residuals[1]
        statistics.append(n * product.mean() ** 2 / product.var(ddof=1) if product.var() > 0 else 0.)
    return float(np.mean(statistics))


def calibration_slope(y, probability):
    """Slope of the logistic regression of y on the logit of predicted probabilities (1 = calibrated spread).

    Args:
        y: Binary labels.
        probability: Predicted probabilities of label 1.

    Returns:
        The slope.
    """
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))[:, None]
    model = LogisticRegression(C=1e6, class_weight="balanced", max_iter=1000).fit(logit, y)
    return float(model.coef_[0, 0])



C_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)  # L2 penalty values tuned in E17, strongest penalty first
K_GRID = (2, 5, 10, 20, 50, 100)
PIPELINE_K_GRID = K_GRID + (200, 500, 1000)  # E18
ORDERINGS = ("Top-K Mann-Whitney", "Top-K pooled t", "mRMR, max redundancy", "mRMR, mean redundancy", "L1 ordering")


def column_scale(Z_train):
    """Training SD of each column, as StandardScaler(with_mean=False); a constant column keeps scale 1.

    Args:
        Z_train: Training rows × columns matrix.

    Returns:
        Scale per column.
    """
    Z_train = sparse.csr_matrix(Z_train, dtype=np.float64)
    mean = np.asarray(Z_train.mean(axis=0)).ravel()
    mean_square = np.asarray(Z_train.multiply(Z_train).mean(axis=0)).ravel()
    scale = np.sqrt(np.maximum(mean_square - mean ** 2, 0))
    scale[scale == 0] = 1
    return scale


def scaled_gram(Z, train, block=5000):
    """Kernel of new_model on all rows: Z D^2 Z' + 1 1', D = 1 / training SD per column (column_scale). The 1 1' is
    liblinear's penalized intercept (a constant feature). Built from dense column blocks with BLAS, which is about 8×
    faster than the sparse product.

    Args:
        Z: Samples × columns matrix (all rows).
        train: Training rows (the scaling is fitted on them only).
        block: Columns per dense block.

    Returns:
        n × n array.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    scale = column_scale(Z[train])
    gram = np.ones((Z.shape[0], Z.shape[0]))
    for start in range(0, Z.shape[1], block):
        part = Z[:, start:start + block].toarray() / scale[start:start + block]
        gram += part @ part.T
    return gram


def kernel_basis(gram_train):
    """Eigendecomposition of a training kernel, computed once and reused for every C.

    Args:
        gram_train: Training × training kernel.

    Returns:
        features U sqrt(lambda) and projection U / sqrt(lambda) (training rows × kept eigenvectors).
    """
    values, vectors = np.linalg.eigh(gram_train)
    keep = values > values.max() * 1e-10
    root = np.sqrt(values[keep])
    return vectors[:, keep] * root, vectors[:, keep] / root


def basis_logistic(basis, y, C):
    """The L2 logistic of new_model solved through its kernel: by the representer theorem the solution lies in the span
    of the training rows, so a fit on the features U sqrt(lambda) of the kernel's eigendecomposition (no intercept: the
    constant is in the kernel) has the same predictions as the fit on all columns.

    Args:
        basis: Output of kernel_basis.
        y: Training labels.
        C: Inverse penalty (as in LogisticRegression).

    Returns:
        Dict with the projection (training rows × kept eigenvectors) and the coefficients.
    """
    features, projection = basis
    model = LogisticRegression(C=C, fit_intercept=False, class_weight="balanced", tol=1e-10,
                               max_iter=10000).fit(features, y)
    return dict(projection=projection, coef=model.coef_[0])


def dual_logistic(gram_train, y, C):
    """basis_logistic on a new eigendecomposition of gram_train (the E17 form).

    Args:
        gram_train: Training × training block of scaled_gram.
        y: Training labels.
        C: Inverse penalty.

    Returns:
        Dict with the projection and the coefficients.
    """
    return basis_logistic(kernel_basis(gram_train), y, C)


def dual_predict(fitted, gram_rows_train):
    """Probabilities of label 1 for rows given their kernel block against the training rows.

    Args:
        fitted: Output of dual_logistic.
        gram_rows_train: Rows × training block of scaled_gram.

    Returns:
        Probabilities.
    """
    return 1 / (1 + np.exp(-(gram_rows_train @ fitted["projection"] @ fitted["coef"])))


def balanced_log_loss(y, probability):
    """Log-loss with cases and controls weighted equally (nats).

    Args:
        y: Binary labels.
        probability: Predicted probabilities of label 1.

    Returns:
        The loss.
    """
    weights = np.where(y == 1, .5 / np.mean(y == 1), .5 / np.mean(y == 0))
    return log_loss(y, np.clip(probability, 1e-12, 1 - 1e-12), sample_weight=weights, labels=[0, 1])


def best_setting(losses):
    """The setting with the smallest pooled inner loss; ties go to the earliest (strongest penalty, smallest K).

    Args:
        losses: Dict setting -> loss, in preference order.

    Returns:
        The chosen setting.
    """
    settings = list(losses)
    values = np.array([losses[setting] for setting in settings])
    return settings[int(np.flatnonzero(values <= values.min() + 1e-12)[0])]


def mann_whitney_order(Z, y, workers, limit):
    """Columns by increasing Mann-Whitney p on the given rows (ties by column index), the first limit of them.

    Args:
        Z: Rows × columns sparse matrix.
        y: Labels of the rows.
        workers: Threads.
        limit: Number of columns returned.

    Returns:
        Column positions.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        p = mann_whitney(Z, workers=workers)(y)[0]
    return np.lexsort((np.arange(len(p)), np.where(np.isnan(p), 2., p)))[:limit]


def nested_fold(Z, y, train, test, inner_splits, workers, c_grid=C_GRID, k_grid=K_GRID):
    """Nested tuning on one outer fold for both pipelines, and the outer test predictions.

    Whole set: C chosen by the pooled inner out-of-fold balanced log-loss of the kernel model (the outer scaling and
    the label-free feature set are reused in the inner folds). Top-K: K and C chosen the same way, with the
    Mann-Whitney ranking recomputed on each inner training set. The chosen setting is refit on the outer training rows.

    Args:
        Z: All rows × columns of one feature set (label-free, fitted on the outer training rows).
        y: All labels.
        train, test: Outer training and test rows.
        inner_splits: (inner training, inner validation) positions within train.
        workers: Threads for the rankings.
        c_grid, k_grid: Candidate settings.

    Returns:
        Dict pipeline -> dict(setting, inner_loss, probability on the outer test rows); plus the fixed C = 1 whole-set
        model under "whole set, C = 1".
    """
    Z = sparse.csr_matrix(Z, dtype=np.float64)
    gram = scaled_gram(Z, train)
    whole = {C: np.empty(len(train)) for C in c_grid}
    top = {(C, k): np.empty(len(train)) for C in c_grid for k in k_grid}
    for inner_train, inner_valid in inner_splits:
        rows, valid = train[inner_train], train[inner_valid]
        for C in c_grid:
            fitted = dual_logistic(gram[np.ix_(rows, rows)], y[rows], C)
            whole[C][inner_valid] = dual_predict(fitted, gram[np.ix_(valid, rows)])
        order = mann_whitney_order(Z[rows], y[rows], workers, max(k_grid))
        for k in k_grid:
            columns = order[:k]
            for C in c_grid:
                model = new_model(C).fit(Z[rows][:, columns], y[rows])
                top[C, k][inner_valid] = model.predict_proba(Z[valid][:, columns])[:, 1]
    whole_losses = {C: balanced_log_loss(y[train], probability) for C, probability in whole.items()}
    top_losses = {setting: balanced_log_loss(y[train], probability) for setting, probability in top.items()}
    chosen_c = best_setting(whole_losses)
    chosen_top = best_setting(top_losses)

    # Refit the chosen settings on the outer training rows
    result = {}
    fitted = dual_logistic(gram[np.ix_(train, train)], y[train], chosen_c)
    result["whole set"] = dict(C=chosen_c, K=np.nan, inner_loss=whole_losses[chosen_c],
                               probability=dual_predict(fitted, gram[np.ix_(test, train)]))
    fixed = dual_logistic(gram[np.ix_(train, train)], y[train], 1.)
    result["whole set, C = 1"] = dict(C=1., K=np.nan, inner_loss=np.nan,
                                      probability=dual_predict(fixed, gram[np.ix_(test, train)]))
    columns = mann_whitney_order(Z[train], y[train], workers, chosen_top[1])
    model = new_model(chosen_top[0]).fit(Z[train][:, columns], y[train])
    result["Top-K"] = dict(C=chosen_top[0], K=chosen_top[1], inner_loss=top_losses[chosen_top],
                           probability=model.predict_proba(Z[test][:, columns])[:, 1])
    return result


def column_orderings(Z_rows, y, scale, limit, workers):
    """The five label-based orderings of ORDERINGS on the given training rows, each cut at limit.

    Args:
        Z_rows: Training rows × columns sparse matrix.
        y: Their labels.
        scale: Column scale of the outer training rows (the L1 path runs on scaled columns).
        limit: Longest prefix kept.
        workers: Threads for the ranks.

    Returns:
        Dict ordering -> column positions; the L1 path length.
    """
    Z_rows = sparse.csc_matrix(Z_rows, dtype=np.float64)
    ranked = pooled_ranks(Z_rows, workers)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = mann_whitney_p_values(*ranked, y, workers=workers)[0]
    l1_order, path_length = l1_entry_order(Z_rows @ sparse.diags(1 / scale), y)
    orders = {"Top-K Mann-Whitney": np.lexsort((np.arange(len(p)), np.where(np.isnan(p), 2., p)))[:limit],
              "Top-K pooled t": pooled_t_order(Z_rows, y, limit),
              "mRMR, max redundancy": mrmr_order(ranked, y, limit, "max"),
              "mRMR, mean redundancy": mrmr_order(ranked, y, limit, "mean"),
              "L1 ordering": l1_order[:limit]}
    return orders, path_length


def top_k_kernels(Z, columns, scale, ks):
    """Kernels Z_K D_K^2 Z_K' + 1 1' of the first K columns of an ordering, built incrementally along it.

    Args:
        Z: Rows × columns sparse matrix (CSC is fastest).
        columns: Column ordering.
        scale: Scale per column (column_scale of the outer training rows).
        ks: K values; K beyond the ordering's length uses the whole ordering.

    Returns:
        Dict capped K -> rows × rows kernel.
    """
    sizes = sorted({min(k, len(columns)) for k in ks})
    block = Z[:, columns[:sizes[-1]]].toarray() / scale[columns[:sizes[-1]]]
    kernels, gram, done = {}, np.ones((Z.shape[0], Z.shape[0])), 0
    for size in sizes:
        part = block[:, done:size]
        gram = gram + part @ part.T
        kernels[size], done = gram, size
    return kernels


def kernel_probabilities(gram, y, fit_rows, predict_rows, c_grid):
    """Kernel L2 logistic fitted on fit_rows for every C (one eigendecomposition), probabilities on predict_rows.

    Args:
        gram: Kernel over a set of rows.
        y: Labels of those rows.
        fit_rows, predict_rows: Positions within those rows.
        c_grid: C values.

    Returns:
        Dict C -> probabilities.
    """
    basis = kernel_basis(gram[np.ix_(fit_rows, fit_rows)])
    cross = gram[np.ix_(predict_rows, fit_rows)]
    return {C: dual_predict(basis_logistic(basis, y[fit_rows], C), cross) for C in c_grid}


def nested_pipelines_fold(Z, y, train, test, inner_splits, workers, c_grid=C_GRID, k_grid=PIPELINE_K_GRID):
    """Nested tuning on one outer fold for the six E18 pipelines, and their outer test predictions.

    Every pipeline uses the kernel L2 logistic. The whole set tunes C. Each ordering (ORDERINGS) is recomputed on
    every inner and outer training set, cut at K (capped at its length), and tunes K and C together. Settings are
    chosen by the pooled inner balanced log-loss (ties: stronger penalty, then smaller K) and refit on the outer
    training rows. The label-free column scale is fitted on the outer training rows and reused in the inner folds.

    Args:
        Z: All rows × columns of one feature set (label-free, fitted on the outer training rows).
        y: All labels.
        train, test: Outer training and test rows.
        inner_splits: (inner training, inner validation) positions within train.
        workers: Threads for the rankings.
        c_grid, k_grid: Candidate settings.

    Returns:
        results: dict pipeline -> dict(C, K, inner_loss, probability on the outer test rows);
        curve: rows (pipeline, K, C, inner_loss, probability) for every ordering and K, with C tuned per K;
        path_length: number of columns that ever entered the outer L1 path.
    """
    # Rows sliced once, outer training rows first; every ordering and kernel cuts its columns from these
    Z = sparse.csc_matrix(Z, dtype=np.float64)[np.r_[train, test]]
    y_rows = y[np.r_[train, test]]
    fit, outer_test = np.arange(len(train)), np.arange(len(train), len(train) + len(test))
    Z_train, y_train = Z[:len(train)], y_rows[fit]
    scale = column_scale(Z_train)
    gram = scaled_gram(Z, fit)
    whole = {C: np.empty(len(train)) for C in c_grid}
    top = {(name, C, k): np.empty(len(train)) for name in ORDERINGS for C in c_grid for k in k_grid}

    # Inner folds: out-of-fold probabilities of every setting
    for inner_train, inner_valid in inner_splits:
        for C, probability in kernel_probabilities(gram, y_train, inner_train, inner_valid, c_grid).items():
            whole[C][inner_valid] = probability
        orders, _ = column_orderings(Z_train[inner_train], y_train[inner_train], scale, max(k_grid), workers)
        for name, order in orders.items():
            for size, kernel in top_k_kernels(Z_train, order, scale, k_grid).items():
                probabilities = kernel_probabilities(kernel, y_train, inner_train, inner_valid, c_grid)
                for C in c_grid:
                    for k in k_grid:
                        if min(k, len(order)) == size:
                            top[name, C, k][inner_valid] = probabilities[C]

    # Choose and refit on the outer training rows
    whole_losses = {C: balanced_log_loss(y_train, probability) for C, probability in whole.items()}
    chosen_c = best_setting(whole_losses)
    outer = kernel_probabilities(gram, y_rows, fit, outer_test, (chosen_c,))
    results = {"Whole set": dict(C=chosen_c, K=np.nan, inner_loss=whole_losses[chosen_c], probability=outer[chosen_c])}
    orders, path_length = column_orderings(Z_train, y_train, scale, max(k_grid), workers)
    curve = []
    for name, order in orders.items():
        losses = {(C, k): balanced_log_loss(y_train, top[name, C, k]) for C in c_grid for k in k_grid}
        per_k = {k: best_setting({C: losses[C, k] for C in c_grid}) for k in k_grid}
        chosen = best_setting(losses)
        # Refit only the settings needed: the best C at each K and the overall choice
        needed = {}
        for C, k in [(C, k) for k, C in per_k.items()] + [chosen]:
            needed.setdefault(min(k, len(order)), set()).add(C)
        kernels = top_k_kernels(Z, order, scale, k_grid)
        outer = {size: kernel_probabilities(kernels[size], y_rows, fit, outer_test, sorted(cs))
                 for size, cs in needed.items()}
        for k, C in per_k.items():
            curve.append(dict(pipeline=name, K=k, C=C, inner_loss=losses[C, k],
                              probability=outer[min(k, len(order))][C]))
        C, k = chosen
        results[name] = dict(C=C, K=k, inner_loss=losses[C, k], probability=outer[min(k, len(order))][C])
    return results, curve, path_length


def westfall_young(differences):
    """Two-sided sign-flip tests of the mean paired difference (Fisher 1935; Pitman 1937) that share their units, with
    Westfall-Young step-down max-T adjusted p-values (FWER; Westfall & Young 1993). The null flips the sign of each
    unit's whole row (all 2^units patterns, enumerated), which keeps the dependence between the tests.

    The statistic |sum d| / sqrt(sum d^2) is a monotone function of the paired |t| under every sign pattern (sum d^2
    does not change), so a single test gives the exact permutation p-value of the paired t-test, and tests on
    different scales share one max.

    Args:
        differences: Units (cohorts) × tests array of paired differences.

    Returns:
        raw (exact two-sided p per test), adjusted p-values.
    """
    differences = np.asarray(differences, dtype=np.float64)
    n_units = differences.shape[0]
    # Scale each test by its root sum of squares, which every sign pattern keeps (all differences zero: p = 1)
    scale = np.sqrt((differences ** 2).sum(axis=0))
    scaled = differences / np.where(scale > 0, scale, 1)
    patterns = 1 - 2 * ((np.arange(2 ** n_units)[:, None] >> np.arange(n_units)) & 1)
    null = np.abs(patterns @ scaled)
    observed = np.abs(scaled.sum(axis=0))
    raw = np.mean(null >= observed - 1e-9, axis=0)
    # Step-down: compare each statistic with the null maximum over itself and the less significant tests
    order = np.argsort(-observed, kind="stable")
    successive = np.maximum.accumulate(null[:, order[::-1]], axis=1)[:, ::-1]
    adjusted = np.maximum.accumulate(np.mean(successive >= observed[order] - 1e-9, axis=0))
    result = np.empty(len(order))
    result[order] = adjusted
    return raw, result


# ---------------------------------------------------------------- Held-out Top-K metrics (E19)

HELD_OUT_METRICS = {"auroc": "AUROC deviation", "correlation": "Pearson correlation",
                    "information": "Balanced information (centred)"}
SIGNED_METRICS = ("auroc", "correlation")  # scored on the test rows in the training direction


def expected_bin_information(n, n1):
    """Expected balanced-information term of one zero / low / high bin under label permutations, per bin size.

    The balanced information is a sum of one term per bin, and each term depends only on the bin's number of cases x
    given its size c: g(x, c) = p log p / 2 + q log q / 2 - m log m, with p = x / n1, q = (c - x) / n0, m = (p + q) / 2.
    Under label permutations x is hypergeometric, so the expectation is exact (docs/stages/2_selection.md, E19).

    Args:
        n: Number of rows.
        n1: Number of cases.

    Returns:
        h: Array of length n + 1; h[c] is the expected term of a bin with c rows.
    """
    n0 = n - n1
    size, cases = np.meshgrid(np.arange(n + 1), np.arange(n1 + 1), indexing="ij")
    probability = stats.hypergeom.pmf(cases, n, n1, size)
    with np.errstate(invalid="ignore"):
        p, q = cases / n1, (size - cases) / n0
        m = (p + q) / 2
        term = .5 * xlogy(p, p) + .5 * xlogy(q, q) - xlogy(m, m)
    # Impossible cells (more cases than rows, or than cases in total) have probability 0
    return np.where(probability > 0, probability * term, 0.).sum(axis=1)


def column_metrics(Z, Y, thresholds, workers=WORKERS):
    """Signed AUROC deviation, Pearson correlation and balanced information of every column against each label row
    (E19). The information is returned as plug-in and centred on its exact expectation over label permutations.

    Args:
        Z: Rows × columns nonnegative sparse matrix.
        Y: Label rows, batch × rows (0/1), all with the same number of cases.
        thresholds: Cut between the low and high bins per column (the training rows' nonzero medians).
        workers: Threads over column chunks.

    Returns:
        Dict auroc, correlation, information, information_plugin -> batch × columns arrays. A column constant on
        these rows scores 0 on all four.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    Y = np.atleast_2d(Y).astype(np.float64)
    n = Z.shape[0]
    n1 = Y[0].sum()
    n0 = n - n1

    # AUROC deviation from pooled ranks (zeros share one rank, ties count 1/2)
    ranks, zero_ranks, _ = pooled_ranks(Z, workers)
    u = np.asarray(Y @ ranks) + n1 * zero_ranks - n1 * (n1 + 1) / 2
    auroc = u / (n1 * n0) - .5

    # Pearson correlation from column sums; the label sum of squares n1 n0 / n is the same for every label row
    column_sum = np.asarray(Z.sum(axis=0)).ravel()
    sum_squares = np.asarray(Z.multiply(Z).sum(axis=0)).ravel()
    spread = sum_squares - column_sum ** 2 / n
    cross = np.asarray(Y @ Z) - n1 / n * column_sum
    varies = spread > 1e-12 * sum_squares
    correlation = np.where(varies, cross / np.sqrt(np.where(varies, spread, 1.) * n1 * n0 / n), 0.)

    # Balanced information of the zero / low / high bins, minus its permutation expectation
    presence, high, bin_sizes = value_bins(Z, thresholds)
    cases_detected = np.asarray(Y @ presence, dtype=np.float64)
    cases_high = np.asarray(Y @ high, dtype=np.float64)
    cases_bins = np.stack((n1 - cases_detected, cases_detected - cases_high, cases_high), axis=-1)
    case_freq, control_freq = cases_bins / n1, (bin_sizes[None] - cases_bins) / n0
    mixture = (case_freq + control_freq) / 2
    plugin = (.5 * xlogy(case_freq, case_freq) + .5 * xlogy(control_freq, control_freq)
              - xlogy(mixture, mixture)).sum(axis=-1)
    expected = expected_bin_information(n, int(n1))[bin_sizes].sum(axis=1)
    return dict(auroc=auroc, correlation=correlation, information=plugin - expected, information_plugin=plugin)


def top_k_order(values, limit, signed):
    """Columns ranked by a metric's training value, strongest first (absolute value for a signed metric; ties by
    column index).

    Args:
        values: Metric per column.
        limit: Number of columns returned (at most all).
        signed: Whether the metric has a direction.

    Returns:
        Column positions.
    """
    strength = np.abs(values) if signed else values
    return np.lexsort((np.arange(len(values)), -strength))[:limit]


def top_k_means(train_values, test_values, ks, signed):
    """Training and held-out means of the first K ranked columns, for each K (capped at the number of ranked columns).

    A signed metric enters in the training direction: sign(training value) × value, on both row sets.

    Args:
        train_values, test_values: Metric of the ranked columns (strongest first) on the training and test rows.
        ks: Requested Top-K sizes.
        signed: Whether the metric has a direction.

    Returns:
        k_used, train_mean, test_mean (arrays over ks).
    """
    direction = np.sign(train_values) if signed else np.ones(len(train_values))
    k_used = np.minimum(np.asarray(ks), len(train_values))
    train_mean = np.cumsum(direction * train_values)[k_used - 1] / k_used
    test_mean = np.cumsum(direction * test_values)[k_used - 1] / k_used
    return k_used, train_mean, test_mean
