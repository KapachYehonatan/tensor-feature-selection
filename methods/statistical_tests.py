"""Stage 3: per-feature evidence of association with a binary target.

Each test takes the samples × features matrix once, does the label-independent
preparation, and returns a function test(Y) that maps a batch of label vectors
(batch × samples) to evidence (batch × features). The shuffle test reuses the
same preparation for every label permutation.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import numpy as np
from scipy import sparse, stats
from scipy.special import gammaln, logsumexp, xlogy

CHUNK = 2000
WORKERS = 24


# ---------------------------------------------------------------- Mann-Whitney

def mann_whitney(Z, workers=WORKERS):
    """Two-sided asymptotic Mann-Whitney U test with tie and continuity correction.

    Matches scipy.stats.mannwhitneyu(method="asymptotic") exactly.

    Args:
        Z: Samples × features nonnegative sparse matrix without constant columns.
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, batch × features.
    """
    ranks, zero_ranks, tie_terms = pooled_ranks(Z, workers)
    return partial(mann_whitney_p_values, ranks, zero_ranks, tie_terms, workers=workers)


def pooled_ranks(Z, workers):
    """Rank every column once; zeros share one rank, so ranks stay sparse.

    Args:
        Z: Samples × features nonnegative sparse matrix.
        workers: Threads over feature chunks.

    Returns:
        ranks: sparse matrix of nonzero entries' ranks minus their column's zero rank.
        zero_ranks: Rank shared by the zeros of each column.
        tie_terms: Sum of (t^3 - t) over tied groups of each column (variance correction).
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64, copy=True)
    Z.sum_duplicates()
    Z.eliminate_zeros()
    n, n_features = Z.shape
    zero_ranks = (n - np.diff(Z.indptr) + 1) / 2
    rank_values = np.empty(Z.nnz)
    tie_terms = np.empty(n_features)

    def rank_chunk(start, end):
        """Fill rank_values and tie_terms for columns start:end."""
        # Ranks of the nonzero entries, relative to the shared zero rank
        values = Z[:, start:end].toarray()
        ranks = stats.rankdata(values, axis=0) - zero_ranks[start:end]
        low, high = Z.indptr[start], Z.indptr[end]
        columns = np.repeat(np.arange(end - start), np.diff(Z.indptr[start:end + 1]))
        rank_values[low:high] = ranks[Z.indices[low:high], columns]
        # Tie lengths from runs of equal values in each sorted column
        ordered = np.sort(values, axis=0)
        boundaries = np.ones((n + 1, end - start), dtype=bool)
        boundaries[1:n] = ordered[1:] != ordered[:-1]
        feature, positions = np.nonzero(boundaries.T)
        same = feature[1:] == feature[:-1]
        lengths = np.diff(positions)[same].astype(np.float64)
        tie_terms[start:end] = np.bincount(feature[:-1][same], lengths**3 - lengths, minlength=end - start)

    run_chunks(rank_chunk, n_features, CHUNK, workers)
    ranks = sparse.csc_matrix((rank_values, Z.indices, Z.indptr), shape=Z.shape)
    return ranks, zero_ranks, tie_terms


def mann_whitney_p_values(ranks, zero_ranks, tie_terms, Y, workers=WORKERS):
    """P-values from pooled ranks for each label vector.

    Args:
        ranks, zero_ranks, tie_terms: Output of pooled_ranks.
        Y: Label vectors, batch × samples (or one vector).
        workers: Threads over feature chunks.

    Returns:
        P-values, batch × features.
    """
    groups = np.atleast_2d(Y).astype(np.float64)
    n, n_features = ranks.shape
    n1 = groups.sum(axis=1)[:, None]
    n0 = n - n1
    p_values = np.empty((len(groups), n_features))

    def p_value_chunk(start, end):
        """Fill p_values for columns start:end."""
        # Rank sum of group 1 -> U -> normal approximation with continuity correction
        rank_sum = groups @ ranks[:, start:end] + n1 * zero_ranks[start:end]
        u = rank_sum - n1 * (n1 + 1) / 2
        variance = n1 * n0 / 12 * ((n + 1) - tie_terms[start:end] / (n * (n - 1)))
        numerator = u - n1 * n0 / 2
        numerator -= .5 * np.sign(numerator)
        p_values[:, start:end] = np.clip(2 * stats.norm.sf(np.abs(numerator / np.sqrt(variance))), 0, 1)

    run_chunks(p_value_chunk, n_features, max(CHUNK, -(-n_features // workers)), workers)
    return p_values


def run_chunks(function, size, chunk, workers):
    """Call function(start, end) over consecutive column chunks, in threads if workers > 1.

    Args:
        function: Works on columns start:end and writes its own output.
        size: Number of columns.
        chunk: Columns per call.
        workers: Number of threads.
    """
    bounds = [(start, min(start + chunk, size)) for start in range(0, size, chunk)]
    if workers == 1:
        for start, end in bounds:
            function(start, end)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda bound: function(*bound), bounds))


# ---------------------------------------------------------------- Bins e-value

def bins_evalue(Z):
    """Exact conditional e-value from fixed zero/low/high bins (lambda = 1).

    Bins are label-blind: zero, nonzero at or below the feature's nonzero median,
    and above it. The e-value is the likelihood ratio of the 3 × 2 table, divided
    by its exact expectation under label permutation, so E[e] = 1 under the null.

    Args:
        Z: Samples × features nonnegative sparse matrix.

    Returns:
        test(Y) -> log e-values, batch × features. All label vectors of a batch
        must have the same number of positives (as label shuffles do).
    """
    presence, high, bin_sizes = value_bins(Z)
    normalizers = {}  # log normalizer per feature, for each number of positives

    def test(Y):
        """Log e-values (batch × features) for label vectors Y (batch × samples)."""
        Y = np.atleast_2d(Y).astype(np.int64)
        positives = int(Y[0].sum())
        if positives not in normalizers:
            normalizers[positives] = np.array([log_normalizer(*map(int, sizes), positives) for sizes in bin_sizes])
        # Positives in each bin: zero = all - present, low = present - high
        present = np.asarray(Y @ presence)
        high_count = np.asarray(Y @ high)
        cells = np.stack((positives - present, present - high_count, high_count), axis=-1)
        return log_likelihood_ratio(bin_sizes[None], cells, positives) - normalizers[positives]

    return test


def nonzero_median(Z):
    """Median of each column's nonzero values (0 for a column without any).

    Args:
        Z: Samples × features nonnegative sparse matrix.

    Returns:
        Medians, one per feature.
    """
    values = sparse.csc_matrix(Z, dtype=float, copy=True)
    values.sum_duplicates()
    values.eliminate_zeros()
    support = np.diff(values.indptr)
    # Middle of each column's sorted nonzero values
    column = np.repeat(np.arange(values.shape[1]), support)
    sorted_values = values.data[np.lexsort((values.data, column))]
    low_middle = values.indptr[:-1] + (support - 1) // 2
    high_middle = values.indptr[:-1] + support // 2
    median = np.zeros(values.shape[1])
    nonempty = support > 0
    median[nonempty] = (sorted_values[low_middle[nonempty]] + sorted_values[high_middle[nonempty]]) / 2
    return median


def value_bins(Z, thresholds=None):
    """Assign every sample to the zero, low or high bin of each feature.

    Args:
        Z: Samples × features nonnegative sparse matrix.
        thresholds: Cut between the low and high bins per feature (default: the median of the feature's nonzero
            values on these rows; E19 passes the training rows' medians to bin the test rows).

    Returns:
        presence: samples × features indicator of nonzero values.
        high: samples × features indicator of values above the threshold.
        bin_sizes: features × 3 counts of samples in the zero, low and high bins.
    """
    values = sparse.csc_matrix(Z, dtype=float, copy=True)
    values.sum_duplicates()
    values.eliminate_zeros()
    n, n_features = values.shape
    support = np.diff(values.indptr)
    if thresholds is None:
        thresholds = nonzero_median(values)

    # Indicator matrices on the same sparsity pattern as the values
    column = np.repeat(np.arange(n_features), support)
    is_high = (values.data > thresholds[column]).astype(np.int8)
    high = sparse.csc_matrix((is_high, values.indices.copy(), values.indptr.copy()), shape=values.shape)
    high.eliminate_zeros()
    presence = sparse.csc_matrix((np.ones(values.nnz, np.int8), values.indices, values.indptr), shape=values.shape)
    n_high = np.asarray(high.sum(axis=0)).ravel().astype(int)
    return presence, high, np.column_stack((n - support, support - n_high, n_high))


def log_choose(n, k):
    """Log binomial coefficient, elementwise.

    Args:
        n, k: Integer arrays (broadcastable).

    Returns:
        log(n choose k).
    """
    return gammaln(np.asarray(n) + 1) - gammaln(np.asarray(k) + 1) - gammaln(np.asarray(n) - k + 1)


def log_likelihood_ratio(bin_sizes, positives, total_positive):
    """Log LR of a bin-specific positive rate against one common rate.

    Args:
        bin_sizes: Samples per bin (last axis = bins).
        positives: Positive samples per bin (same shape, broadcastable).
        total_positive: Total number of positive samples.

    Returns:
        Log likelihood ratio (>= 0), one per table.
    """
    bin_sizes, positives = np.asarray(bin_sizes), np.asarray(positives)
    total = bin_sizes.sum(axis=-1)
    fitted = (xlogy(positives, positives) + xlogy(bin_sizes - positives, bin_sizes - positives)
              - xlogy(bin_sizes, bin_sizes)).sum(axis=-1)
    null = (xlogy(total_positive, total_positive) + xlogy(total - total_positive, total - total_positive)
            - xlogy(total, total))
    return np.maximum(fitted - null, 0.)


@lru_cache(None)
def log_normalizer(n_zero, n_low, n_high, positives):
    """Log of the exact null expectation of the LR, over all tables with these margins.

    Args:
        n_zero, n_low, n_high: Bin sizes of one feature.
        positives: Number of positive samples.

    Returns:
        log E[LR] under random assignment of the positives (hypergeometric).
    """
    sizes = np.array([n_zero, n_low, n_high])
    cells = np.array([(positives - low - high, low, high) for low in range(min(n_low, positives) + 1)
                      for high in range(min(n_high, positives) + 1) if 0 <= positives - low - high <= n_zero])
    log_mass = log_choose(sizes, cells).sum(axis=1) - log_choose(sizes.sum(), positives)
    return float(logsumexp(log_mass + log_likelihood_ratio(sizes, cells, positives)))


def larger_is_stronger(test):
    """Evidence direction of a test: small p-values (Mann-Whitney) or large e-values (Bins) are strong.

    Args:
        test: A stage 3 test function, possibly wrapped in functools.partial.

    Returns:
        True if larger evidence values are stronger.
    """
    return getattr(test, "func", test) is bins_evalue
