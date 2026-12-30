"""Stage 3: per-feature evidence of association with a binary target.

Each test takes the samples × features matrix once, does the label-independent
preparation, and returns a function test(Y) that maps a batch of label vectors
(batch × samples) to evidence (batch × features). The shuffle test reuses the
same preparation for every label permutation.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

from numba import njit
import numpy as np
from scipy import linalg, sparse, stats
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


def mann_whitney_p_values(ranks, zero_ranks, tie_terms, Y, workers=WORKERS, one_sided=False):
    """P-values from pooled ranks for each label vector.

    Args:
        ranks, zero_ranks, tie_terms: Output of pooled_ranks.
        Y: Label vectors, batch × samples (or one vector).
        workers: Threads over feature chunks.
        one_sided: P-values of P(W >= observed) instead of the two-sided ones.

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
        if one_sided:
            p_values[:, start:end] = stats.norm.sf((numerator - .5) / np.sqrt(variance))
            return
        numerator -= .5 * np.sign(numerator)
        p_values[:, start:end] = np.clip(2 * stats.norm.sf(np.abs(numerator / np.sqrt(variance))), 0, 1)

    run_chunks(p_value_chunk, n_features, max(CHUNK, -(-n_features // workers)), workers)
    return p_values


# ---------------------------------------------------------------- Pooled t

def pooled_t_test(Z, workers=WORKERS):
    """Two-sided Student two-sample t-test with pooled variance (as scipy.stats.ttest_ind, equal_var=True).

    A column with zero pooled variance gets t = 0, so p = 1.

    Args:
        Z: Samples × features matrix (dense or sparse).
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, batch × features.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    return partial(pooled_t_p_values, Z, Z.multiply(Z).tocsc(), workers=workers)


def pooled_t_p_values(Z, squares, Y, workers=WORKERS):
    """Two-sided p-values of the pooled t statistic (t distribution with n - 2 df) for each label vector.

    Args:
        Z: Samples × features CSC matrix.
        squares: Z squared element-wise (CSC).
        Y: Label vectors, batch × samples (or one vector).
        workers: Threads over feature chunks.

    Returns:
        P-values, batch × features.
    """
    groups = np.atleast_2d(Y).astype(np.float64)
    n_features = Z.shape[1]
    p_values = np.empty((len(groups), n_features))

    def p_value_chunk(start, end):
        """Fill p_values for columns start:end."""
        t = pooled_t_statistics(Z[:, start:end], squares[:, start:end], groups)
        p_values[:, start:end] = 2 * stats.t.sf(np.abs(t), Z.shape[0] - 2)

    run_chunks(p_value_chunk, n_features, max(CHUNK, -(-n_features // workers)), workers)
    return p_values


def pooled_t_statistics(Z, squares, groups):
    """Student t of each column (cases minus controls, pooled variance) for each label vector; 0 where the pooled
    variance is 0.

    Args:
        Z: Samples × features sparse matrix.
        squares: Z squared element-wise.
        groups: Label vectors as floats (1 = case), batch × samples.

    Returns:
        t, batch × features.
    """
    n = Z.shape[0]
    n1 = groups.sum(axis=1)[:, None]
    n0 = n - n1
    # Class sums and sums of squares from sparse products; controls are the total minus the cases
    total, total_squares = np.asarray(Z.sum(axis=0)), np.asarray(squares.sum(axis=0))
    sum1, squares1 = np.asarray(groups @ Z), np.asarray(groups @ squares)
    mean1, mean0 = sum1 / n1, (total - sum1) / n0
    deviations = (np.maximum(squares1 - n1 * mean1 ** 2, 0)
                  + np.maximum(total_squares - squares1 - n0 * mean0 ** 2, 0))
    standard_error = np.sqrt(deviations / (n - 2) * (1 / n1 + 1 / n0))
    return np.divide(mean1 - mean0, standard_error, out=np.zeros_like(standard_error), where=standard_error > 0)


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


# ---------------------------------------------------------------- Exact permutation tests (sparse columns)
# A column with s non-zero samples is summarised by J, the number of cases among its non-zero samples, and T, the
# rank sum of those cases within the non-zeros. Under random labels J is hypergeometric and, given J = j, the non-zero
# cases are a uniform j-subset of the non-zeros, so the joint null of (J, T) is exact and cheap for
# s <= EXACT_MAX_NONZERO. Without ties among the non-zeros (ranks 1..s) it depends on s only, so one table serves all
# columns. Tied non-zeros: Mann-Whitney uses midranks and the null of the column's own tie pattern (tied_p_values);
# the two-part test breaks ties by sample order, a label-free rule.

EXACT_MAX_NONZERO = 200
FISHER_TOLERANCE = 1e-7  # relative tolerance for equal probabilities in the two-sided Fisher test (as R)


def mann_whitney_exact(Z, max_nonzero=EXACT_MAX_NONZERO, workers=WORKERS):
    """Two-sided exact permutation Mann-Whitney test for columns with at most max_nonzero non-zero samples.

    The statistic is |W - E W|, W the case rank sum with midranks for all ties, so the p-values are those of R's
    coin::wilcox_test(distribution = "exact"). Denser columns keep the asymptotic test (mann_whitney).

    Args:
        Z: Samples × features nonnegative sparse matrix without constant columns.
        max_nonzero: Largest number of non-zero samples with an exact p-value (S).
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, batch × features. Every label vector must have the same number of cases.
    """
    return exact_test(Z, "mann_whitney", max_nonzero, workers)


def mann_whitney_one_sided(Z, max_nonzero=EXACT_MAX_NONZERO, workers=WORKERS):
    """One-sided exact permutation Mann-Whitney tests, in both directions (E23). Half of a two-sided exact p-value is
    not a one-sided p-value: the null of a sparse column is skewed.

    Args:
        Z: Samples × features nonnegative sparse matrix without constant columns.
        max_nonzero: Largest number of non-zero samples with an exact p-value; denser columns use the normal
            approximation of mann_whitney, whose null is symmetric.
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, 2 × batch × features: [0] P(W >= observed), small if the cases are higher; [1]
        P(W <= observed), small if they are lower. Every label vector must have the same number of cases.
    """
    upper = exact_test(Z, "mann_whitney_one_sided", max_nonzero, workers)
    # The cases are lower exactly when the controls are higher
    return lambda Y: np.stack([upper(Y), upper(1 - np.atleast_2d(Y))])


def two_part_exact(Z, max_nonzero=EXACT_MAX_NONZERO, workers=WORKERS):
    """Exact two-part test: presence (Fisher on J) and abundance among the non-zeros (Wilcoxon on T given J).

    The parts are combined as G = -2 log p1 - 2 log p2 and G is referred to its exact null. Denser columns refer G
    to chi-square with 4 df, with a normal approximation for p2; this is valid since P(p2 <= b | J) <= b.

    Args:
        Z: Samples × features nonnegative sparse matrix without constant columns.
        max_nonzero: Largest number of non-zero samples with an exact p-value (S).
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, batch × features. Every label vector must have the same number of cases.
    """
    return exact_test(Z, "two_part", max_nonzero, workers)


def exact_test(Z, test, max_nonzero, workers):
    """Prepare a column's non-zero ranks once and return the p-value function of one exact test.

    Args:
        Z: Samples × features nonnegative sparse matrix without constant columns.
        test: "mann_whitney", "mann_whitney_one_sided" or "two_part".
        max_nonzero: Largest number of non-zero samples with an exact p-value.
        workers: Threads over feature chunks.

    Returns:
        test(Y) -> p-values, batch × features.
    """
    presence, ranks, n_nonzero = nonzero_ranks(Z, "ordinal" if test == "two_part" else "average", workers)
    max_nonzero = min(max_nonzero, Z.shape[0])
    # Columns with tied non-zeros: midranks have a smaller sum of squares than 1..s
    squares = np.asarray(ranks.power(2).sum(axis=0)).ravel()
    tied = np.flatnonzero((squares < n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) / 6) & (n_nonzero <= max_nonzero))
    # Dense columns of the Mann-Whitney test keep the asymptotic p-value
    dense = np.flatnonzero(n_nonzero > max_nonzero)
    dense_test = None
    if test != "two_part" and len(dense):
        dense_test = partial(mann_whitney_p_values, *pooled_ranks(Z[:, dense], workers), workers=workers,
                             one_sided=test == "mann_whitney_one_sided")
    return partial(exact_p_values, presence, ranks, n_nonzero, tied, test, max_nonzero, dense_test, workers=workers)


def nonzero_ranks(Z, ties, workers):
    """Rank the non-zero entries within each column.

    Args:
        Z: Samples × features nonnegative sparse matrix.
        ties: "average" (midranks) or "ordinal" (broken by sample order).
        workers: Threads over feature chunks.

    Returns:
        presence: Sparse 0/1 matrix of the non-zero entries.
        ranks: Sparse matrix of their ranks 1..s within the column.
        n_nonzero: Number of non-zero samples s of each column.
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64, copy=True)
    Z.sum_duplicates()
    Z.eliminate_zeros()
    n, n_features = Z.shape
    n_nonzero = np.diff(Z.indptr)
    rank_values = np.empty(Z.nnz)

    def rank_chunk(start, end):
        """Fill rank_values for columns start:end."""
        # The n - s zeros take the lowest ranks
        ranks = stats.rankdata(Z[:, start:end].toarray(), method=ties, axis=0) - (n - n_nonzero[start:end])
        low, high = Z.indptr[start], Z.indptr[end]
        columns = np.repeat(np.arange(end - start), n_nonzero[start:end])
        rank_values[low:high] = ranks[Z.indices[low:high], columns]

    run_chunks(rank_chunk, n_features, CHUNK, workers)
    presence = sparse.csc_matrix((np.ones(Z.nnz), Z.indices, Z.indptr), shape=Z.shape)
    ranks = sparse.csc_matrix((rank_values, Z.indices, Z.indptr), shape=Z.shape)
    return presence, ranks, n_nonzero


def exact_p_values(presence, ranks, n_nonzero, tied, test, max_nonzero, dense_test, Y, workers=WORKERS):
    """P-values of one exact test for each label vector, by lookup of (s, J, T) in the null tables.

    Args:
        presence, ranks, n_nonzero: Output of nonzero_ranks.
        tied: Columns with midranks among the non-zeros, which have their own null (empty for the two-part test).
        test: "mann_whitney", "mann_whitney_one_sided" or "two_part".
        max_nonzero: Largest number of non-zero samples with an exact p-value.
        dense_test: Asymptotic Mann-Whitney test of the denser columns (Mann-Whitney only), or None.
        Y: Label vectors, batch × samples (or one vector).
        workers: Threads over feature chunks.

    Returns:
        P-values, batch × features.
    """
    groups = np.atleast_2d(Y).astype(np.float64)
    n, n_features = presence.shape
    case_counts = groups.sum(axis=1)
    assert (case_counts == case_counts[0]).all(), "the exact tables need one number of cases"
    one_sided = test == "mann_whitney_one_sided"
    offsets, mann_whitney_table, two_part_table, fisher = exact_tables(n, int(case_counts[0]), max_nonzero, one_sided)
    table = two_part_table if test == "two_part" else mann_whitney_table
    p_values = np.empty((len(groups), n_features))

    def p_value_chunk(start, end):
        """Fill p_values for columns start:end."""
        cases = np.rint(groups @ presence[:, start:end]).astype(np.int64)
        rank_sums = np.rint(groups @ ranks[:, start:end]).astype(np.int64)
        size = n_nonzero[start:end]
        # Exact columns: look up (s, J, T) in the flat table
        exact = size <= max_nonzero
        columns = np.arange(start, end)[exact]
        j, t = cases[:, exact], rank_sums[:, exact]
        p_values[:, columns] = table[offsets[size[exact], j] + t - j * (j + 1) // 2]
        if test != "two_part":
            return
        # Dense columns of the two-part test: exact Fisher p1, normal p2, chi-square(4) combination
        columns = np.arange(start, end)[~exact]
        size, j, t = size[~exact], cases[:, ~exact], rank_sums[:, ~exact]
        variance = j * (size - j) * (size + 1) / 12
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.abs(t - j * (size + 1) / 2) - .5) / np.sqrt(variance)
        p2 = np.where(variance > 0, np.minimum(1, 2 * stats.norm.sf(z)), 1.)
        log_product = np.log(fisher[size, j]) + np.log(p2)
        p_values[:, columns] = np.exp(log_product) * (1 - log_product)

    run_chunks(p_value_chunk, n_features, max(CHUNK, -(-n_features // workers)), workers)

    # Tied non-zeros: the distance of 2W from its mean, looked up in the null of the column's own tie pattern
    n1 = int(case_counts[0])
    tied_cases, tied_sums = groups @ presence[:, tied], groups @ ranks[:, tied]

    def tied_chunk(start, end):
        """Fill p_values for the tied columns start:end."""
        for k in range(start, end):
            s = n_nonzero[tied[k]]
            doubled = np.rint(2 * np.sort(ranks[:, [tied[k]]].data)).astype(np.int64)
            two_w = (n1 - tied_cases[:, k]) * (n - s + 1) + 2 * (n - s) * tied_cases[:, k] + 2 * tied_sums[:, k]
            distance = null_distance(np.rint(two_w).astype(np.int64), n, n1, s, one_sided)
            p_values[:, tied[k]] = tied_p_values(n, n1, tuple(doubled.tolist()), one_sided)[distance]

    run_chunks(tied_chunk, len(tied), 8, workers)
    if dense_test is not None:
        p_values[:, n_nonzero > max_nonzero] = dense_test(groups)
    return p_values


def null_distance(two_w, n, n1, s, one_sided):
    """Distance of 2W from its null mean n1 (n + 1): absolute for the two-sided test. For the one-sided test it keeps
    its sign and is shifted by its largest size, so that it is an index >= 0.

    Args:
        two_w: Twice the case rank sums (integers).
        n: Number of samples.
        n1: Number of cases.
        s: Number of non-zero samples.
        one_sided: Which of the two.

    Returns:
        Array of integers, large for a small p-value.
    """
    signed = two_w - n1 * (n + 1)
    # The largest distance has all non-zeros in the smaller class
    return signed + max(n1, n - n1) * s if one_sided else np.abs(signed)


@lru_cache(maxsize=4096)
def tied_p_values(n, n1, doubled_ranks, one_sided=False):
    """Exact Mann-Whitney p-values of a column with tied non-zeros, for its own tie pattern.

    Args:
        n: Number of samples.
        n1: Number of cases.
        doubled_ranks: Tuple with twice the midranks of the s non-zeros within the non-zeros (integers), sorted.
        one_sided: P(W >= observed) instead of the two-sided p-value.

    Returns:
        p-value for each null_distance = 0, 1, 2, ...
    """
    s = len(doubled_ranks)
    counts = subset_sum_counts(np.array(doubled_ranks), min(s, n1))
    mass = np.zeros((1 + one_sided) * max(n1, n - n1) * s + 1)
    for j in range(max(0, n1 - (n - s)), min(s, n1) + 1):
        # Null probability of (J = j, 2T = t) is h(j) counts[j, t] / C(s, j), h the hypergeometric law of J
        log_h = log_choose(s, j) + log_choose(n - s, n1 - j) - log_choose(n, n1)
        t = np.flatnonzero(counts[j])
        distance = null_distance((n1 - j) * (n - s + 1) + 2 * (n - s) * j + t, n, n1, s, one_sided)
        mass += np.bincount(distance, np.exp(log_h) * counts[j, t] / counts[j].sum(), minlength=len(mass))
    return np.minimum(1, np.cumsum(mass[::-1])[::-1])


@njit(nogil=True, cache=True)
def subset_sum_counts(scores, max_size):
    """Count subsets by size and sum (the shift algorithm of Streitberg & Roehmel 1986).

    Args:
        scores: Positive integers.
        max_size: Largest subset size counted.

    Returns:
        counts[j, t] = number of j-subsets of the scores with sum t.
    """
    counts = np.zeros((max_size + 1, scores.sum() + 1))
    counts[0, 0] = 1
    total = 0
    for i, score in enumerate(scores):
        total += score
        # Subsets with this score extend the (j - 1)-subsets of the earlier ones; j runs down so those are unchanged
        for j in range(min(i + 1, max_size), 0, -1):
            for t in range(score, total + 1):
                counts[j, t] += counts[j - 1, t - score]
    return counts


@lru_cache(maxsize=2)
def exact_tables(n, n1, max_nonzero, one_sided=False):
    """Exact null p-values of both tests for every (s, J, T) with s <= max_nonzero, and Fisher p1 for all s.

    N_s(j, t), the number of j-subsets of {1..s} with sum t, follows N_s(j, t) = N_{s-1}(j, t) + N_{s-1}(j-1, t-s).
    The null probability of (J, T) = (j, t) is h_s(j) N_s(j, t) / C(s, j), h_s the hypergeometric law of J.

    Args:
        n: Number of samples.
        n1: Number of cases.
        max_nonzero: Largest number of non-zero samples S (at most n).
        one_sided: Fill the Mann-Whitney table with P(W >= observed) instead of the two-sided p-values.

    Returns:
        offsets: (S + 1) × (S + 1) start of (s, j) in the flat tables; (s, j, t) sits at offsets[s, j] + t - j(j+1)/2.
        mann_whitney: Flat exact Mann-Whitney p-values.
        two_part: Flat exact two-part p-values.
        fisher: (n + 1) × (n1 + 1) two-sided Fisher p-values of J = j for a column with s non-zeros.
    """
    # Fisher p1 and the hypergeometric law of J for every s
    fisher = np.ones((n + 1, n1 + 1))
    hypergeometric = np.zeros((n + 1, n1 + 1))
    for s in range(1, n + 1):
        j = np.arange(max(0, n1 - (n - s)), min(s, n1) + 1)
        h = np.exp(log_choose(s, j) + log_choose(n - s, n1 - j) - log_choose(n, n1))
        h /= h.sum()
        hypergeometric[s, j] = h
        # Two-sided Fisher: total probability of the values of J no more likely than the observed one
        ordered = np.sort(h)
        below = np.searchsorted(ordered, h * (1 + FISHER_TOLERANCE), side="right") - 1
        fisher[s, j] = np.minimum(1, np.cumsum(ordered)[below])
    # Flat layout: (s, j) holds the j(s - j) + 1 possible rank sums of j cases among s non-zeros
    lengths = np.zeros((max_nonzero + 1, max_nonzero + 1), dtype=np.int64)
    for s in range(max_nonzero + 1):
        j = np.arange(s + 1)
        lengths[s, :s + 1] = j * (s - j) + 1
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).reshape(lengths.shape)
    mann_whitney_table = np.ones(lengths.sum())
    two_part_table = np.ones(lengths.sum())
    counts = [np.ones(1)]  # counts[j][t - j(j+1)/2] = N_s(j, t)
    for s in range(1, max_nonzero + 1):
        counts = add_rank(counts, s)
        positions, weights, distances, statistics = [], [], [], []
        for j in range(max(0, n1 - (n - s)), min(s, n1) + 1):
            # Conditional law of T given J = j and the two-sided Wilcoxon p2 (symmetric about its mean)
            q = counts[j] / counts[j].sum()
            upper = np.cumsum(q[::-1])[::-1]
            index = np.arange(len(q))
            p2 = np.minimum(1, 2 * upper[np.maximum(index, len(q) - 1 - index)])
            rank_sum = j * (j + 1) // 2 + index
            # 2W: zeros at midrank (n - s + 1) / 2, non-zero case ranks n - s + rank within the non-zeros
            two_w = (n1 - j) * (n - s + 1) + 2 * ((n - s) * j + rank_sum)
            positions.append(offsets[s, j] + index)
            weights.append(hypergeometric[s, j] * q)
            distances.append(null_distance(two_w, n, n1, s, one_sided))
            statistics.append(-2 * np.log(fisher[s, j]) - 2 * np.log(p2))
        positions, weights = np.concatenate(positions), np.concatenate(weights)
        mann_whitney_table[positions] = upper_tail(np.concatenate(distances), weights)
        # Rounding merges equal statistics that differ by float noise (merging can only raise a p-value)
        two_part_table[positions] = upper_tail(np.round(np.concatenate(statistics), 9), weights)
    return offsets, mann_whitney_table, two_part_table, fisher


def add_rank(counts, s):
    """Update subset-sum counts from ranks {1..s-1} to {1..s}.

    Args:
        counts: counts[j][t - j(j+1)/2] = number of j-subsets of {1..s-1} with sum t, j = 0..s-1.

    Returns:
        The same counts for {1..s}, j = 0..s.
    """
    new = [np.ones(1)]
    for j in range(1, s + 1):
        row = np.zeros(j * (s - j) + 1)
        # Subsets without s keep their sum; subsets with s add s to a (j - 1)-subset of {1..s-1}
        if j < s:
            row[:len(counts[j])] += counts[j]
        row[s - j:s - j + len(counts[j - 1])] += counts[j - 1]
        new.append(row)
    return new


def upper_tail(values, weights):
    """P(V >= v) for each entry v of a discrete law given by values and their probabilities.

    Args:
        values: Values of the statistic.
        weights: Their null probabilities (summing to one).

    Returns:
        Upper-tail probability of each entry, at most one.
    """
    distinct, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights, minlength=len(distinct))
    return np.minimum(1, np.cumsum(mass[::-1])[::-1][inverse])


# ---------------------------------------------------------------- Scores adjusted for the shift of a species (E26)
# Under shuffled labels the Mann-Whitney scores of a species' genes have the correlations of their ranks, z = b W + noise with one dominant
# factor W: a chance association of the species as a whole. Removing b W is the dependence-adjusted procedure of Fan, Han & Gu (2012).

LOADING_RANGE = (.01, .975)  # of |b|; at 1 nothing of the gene's own would be left


def factor_loadings(values):
    """How closely every gene follows its species: the correlation of its ranks with the first principal component of the
    species' ranks.

    Args:
        values: Samples × genes of one species, dense, without constant columns.

    Returns:
        Loading b per gene (|b| clipped to LOADING_RANGE), and the ranks, centred and scaled to unit length.
    """
    ranks = stats.rankdata(values, axis=0)
    ranks -= ranks.mean(axis=0)
    ranks /= np.sqrt((ranks ** 2).sum(axis=0))
    last = len(ranks) - 1
    component = linalg.eigh(ranks @ ranks.T, subset_by_index=[last, last])[1][:, 0]
    loadings = component @ ranks
    return np.copysign(np.clip(np.abs(loadings), *LOADING_RANGE), loadings), ranks


@njit(cache=True)
def species_shifts(z, loadings, starts, rounds=8, trim=2.):
    """The realised shift W of every species: the L1 fit of z = b W (the median of z / b with weights |b|), repeated on the
    genes within trim residual SDs of the last fit, so that a signal in a minority of the genes drops out.

    Args:
        z: Signed normal score per gene, genes sorted by species.
        loadings: Loading b per gene (factor_loadings).
        starts: First position of every species, then the number of genes.
        rounds: Largest number of fits.
        trim: Distance |z - b W|, in SDs sqrt(1 - b^2), up to which a gene takes part in the next fit. The fits stop when fewer than
            half of the genes are that close.

    Returns:
        W per species.
    """
    shifts = np.zeros(len(starts) - 1)
    for i in range(len(shifts)):
        score, b = z[starts[i]:starts[i + 1]], loadings[starts[i]:starts[i + 1]]
        ratio, weight, spread = score / b, np.abs(b), np.sqrt(1 - b ** 2)
        order = np.argsort(ratio)
        used = np.ones(len(b), np.bool_)
        for _ in range(rounds):
            total = np.cumsum(np.where(used[order], weight[order], 0.))
            shifts[i] = ratio[order[np.searchsorted(total, total[-1] / 2)]]
            near = np.abs(score - b * shifts[i]) <= trim * spread
            if 2 * near.sum() < len(b):
                break
            used = near
    return shifts


def beyond_shift(z, loadings, shifts):
    """How far a gene goes beyond the shift of its species, in either direction: max(0, |z| - |b W|) / sqrt(1 - b^2).

    Args:
        z, loadings: Signed normal score and loading b per gene.
        shifts: Shift W of the gene's species, per gene.

    Returns:
        Score per gene, in SDs of the gene's own part. Its null distribution comes from shuffled labels.
    """
    return np.maximum(0, np.abs(z) - np.abs(loadings * shifts)) / np.sqrt(1 - loadings ** 2)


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
