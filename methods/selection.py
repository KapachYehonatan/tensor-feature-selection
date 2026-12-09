"""Stage 2: order the clustered features and choose which ones are discovered.

A selection procedure takes the training matrix Z (samples × clusters), the
evidence-based order of its columns, the evidence itself and a bound correction
correct(evidence) -> mask. It returns:
    ranking: the first rank_limit columns used for Top-K prediction (no cutoff);
    discoveries: the columns passing the correction, in ranking order.
"""
import numpy as np
from scipy import sparse, stats
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression


def rank_features(evidence, ids, larger_is_stronger):
    """Order columns from strongest to weakest evidence.

    Args:
        evidence: P-values or log e-values per column.
        ids: Feature or cluster ID per column; breaks ties.
        larger_is_stronger: True for e-values, False for p-values.

    Returns:
        Column positions, strongest first.
    """
    score = -evidence if larger_is_stronger else evidence
    return np.lexsort((ids, score))


def flat(Z, order, evidence, correct, rank_limit):
    """Test every column once and correct over the whole family.

    Args:
        Z: Training samples × clusters matrix (unused; kept for a common signature).
        order: Columns sorted by evidence strength.
        evidence: P-values or log e-values per column.
        correct: Bound correction, evidence -> boolean discovery mask.
        rank_limit: Number of ranked columns to return for prediction.

    Returns:
        ranking, discoveries
    """
    discoveries = order[correct(evidence)[order]]
    return order[:rank_limit], discoveries


def correlation_filter(Z, order, evidence, correct, rank_limit, threshold):
    """Drop columns whose |Pearson r| with an already accepted, stronger column is >= threshold.

    Discoveries: filter the flat discoveries, then rerun the correction on the full
    family with removed columns set to p = 1 (masked-p). Ranking: filter the
    complete order until rank_limit columns are accepted. Expects p-value evidence.

    Args:
        Z: Training samples × clusters matrix.
        order: Columns sorted by evidence strength.
        evidence: P-values per column.
        correct: Bound correction, p-values -> boolean discovery mask.
        rank_limit: Number of ranked columns to return for prediction.
        threshold: Absolute correlation above which a weaker column is dropped.

    Returns:
        ranking, discoveries
    """
    # Filter the flat discoveries
    candidates = order[correct(evidence)[order]]
    accepted = greedy_correlation_filter(Z, candidates, threshold)
    # Correct again over the full family, with the removed columns set to p = 1
    masked = np.ones_like(evidence)
    masked[accepted] = evidence[accepted]
    discoveries = accepted[correct(masked)[accepted]]
    # Prediction ranking: filter the complete order
    ranking = greedy_correlation_filter(Z, order, threshold, limit=rank_limit)
    return ranking, discoveries


def greedy_correlation_filter(Z, order, threshold, limit=None):
    """Walk columns in order and accept one unless it correlates >= threshold with an accepted column.

    Args:
        Z: Samples × columns matrix.
        order: Candidate columns, strongest first.
        threshold: Absolute Pearson correlation cutoff.
        limit: Stop after this many accepted columns.

    Returns:
        Accepted columns, in order.
    """
    Z = sparse.csc_matrix(Z, dtype=float)
    limit = len(order) if limit is None else min(limit, len(order))
    directions = np.empty((limit, Z.shape[0]))
    accepted = []
    for column in order:
        if len(accepted) == limit:
            break
        # Centered unit vector: dot products of these are Pearson correlations
        z = Z[:, column].toarray().ravel()
        z -= z.mean()
        z /= np.linalg.norm(z)
        if accepted and np.any(np.abs(directions[:len(accepted)] @ z) >= threshold):
            continue
        directions[len(accepted)] = z
        accepted.append(column)
    return np.asarray(accepted, dtype=int)


def scaled_ranks(X):
    """Average ranks of each column scaled to [0, 1] (ties share their mean rank).

    Args:
        X: Dense samples × columns array.

    Returns:
        Array of the same shape.
    """
    n = X.shape[0]
    return (stats.rankdata(X, axis=0) - 1) / max(n - 1, 1)


def nearest_neighbour(X):
    """Index of each sample's nearest other sample (Euclidean).

    Args:
        X: Samples × dimensions (ties must already be broken, e.g. by jitter).

    Returns:
        Integer array of neighbour indices.
    """
    return cKDTree(X).query(X, k=2)[1][:, 1]


def azadkia_chatterjee(y, z, X=None):
    """Azadkia-Chatterjee coefficient T_n(y, z | X) (Ann. Statist. 2021); unconditional T_n(y, z) if X is None.

    Args:
        y: Outcome values (ranks are taken; binary labels are fine).
        z: Candidate column, samples × 1 (or 1-D).
        X: Already chosen columns, samples × p, or None.

    Returns:
        The coefficient (0 in the limit iff y is independent of z given X).
    """
    n = len(y)
    R = stats.rankdata(y, method="max")  # #{j : y_j <= y_i}
    z = np.reshape(z, (n, -1))
    if X is None:
        L = n - stats.rankdata(y, method="min") + 1  # #{j : y_j >= y_i}
        M = nearest_neighbour(z)
        return np.sum(n * np.minimum(R, R[M]) - L ** 2) / np.sum(L * (n - L))
    N = nearest_neighbour(X)
    M = nearest_neighbour(np.column_stack((X, z)))
    denominator = np.sum(R - np.minimum(R, R[N]))
    return np.sum(np.minimum(R, R[M]) - np.minimum(R, R[N])) / denominator if denominator > 0 else 0.


def foci(Z, y, max_steps=30, seed=42, jitter=1e-9):
    """Feature Ordering by Conditional Independence: forward selection by the Azadkia-Chatterjee coefficient.

    Columns are replaced by scaled ranks with a small seeded jitter, so nearest-neighbour ties are broken at random.
    Step 1 takes the column with the largest T_n(y, z); each later step the largest T_n(y, z | chosen); it stops
    when that coefficient is <= 0.

    Args:
        Z: Candidate columns, samples × columns (dense or sparse).
        y: Outcome values.
        max_steps: Largest number of columns chosen.
        seed: Seed of the jitter.
        jitter: Size of the jitter relative to the rank spacing.

    Returns:
        Chosen column indices, in order.
    """
    Z = Z.toarray() if sparse.issparse(Z) else np.asarray(Z, dtype=float)
    U = scaled_ranks(Z) + np.random.default_rng(seed).uniform(0, jitter, Z.shape)
    chosen = []
    for _ in range(min(max_steps, U.shape[1])):
        X = U[:, chosen] if chosen else None
        candidates = [k for k in range(U.shape[1]) if k not in chosen]
        scores = [azadkia_chatterjee(y, U[:, k], X) for k in candidates]
        best = int(np.argmax(scores))
        if scores[best] <= 0:
            break
        chosen.append(candidates[best])
    return np.asarray(chosen, dtype=int)


def pooled_t(Z, y):
    """Student two-sample t statistic of each column (cases minus controls, pooled variance); 0 for a constant column.

    Args:
        Z: Samples × columns matrix (dense or sparse).
        y: Binary labels.

    Returns:
        t per column.
    """
    Z = sparse.csr_matrix(Z, dtype=np.float64)
    cases = (np.asarray(y) == 1).astype(np.float64)
    n1, n0 = cases.sum(), len(cases) - cases.sum()
    # Class means and within-class sums of squared deviations from sparse products
    squares = Z.multiply(Z).T
    mean1, mean0 = Z.T @ cases / n1, Z.T @ (1 - cases) / n0
    deviations1 = np.maximum(squares @ cases - n1 * mean1 ** 2, 0)
    deviations0 = np.maximum(squares @ (1 - cases) - n0 * mean0 ** 2, 0)
    standard_error = np.sqrt((deviations1 + deviations0) / (n1 + n0 - 2) * (1 / n1 + 1 / n0))
    return np.divide(mean1 - mean0, standard_error, out=np.zeros(Z.shape[1]), where=standard_error > 0)


def pooled_t_order(Z, y, limit):
    """Columns by decreasing |pooled t| (ties by column index), the first limit of them.

    The same order as |Pearson r with y| (t is increasing in r) and as the L2 logistic weight on scaled columns as
    C -> 0 (proportional to the mean difference over the column's SD).

    Args:
        Z: Samples × columns matrix.
        y: Binary labels.
        limit: Number of columns returned.

    Returns:
        Column positions.
    """
    t = pooled_t(Z, y)
    return np.lexsort((np.arange(len(t)), -np.abs(t)))[:limit]


def mrmr_order(ranked, y, limit, redundancy="max", block=2000, batch=256):
    """Minimum redundancy maximum relevance (Peng et al. 2005) on Spearman correlations, greedy and exact.

    rel(k) = |rho(z_k, y)| and red(k, s) = |rho(z_k, z_s)|. Step 1 picks the most relevant column; each later step the
    column with the largest rel(k) - max_s red(k, s) ("max") or rel(k) - mean_s red(k, s) ("mean") over the picked
    columns s. Since red >= 0, a column with rel(k) at or below the best score so far cannot win, so each step scans
    the relevance order only down to that point. A column's score is updated only when it could win: with "max" its
    score can only fall as picks are added, so a score from fewer picks is an upper bound and only the `batch` columns
    with the highest bounds are updated until the best one is current (lazy greedy, Minoux 1978); "mean" scores have no
    such bound, so every scanned column is updated with each new pick (eager). Ties go to the more relevant column, then
    the smaller column index.

    Args:
        ranked: pooled_ranks(Z) of the training rows (methods/statistical_tests.py).
        y: Binary labels of those rows.
        limit: Number of columns picked.
        redundancy: "max" or "mean".
        block: Columns scanned at once.
        batch: Columns updated at once ("max").

    Returns:
        Picked column positions, in order.
    """
    ranks, zero_ranks, tie_terms = ranked
    ranks = sparse.csc_matrix(ranks)
    n, m = ranks.shape
    # SD of each column's ranks (ties averaged); a constant column gets an infinite SD, so its standardized ranks are 0
    rank_sd = np.sqrt(np.maximum((n * n - 1) / 12 - tie_terms / (12 * n), 0))
    rank_sd[rank_sd < 1e-9] = np.inf
    centered_y = np.asarray(y, dtype=np.float64) - np.mean(y)
    relevance = np.abs(ranks.T @ centered_y) / n / (rank_sd * centered_y.std())
    by_relevance = np.lexsort((np.arange(m), -relevance))
    relevance_sorted = relevance[by_relevance]

    def standardized(columns):
        """Centered ranks over their SD: dot products / n are Spearman correlations."""
        return (ranks[:, columns].toarray() + zero_ranks[columns] - (n + 1) / 2) / rank_sd[columns]

    def update(columns, first, step):
        """Fold red(k, s) of the picks first, ..., step - 1 into the max (or sum) of the given columns (indices or a
        slice)."""
        similarity = np.abs(scanned[:, columns].T @ picked_ranks[:, first:step]) / n
        if redundancy == "max":
            summary[columns] = np.maximum(summary[columns], similarity.max(axis=1))
        else:
            summary[columns] += similarity.sum(axis=1)
        seen[columns] = step
        penalty = summary[columns] if redundancy == "max" else summary[columns] / step
        score[columns] = np.where(available[columns], relevance_sorted[columns] - penalty, -np.inf)

    n_picks = min(limit, m)
    picked = np.empty(n_picks, dtype=int)
    picked_ranks = np.empty((n, n_picks))
    # The scanned prefix of the relevance order (positions in it): standardized ranks (kept, so each is ranked once),
    # the max (or sum) of red over the first seen picks, and the score from those picks (-inf once picked)
    scanned = np.empty((n, min(m, block)))
    summary, seen, score = np.zeros(m), np.zeros(m, dtype=int), np.full(m, -np.inf)
    available = np.ones(m, dtype=bool)
    depth = 0
    for step in range(n_picks):
        while True:
            best = int(np.argmax(score[:depth])) if depth else -1
            # Columns beyond the scanned prefix score at most their relevance: scan one more block if that could win
            if depth < m and (depth == 0 or relevance_sorted[depth] > score[best]):
                end = min(depth + block, m)
                if end > scanned.shape[1]:
                    scanned = np.concatenate((scanned, np.empty((n, max(scanned.shape[1], end - depth)))), axis=1)
                scanned[:, depth:end] = standardized(by_relevance[depth:end])
                score[depth:end] = relevance_sorted[depth:end]
                if redundancy == "mean" and step:
                    update(slice(depth, end), 0, step)  # eager: the new block sees every pick at once
                depth = end
                continue
            if seen[best] == step:
                break
            # "max" only ("mean" scores are always current): update the highest outdated bounds, from the earliest
            # pick among them (folding a pick in twice leaves the max unchanged)
            stale = np.flatnonzero((seen[:depth] < step) & available[:depth])
            if len(stale) > batch:
                stale = stale[np.argpartition(-score[stale], batch - 1)[:batch]]
            update(stale, seen[stale].min(), step)
        picked[step] = by_relevance[best]
        picked_ranks[:, step] = scanned[:, best]
        available[best] = False
        score[best] = -np.inf
        if redundancy == "mean":
            update(slice(0, depth), step, step + 1)  # eager: every scanned column against the new pick
    return picked


def l1_entry_order(Z, y, n_c=20, ratio=1e3, tol=1e-8):
    """Columns in the order they enter the class-balanced L1 logistic path (liblinear, intercept penalized as in
    new_model), over n_c values of C log-spaced from the smallest C that selects any column up to ratio times it.

    In lambda = 1 / C, the KKT condition of an inactive column j is |sum_i s_i (y_i - p_i) z_ij| <= lambda (s_i the
    balanced class weight). At each lambda only the columns active earlier on the path and the columns violating
    that condition at the previous solution are fitted; the conditions are then checked on all columns and violators
    are added until none remain (ever-active working set with KKT checks, Tibshirani et al. 2012), so the fit equals
    the fit on all columns. A small working set also lets liblinear converge: on the strong-rule set (about 10^5 of
    5 × 10^5 columns) its relative stopping rule left KKT residuals of 16% of lambda (E18 profiling, JoS_2022).

    Args:
        Z: Samples × columns matrix, already scaled.
        y: Binary labels.
        n_c: Number of C values.
        ratio: Largest over smallest C.
        tol: liblinear tolerance. 1e-8 leaves KKT residuals near 1e-3 of lambda (JoS_2022, Identity); 1e-10
            (1e-5 of lambda) hits max_iter on the few hundred dense, collinear columns of Bacteria collapse (E18).

    Returns:
        Entered columns in entry order (ties: larger |coefficient| at entry, then column index), path length (the
        number of columns that ever entered).
    """
    Z = sparse.csc_matrix(Z, dtype=np.float64)
    y = np.asarray(y)
    m = Z.shape[1]
    weights = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    # At w = 0 every probability is 1/2; the intercept's gradient is 0 under balanced weights
    gradient = np.abs(Z.T @ (weights * (y - .5)))
    lambdas = gradient.max() / np.logspace(0, np.log10(ratio), n_c)
    entry_c, entry_size = np.full(m, np.inf), np.zeros(m)
    active = np.zeros(m, dtype=bool)
    for lam in lambdas[1:]:
        working = active | (gradient > lam)
        while True:
            columns = np.flatnonzero(working)
            model = LogisticRegression(l1_ratio=1., C=1 / lam, solver="liblinear", class_weight="balanced", tol=tol,
                                       max_iter=10000, random_state=0).fit(Z[:, columns].tocsr(), y)
            probability = model.predict_proba(Z[:, columns].tocsr())[:, 1]
            gradient = np.abs(Z.T @ (weights * (y - probability)))
            violators = ~working & (gradient > lam)
            if not violators.any():
                break
            working |= violators
        coef = np.zeros(m)
        coef[columns] = model.coef_[0]
        new = (coef != 0) & np.isinf(entry_c)
        entry_c[new], entry_size[new] = 1 / lam, np.abs(coef[new])
        active |= coef != 0
    entered = np.flatnonzero(np.isfinite(entry_c))
    return entered[np.lexsort((entered, -entry_size[entered], entry_c[entered]))], len(entered)
