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
