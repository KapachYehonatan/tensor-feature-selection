"""Stage 2: order the clustered features and choose which ones are discovered.

A selection procedure takes the training matrix Z (samples × clusters), the
evidence-based order of its columns, the evidence itself and a bound correction
correct(evidence) -> mask. It returns:
    ranking: the first rank_limit columns used for Top-K prediction (no cutoff);
    discoveries: the columns passing the correction, in ranking order.
"""
import numpy as np
from scipy import sparse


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
