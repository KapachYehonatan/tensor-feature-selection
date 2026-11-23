"""Stage 1 aggregations: turn each cluster of features into one feature.

Every aggregation has the signature (X, labels, rows) -> (Z, ids):
    X: samples × features matrix (all samples);
    labels: cluster label per feature;
    rows: rows used to fit the aggregation (training rows; never uses y);
    Z: samples × clusters CSR matrix, columns in the order of ids;
    ids: sorted unique cluster labels.
"""
import numpy as np
from scipy import sparse, stats

MAX_MEDOID_MEMBERS = 200
SEED = 42


def mean(X, labels, rows=None):
    """Average of the members' values.

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        rows: Unused (the mean needs no fitting).

    Returns:
        Z (cluster means), ids.
    """
    ids, column = np.unique(labels, return_inverse=True)
    sizes = np.bincount(column)
    # Feature -> cluster matrix with weight 1 / cluster size: X @ membership gives the means
    membership = sparse.csr_matrix((1.0 / sizes[column], (np.arange(len(labels)), column)),
                                   shape=(len(labels), len(ids)))
    return (sparse.csr_matrix(X, dtype=np.float64) @ membership).tocsr(), ids


def detected_fraction(X, labels, rows=None):
    """Fraction of the members detected (value > 0) in each sample.

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        rows: Unused.

    Returns:
        Z (detected fractions), ids.
    """
    detected = sparse.csr_matrix(X > 0, dtype=np.float64)
    return mean(detected, labels)


def maximum(X, labels, rows=None):
    """Largest member value in each sample.

    Args:
        X: Samples × features nonnegative matrix.
        labels: Cluster label per feature.
        rows: Unused.

    Returns:
        Z (cluster maxima), ids.
    """
    ids, column = np.unique(labels, return_inverse=True)
    entries = sparse.coo_matrix(X)
    # Sort entries by (sample, cluster, value); the last entry of each (sample, cluster) is the maximum
    key = entries.row.astype(np.int64) * len(ids) + column[entries.col]
    order = np.lexsort((entries.data, key))
    key = key[order]
    last = np.r_[key[1:] != key[:-1], True]
    sample, cluster = np.divmod(key[last], len(ids))
    Z = sparse.csr_matrix((entries.data[order][last], (sample, cluster)), shape=(X.shape[0], len(ids)))
    return Z, ids


def first_component(X, labels, rows):
    """Projection on the first principal component of the standardized members (max-variance direction).

    Means, standard deviations and weights come from the fitting rows; members constant
    there get weight 0. The sign makes the component correlate positively with the
    cluster mean. Singletons keep their raw values (same ranks as the standardized ones).

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        rows: Fitting rows.

    Returns:
        Z (component scores), ids.
    """
    X = sparse.csc_matrix(X, dtype=np.float64)
    ids, members_of = cluster_members(labels)
    sizes = np.array([len(members) for members in members_of])
    single, multi = np.flatnonzero(sizes == 1), np.flatnonzero(sizes > 1)
    scores = np.empty((X.shape[0], len(multi)))
    for column, k in enumerate(multi):
        scores[:, column] = principal_scores(X[:, members_of[k]].toarray(), rows)
    # Singleton columns first, then the component scores; reorder to the order of ids
    Z = sparse.hstack([X[:, [members_of[k][0] for k in single]], sparse.csc_matrix(scores)]).tocsc()
    return Z[:, np.argsort(np.r_[single, multi])].tocsr(), ids


def principal_scores(values, rows):
    """Scores on the first principal component of standardized columns, sign-aligned with their mean.

    Args:
        values: Samples × members dense array.
        rows: Fitting rows.

    Returns:
        One score per sample.
    """
    center = values[rows].mean(axis=0)
    scale = values[rows].std(axis=0)
    scale[scale == 0] = np.inf  # members constant on the fitting rows get weight 0
    standardized = (values - center) / scale
    weights = np.linalg.svd(standardized[rows], full_matrices=False)[2][0]
    scores = standardized @ weights
    if np.corrcoef(scores[rows], values[rows].mean(axis=1))[0, 1] < 0:
        scores = -scores
    return scores


def medoid(X, labels, rows):
    """The member with the highest mean |Spearman| to the other members on the fitting rows.

    For clusters above 200 members, both candidates and reference members are random
    samples of 200 (seed 42).

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        rows: Fitting rows.

    Returns:
        Z (the medoid's values), ids.
    """
    X = sparse.csc_matrix(X, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    ids, members_of = cluster_members(labels)
    chosen = np.empty(len(ids), dtype=np.int64)
    for k, members in enumerate(members_of):
        if len(members) <= 2:
            chosen[k] = members[0]
            continue
        sample = members if len(members) <= MAX_MEDOID_MEMBERS else rng.choice(members, MAX_MEDOID_MEMBERS, replace=False)
        # Spearman correlations among the sampled members, self-correlations excluded
        ranks = standardized_ranks(X[rows][:, sample].toarray())
        correlation = np.abs(ranks.T @ ranks) / len(rows)
        np.fill_diagonal(correlation, 0)
        chosen[k] = sample[np.argmax(correlation.sum(axis=1))]
    return X[:, chosen].tocsr(), ids


def cluster_members(labels):
    """Members of each cluster.

    Args:
        labels: Cluster label per feature.

    Returns:
        ids (sorted unique labels), list of member index arrays in the same order.
    """
    ids, column = np.unique(labels, return_inverse=True)
    order = np.argsort(column, kind="stable")
    return ids, np.split(order, np.cumsum(np.bincount(column))[:-1])


def standardized_ranks(values):
    """Column-wise average ranks, centered and scaled so that dot products / n are Spearman correlations.

    Args:
        values: Samples × columns dense array.

    Returns:
        Array of the same shape; constant columns are all zero.
    """
    ranks = stats.rankdata(values, axis=0)
    ranks -= ranks.mean(axis=0)
    scale = ranks.std(axis=0)
    scale[scale == 0] = np.inf
    return ranks / scale


AGGREGATIONS = dict(mean=mean, detected_fraction=detected_fraction, maximum=maximum,
                    first_component=first_component, medoid=medoid)
