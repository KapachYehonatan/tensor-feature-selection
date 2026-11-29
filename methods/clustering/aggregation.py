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


def medoid(X, labels, rows, block=50_000_000):
    """The member with the highest total |Spearman| to the other members on the fitting rows (exact).

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        rows: Fitting rows.
        block: Largest number of correlations held in memory at once.

    Returns:
        Z (the medoid's values), ids.
    """
    X = sparse.csc_matrix(X, dtype=np.float64)
    X_rows = X[rows]
    ids, members_of = cluster_members(labels)
    chosen = np.array([members[0] for members in members_of])
    for k, members in enumerate(members_of):
        if len(members) <= 2:
            continue  # with two members both are equally central
        ranks = standardized_ranks(X_rows[:, members].toarray())
        # Total |Spearman| of each member to all members, a block of members at a time
        total = np.empty(len(members))
        step = max(1, block // len(members))
        for start in range(0, len(members), step):
            total[start:start + step] = np.abs(ranks[:, start:start + step].T @ ranks).sum(axis=1)
        chosen[k] = members[np.argmax(total)]  # includes the self-correlation, 1 for every varying member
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


AGGREGATIONS = dict(mean=mean, detected_fraction=detected_fraction, medoid=medoid)
