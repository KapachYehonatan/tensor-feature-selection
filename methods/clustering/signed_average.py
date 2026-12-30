"""SAL (signed average linkage at r = 0.7), refitted after some genes changed, without clustering the unchanged part again (E29).

Two clusters merge only if the mean of sign(rho) rho^2 between them is at least r^2, so at least one of their pairs has rho >= r. Hence every cluster lies
inside one connected component ("group") of the graph that joins the pairs with rho >= r, and the clusters of a group do not depend on the other groups.
After a change only the groups that hold, held or now touch a changed gene are clustered again. The result is the partition of a full fit.

Sparse genes give many exactly equal distances, and rounding decides which of them merges first, so the clusters are not unique. average_levels
always ranks in single precision, so that ties fall the same way in every experiment from E29 on.
"""
from numba import njit
import numpy as np

from methods.clustering.agglomerative import average_levels

LEVEL, MARGIN = .7, 1e-5  # the groups are found in single precision; the margin can only join two groups, which changes no cluster
BLOCK = 2000  # genes whose correlations are computed at once


@njit(cache=True, nogil=True)
def centered_ranks(values):
    """Average ranks minus their mean, exact in single precision.

    Args:
        values: Genes × samples.

    Returns:
        Array of the same shape, float32.
    """
    n_genes, n = values.shape
    ranks = np.empty((n_genes, n), np.float32)
    for gene in range(n_genes):
        order, start = np.argsort(values[gene]), 0
        while start < n:
            end = start + 1
            while end < n and values[gene, order[end]] == values[gene, order[start]]:
                end += 1
            for position in range(start, end):
                ranks[gene, order[position]] = (start + end - n) / 2
            start = end
    return ranks


@njit(cache=True)
def root_of(parent, i):
    """Root of i in a union-find forest, halving the path on the way."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def join_pairs(rho, rows, columns, parent, level):
    """Join rows[i] and columns[j] in the forest for every rho[i, j] >= level."""
    for i in range(len(rows)):
        root = root_of(parent, rows[i])
        for j in range(len(columns)):
            if rho[i, j] >= level:
                other = root_of(parent, columns[j])
                if other != root:
                    parent[max(root, other)] = min(root, other)
                    root = min(root, other)


@njit(cache=True)
def all_roots(parent):
    """Root of every element."""
    return np.array([root_of(parent, i) for i in range(len(parent))])


def cluster_groups(ranks, scale, groups, wanted, clusters):
    """Average linkage inside some groups.

    Args:
        ranks: Genes × samples, centered ranks.
        scale: Their Euclidean norms.
        groups: Group 0..G-1 per gene.
        wanted: Boolean mask of the groups to cluster.
        clusters: Cluster per gene; the wanted groups get new numbers in place.
    """
    members = np.flatnonzero(wanted[groups])
    members = members[np.argsort(groups[members], kind="stable")]
    starts = np.flatnonzero(np.r_[True, np.diff(groups[members]) > 0, True]) if len(members) else np.zeros(1, dtype=int)
    sizes, following = np.diff(starts), clusters.max(initial=-1) + 1
    clusters[members] = following + np.arange(len(members))  # a gene alone is its own cluster
    # Pairs: one comparison
    first = members[starts[:-1][sizes == 2]]
    second = members[starts[:-1][sizes == 2] + 1]
    rho = np.einsum("ij,ij->i", ranks[first].astype(float), ranks[second].astype(float)) / (scale[first] * scale[second])
    joined = rho * np.abs(rho) >= LEVEL ** 2
    clusters[second[joined]] = clusters[first[joined]]
    # Larger groups; their numbers start at the number of their first member
    for start, size in zip(starts[:-1][sizes > 2], sizes[sizes > 2]):
        group = members[start:start + size]
        labels = average_levels(ranks[group].T, [LEVEL], signed=True)[:, 0]
        clusters[group] = following + start + labels - 1


def refit_clusters(ranks, changed=None, groups=None, clusters=None):
    """SAL clusters of one unit after some of its genes changed, or from scratch.

    Args:
        ranks: Genes × samples, centered ranks after the change.
        changed: Boolean mask of the changed genes (None: first fit).
        groups, clusters: Result of this function before the change (None: first fit).

    Returns:
        groups and clusters, both numbered 0.. without gaps.
    """
    n_genes = len(ranks)
    if changed is None:
        changed, groups, clusters = np.ones(n_genes, dtype=bool), np.zeros(n_genes, dtype=np.int64), np.zeros(n_genes, dtype=np.int64)
    scale = np.sqrt(np.einsum("ij,ij->i", ranks, ranks, dtype=float))
    unit = ranks / scale[:, None].astype(np.float32)
    hit = np.bincount(groups, changed) > 0
    # An untouched group stays connected; the other genes start alone
    parent = np.arange(n_genes)
    first = np.unique(groups, return_index=True)[1]
    parent[~hit[groups]] = first[groups[~hit[groups]]]
    # A group that held a changed gene can fall apart: join its other members again
    rest = np.flatnonzero(hit[groups] & ~changed)
    rest = rest[np.argsort(groups[rest], kind="stable")]
    for members in np.split(rest, np.flatnonzero(np.diff(groups[rest])) + 1):
        for start in range(0, len(members) if len(members) > 1 else 0, BLOCK):
            join_pairs(unit[members[start:start + BLOCK]] @ unit[members[start:]].T, members[start:start + BLOCK], members[start:], parent, LEVEL - MARGIN)
    # The changed genes against all genes
    moved, still = np.flatnonzero(changed), np.flatnonzero(~changed)
    of_still = unit[still]
    for start in range(0, len(moved), BLOCK):
        block = moved[start:start + BLOCK]
        join_pairs(unit[block] @ unit[moved[start:]].T, block, moved[start:], parent, LEVEL - MARGIN)
        if len(still):
            join_pairs(unit[block] @ of_still.T, block, still, parent, LEVEL - MARGIN)
    new_groups = np.unique(all_roots(parent), return_inverse=True)[1]
    new_clusters = clusters.copy()
    cluster_groups(ranks, scale, new_groups, np.bincount(new_groups, hit[groups]) > 0, new_clusters)
    return new_groups, np.unique(new_clusters, return_inverse=True)[1]
