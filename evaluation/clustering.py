"""Stage 1 evaluation: label-free metrics of a partition and of its aggregated features.

M1 compression, M2 captured dependence, M3 residual redundancy, M4 representativeness,
M5 taxonomic coherence, M6 GO coherence. M5 and M6 are compared with a random
partition of the same features with the same cluster sizes.
"""
import numpy as np
from scipy import sparse

from methods.clustering.aggregation import cluster_members, standardized_ranks

SEED = 42
TAXONOMY_RANKS = ("species", "genus", "family", "order", "class", "phylum")


def cluster_summary(labels, info):
    """M1: size and shape of a partition.

    Args:
        labels: Cluster label per feature.
        info: Diagnostics returned by the clustering (scalars are kept).

    Returns:
        Dict with feature and cluster counts, compression, singleton fraction, size quantiles
        and the scalar diagnostics.
    """
    sizes = np.unique(labels, return_counts=True)[1]
    quantiles = np.percentile(sizes, [50, 90, 99])
    scalars = {key: value for key, value in info.items() if np.isscalar(value)}
    return dict(n_features=len(labels), n_clusters=len(sizes), compression=len(sizes) / len(labels),
                singleton_fraction=float(np.mean(sizes == 1)), size_median=quantiles[0], size_q90=quantiles[1],
                size_q99=quantiles[2], size_max=int(sizes.max()), **scalars)


def captured_dependence(labels, graph, threshold):
    """M2: share of the strong-dependence edges (|phi| >= threshold) that fall inside a cluster.

    Args:
        labels: Cluster label per feature.
        graph: (i, j, phi) exact phi edges.
        threshold: Minimum |phi| of the edges counted.

    Returns:
        Captured share (NaN if there is no such edge).
    """
    i, j, phi = graph
    strong = np.abs(phi) >= np.float32(threshold)
    if not strong.any():
        return np.nan
    return float(np.mean(labels[i[strong]] == labels[j[strong]]))


def residual_redundancy(Z, n_draws=1000, block=10_000):
    """M3: for sampled cluster features, the largest |Spearman| with any other cluster feature.

    Args:
        Z: Samples × clusters matrix.
        n_draws: Number of sampled clusters (seed 42).
        block: Columns per matrix product.

    Returns:
        Dict with the median of the maxima and the shares at or above 0.7 and 0.9.
    """
    Z = sparse.csc_matrix(Z)
    varies = np.flatnonzero(Z.max(axis=0).toarray().ravel() > Z.min(axis=0).toarray().ravel())
    n = Z.shape[0]
    if len(varies) < 2:
        return dict(redundancy_median=np.nan, redundancy_share_07=np.nan, redundancy_share_09=np.nan)
    drawn = np.random.default_rng(SEED).choice(len(varies), min(n_draws, len(varies)), replace=False)
    drawn_ranks = standardized_ranks(Z[:, varies[drawn]].toarray())
    largest = np.zeros(len(drawn))
    # Correlations of the drawn columns with every column, block by block
    for start in range(0, len(varies), block):
        columns = np.arange(start, min(start + block, len(varies)))
        correlation = np.abs(drawn_ranks.T @ standardized_ranks(Z[:, varies[columns]].toarray())) / n
        correlation[drawn[:, None] == columns[None, :]] = 0  # exclude each drawn column itself
        largest = np.maximum(largest, correlation.max(axis=1))
    return dict(redundancy_median=float(np.median(largest)), redundancy_share_07=float(np.mean(largest >= .7)),
                redundancy_share_09=float(np.mean(largest >= .9)))


def representativeness(X, labels, Z, ids, max_members=2000):
    """M4: mean |Spearman| between each member of a non-singleton cluster and its cluster feature.

    Clusters above max_members are represented by a random sample of members (seed 42),
    weighted by the full cluster size.

    Args:
        X: Samples × features matrix.
        labels: Cluster label per feature.
        Z: Samples × clusters matrix (columns in the order of ids).
        ids: Cluster label of each Z column.
        max_members: Largest number of members scored per cluster.

    Returns:
        Dict with the member-weighted mean and the share of members at or above 0.5.
    """
    X, Z = sparse.csc_matrix(X), sparse.csc_matrix(Z)
    rng = np.random.default_rng(SEED)
    cluster_ids, members_of = cluster_members(labels)
    column_of = dict(zip(ids, range(len(ids))))
    total, above, weight = 0., 0., 0
    for cluster, members in zip(cluster_ids, members_of):
        if len(members) == 1 or cluster not in column_of:
            continue
        scored = members if len(members) <= max_members else rng.choice(members, max_members, replace=False)
        # Spearman correlation of every scored member with the cluster feature
        feature = standardized_ranks(Z[:, [column_of[cluster]]].toarray())
        correlation = np.abs(standardized_ranks(X[:, scored].toarray()).T @ feature).ravel() / X.shape[0]
        total += correlation.mean() * len(members)
        above += np.mean(correlation >= .5) * len(members)
        weight += len(members)
    if not weight:
        return dict(representativeness=np.nan, representative_share_05=np.nan)
    return dict(representativeness=total / weight, representative_share_05=above / weight)


def taxonomic_coherence(labels, taxonomy):
    """M5: share of non-singleton-cluster members whose cluster is pure at each rank or a finer one.

    Args:
        labels: Cluster label per feature.
        taxonomy: features × 6 taxon codes (species ... phylum), -1 if unknown.

    Returns:
        Dict T_<rank> for the 6 ranks (cumulative from species to phylum).
    """
    _, members_of = cluster_members(labels)
    multi = [members for members in members_of if len(members) > 1]
    if not multi:
        return {f"taxonomy_{rank}": np.nan for rank in TAXONOMY_RANKS}
    sizes = np.array([len(members) for members in multi])
    pure_so_far = np.zeros(len(multi), dtype=bool)
    result = {}
    for rank, name in enumerate(TAXONOMY_RANKS):
        # Unknown taxa never match anything: give each feature its own negative code
        codes = np.where(taxonomy[:, rank] >= 0, taxonomy[:, rank], -1 - np.arange(len(taxonomy)))
        pure = np.array([codes[members].min() == codes[members].max() for members in multi])
        pure_so_far |= pure
        result[f"taxonomy_{name}"] = float(sizes[pure_so_far].sum() / sizes.sum())
    return result


def go_coherence(labels, gene, go, max_pairs=50):
    """M6: mean GO Jaccard similarity of sampled member pairs with different, annotated genes.

    Args:
        labels: Cluster label per feature.
        gene: Gene index per feature (rows of go).
        go: genes × GO terms boolean sparse matrix.
        max_pairs: Largest number of sampled pairs per cluster (seed 42).

    Returns:
        Dict with the GO coherence, the share of pairs sharing a term, and the coverage
        (share of non-singleton clusters, and of their features, with at least one pair).
    """
    rng = np.random.default_rng(SEED)
    annotated = np.asarray(go.getnnz(axis=1) > 0)
    _, members_of = cluster_members(labels)
    first, second, owner = [], [], []
    n_multi, n_multi_features, covered_features = 0, 0, 0
    for members in members_of:
        if len(members) < 2:
            continue
        n_multi += 1
        n_multi_features += len(members)
        # Candidate pairs: annotated members, then keep pairs of different genes
        candidates = members[annotated[gene[members]]]
        if len(np.unique(gene[candidates])) < 2:
            continue
        a = rng.choice(candidates, 4 * max_pairs)
        b = rng.choice(candidates, 4 * max_pairs)
        different = gene[a] != gene[b]
        a, b = a[different][:max_pairs], b[different][:max_pairs]
        if not len(a):
            continue
        first.append(gene[a])
        second.append(gene[b])
        owner.append(np.full(len(a), len(owner)))
        covered_features += len(members)
    if not first:
        return dict(go_coherence=np.nan, go_share_any=np.nan, go_cluster_coverage=0., go_feature_coverage=0.)
    first, second, owner = np.concatenate(first), np.concatenate(second), np.concatenate(owner)
    # Jaccard of the two term sets, for all pairs at once
    shared = np.asarray(go[first].multiply(go[second]).sum(axis=1)).ravel()
    union = go.getnnz(axis=1)[first] + go.getnnz(axis=1)[second] - shared
    jaccard = shared / union
    per_cluster = np.bincount(owner, jaccard) / np.bincount(owner)
    return dict(go_coherence=float(per_cluster.mean()), go_share_any=float(np.mean(shared > 0)),
                go_cluster_coverage=len(per_cluster) / n_multi, go_feature_coverage=covered_features / n_multi_features)


def random_partition(labels):
    """Random partition of the same features with the same cluster sizes (seed 42).

    Args:
        labels: Cluster label per feature.

    Returns:
        Permuted labels.
    """
    return np.random.default_rng(SEED).permutation(labels)
