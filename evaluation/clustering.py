"""Stage 1 evaluation: label-free metrics of a partition and of its aggregated features.

Five metrics: compression, redundancy reduction (the share of the raw features' excess
redundancy λ - 1 that clustering removes; λ is the mean (n - 1) rho^2 over pairs, 1 = chance), fidelity (mean rho^2 of every feature with its own cluster feature), genus
purity and GO lift (GO coherence against random feature pairs). Spearman correlations
rho are dot products of standardized ranks divided by the number of samples.
Definitions: docs/stages/1_clustering.md.
"""
import numpy as np

from methods.clustering.aggregation import cluster_members

SEED = 42


def cluster_summary(labels, info):
    """Size and shape of a partition (for the main pipeline's clustering table).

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


def inflation(ranks):
    """Redundancy λ: mean (n - 1) rho^2 over all pairs of columns (1 = independent by chance).

    Exact through the n × n Gram matrix G = R R': the sum of rho^2 over all ordered pairs,
    self-pairs included, is ||G||_F^2 / n^2, and each self-pair adds exactly 1.

    Args:
        ranks: Samples × cluster features standardized ranks (constant columns removed).

    Returns:
        λ (NaN with fewer than two columns).
    """
    n, m = ranks.shape
    if m < 2:
        return np.nan
    gram = ranks @ ranks.T
    pair_sum = (np.sum(gram ** 2) / n ** 2 - m) / 2  # sum of rho^2 over pairs k < l
    return float(2 * (n - 1) * pair_sum / (m * (m - 1)))


def redundancy_reduction(cluster_lambda, raw_lambda):
    """Share of the raw features' excess redundancy that the cluster features remove.

    1 = cluster features at chance level, 0 = no reduction, < 0 = more redundant than the raw
    features. The n - 1 scale of λ cancels, so values compare across datasets.

    Args:
        cluster_lambda: λ of the cluster features.
        raw_lambda: λ of the raw features of the same dataset (Identity).

    Returns:
        1 - (cluster_lambda - 1) / (raw_lambda - 1).
    """
    return 1 - (cluster_lambda - 1) / (raw_lambda - 1)


def fidelity(member_ranks, labels, ranks, ids):
    """Mean rho^2 of every feature with its own cluster feature, singletons included.

    A feature whose cluster feature was dropped (constant) counts as 0: nothing represents it.

    Args:
        member_ranks: Samples × features standardized ranks of the raw features.
        labels: Cluster label per feature.
        ranks: Samples × cluster features standardized ranks.
        ids: Cluster label of each column of ranks.

    Returns:
        Mean over all features.
    """
    n = member_ranks.shape[0]
    cluster_ids, column = np.unique(labels, return_inverse=True)
    position = np.full(len(cluster_ids), -1)
    position[np.searchsorted(cluster_ids, ids)] = np.arange(len(ids))
    represented = np.flatnonzero(position[column] >= 0)
    # Correlation of each feature with its cluster feature, a block of features at a time
    total, step = 0., 100_000
    for start in range(0, len(represented), step):
        block = represented[start:start + step]
        rho = np.einsum("ij,ij->j", member_ranks[:, block], ranks[:, position[column[block]]]) / n
        total += np.sum(rho ** 2)
    return total / len(labels)


def genus_purity(labels, bacterium, genus):
    """Share of non-singleton-cluster members whose cluster is one bacterium or one known genus.

    Args:
        labels: Cluster label per feature.
        bacterium: Bacterium index per feature.
        genus: Genus code per feature, -1 if unknown (never matches another bacterium).

    Returns:
        Member-weighted share of pure clusters (NaN if there is no non-singleton cluster).
    """
    # Unknown genera get their own code per bacterium, so they only match the same bacterium
    genus = np.where(genus >= 0, genus, -1 - bacterium)
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, labels[order][1:] != labels[order][:-1]])
    sizes = np.diff(np.r_[starts, len(labels)])
    pure = single_valued(bacterium[order], starts) | single_valued(genus[order], starts)
    multi = sizes > 1
    return float(sizes[multi & pure].sum() / sizes[multi].sum()) if multi.any() else np.nan


def single_valued(codes, starts):
    """Whether every cluster holds a single code.

    Args:
        codes: Code per feature, features sorted by cluster.
        starts: Position of each cluster's first feature in that order.

    Returns:
        Boolean per cluster.
    """
    return np.minimum.reduceat(codes, starts) == np.maximum.reduceat(codes, starts)


def jaccard(go, first, second):
    """GO Jaccard similarity of gene pairs.

    Args:
        go: genes × GO terms boolean sparse matrix.
        first, second: Gene indices of the pairs (both annotated).

    Returns:
        Jaccard similarity per pair.
    """
    shared = np.asarray(go[first].multiply(go[second]).sum(axis=1)).ravel()
    union = go.getnnz(axis=1)[first] + go.getnnz(axis=1)[second] - shared
    return shared / union


def go_coherence(labels, gene, go, max_pairs=200):
    """Mean GO Jaccard similarity of sampled member pairs with different, annotated genes.

    Args:
        labels: Cluster label per feature.
        gene: Gene index per feature (rows of go).
        go: genes × GO terms boolean sparse matrix.
        max_pairs: Largest number of sampled pairs per cluster (seed 42). Most clusters have
            fewer possible pairs, so the estimate is close to exact.

    Returns:
        Coherence (mean over clusters with a scored pair, NaN if none), and the share of
        non-singleton-cluster features in clusters with a scored pair.
    """
    rng = np.random.default_rng(SEED)
    annotated = np.asarray(go.getnnz(axis=1) > 0)
    _, members_of = cluster_members(labels)
    first, second, owner = [], [], []
    n_multi_features, covered_features = 0, 0
    for members in members_of:
        if len(members) < 2:
            continue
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
        return np.nan, 0.
    owner = np.concatenate(owner)
    per_cluster = np.bincount(owner, jaccard(go, np.concatenate(first), np.concatenate(second))) / np.bincount(owner)
    return float(per_cluster.mean()), covered_features / n_multi_features


def go_null(gene, go, n_pairs=1_000_000):
    """Mean GO Jaccard similarity of random feature pairs with different, annotated genes (seed 42).

    This is the expected coherence of a random partition: there a member pair is a random
    feature pair. Computed once per dataset, it is about 10 times less noisy than scoring
    one random partition.

    Args:
        gene: Gene index per feature (rows of go).
        go: genes × GO terms boolean sparse matrix.
        n_pairs: Number of sampled pairs.

    Returns:
        Null coherence (NaN if fewer than two different annotated genes).
    """
    rng = np.random.default_rng(SEED)
    annotated = np.flatnonzero(np.asarray(go.getnnz(axis=1) > 0)[gene])
    if len(np.unique(gene[annotated])) < 2:
        return np.nan
    # Draw twice the pairs, then keep pairs of different genes
    a, b = rng.choice(annotated, (2, 2 * n_pairs))
    different = gene[a] != gene[b]
    return float(jaccard(go, gene[a[different][:n_pairs]], gene[b[different][:n_pairs]]).mean())


def go_lift(labels, gene, go, null):
    """GO coherence of the partition divided by the null coherence of random feature pairs.

    Args:
        labels: Cluster label per feature.
        gene: Gene index per feature.
        go: genes × GO terms boolean sparse matrix.
        null: Null coherence of the dataset (see go_null).

    Returns:
        Lift (1 = random; NaN when no cluster has two different annotated genes or the
        null is not positive), and the GO feature coverage of the partition.
    """
    coherence, coverage = go_coherence(labels, gene, go)
    return (coherence / null if null > 0 else np.nan), coverage
