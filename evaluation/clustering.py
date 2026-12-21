"""Stage 1 evaluation: label-free metrics of a partition and of its aggregated features.

Four metrics: compression, redundancy reduction (the share of the raw features' excess
redundancy λ - 1 that clustering removes; λ is the mean (n - 1) rho^2 over pairs, 1 = chance), fidelity (mean rho^2 of every
feature with its own cluster feature) and GO lift (mean simGIC of a feature to its cluster-mates against random feature pairs). Spearman correlations
rho are dot products of standardized ranks divided by the number of samples. cluster_similarity measures the similarity
within and between clusters from the genes themselves, without a cluster feature.
Definitions: docs/stages/1_clustering.md.
"""
import numpy as np
from scipy import sparse

from methods.clustering.aggregation import cluster_members, standardized_ranks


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


def feature_fidelity(member_ranks, labels, ranks, ids):
    """rho^2 of every feature with its own cluster feature, singletons included.

    A feature whose cluster feature was dropped (constant) gets 0: nothing represents it.

    Args:
        member_ranks: Samples × features standardized ranks of the raw features.
        labels: Cluster label per feature.
        ranks: Samples × cluster features standardized ranks.
        ids: Cluster label of each column of ranks.

    Returns:
        Array with one value per feature.
    """
    n = member_ranks.shape[0]
    cluster_ids, column = np.unique(labels, return_inverse=True)
    position = np.full(len(cluster_ids), -1)
    position[np.searchsorted(cluster_ids, ids)] = np.arange(len(ids))
    represented = np.flatnonzero(position[column] >= 0)
    values = np.zeros(len(labels))
    # Correlation of each feature with its cluster feature, a block of features at a time
    step = 100_000
    for start in range(0, len(represented), step):
        block = represented[start:start + step]
        values[block] = (np.einsum("ij,ij->j", member_ranks[:, block], ranks[:, position[column[block]]]) / n) ** 2
    return values


def fidelity(member_ranks, labels, ranks, ids):
    """Mean rho^2 of every feature with its own cluster feature (feature_fidelity averaged over all features).

    Args:
        member_ranks, labels, ranks, ids: As in feature_fidelity.

    Returns:
        Mean over all features.
    """
    return float(np.mean(feature_fidelity(member_ranks, labels, ranks, ids)))


def cluster_similarity(ranks, labels, chunk=50_000):
    """Similarity within and between clusters from the genes themselves, without a cluster feature. With c = 1 / (n - 1),
    the chance value of rho^2, and mean rho^2(A, B) over all pairs of a gene of A and a gene of B (self-pairs included):
        within: mean rho^2 of a gene with the genes of its own cluster, averaged over genes;
        adjusted RV(A, B) = (mean rho^2(A, B) - c) / sqrt((mean rho^2(A, A) - c) (mean rho^2(B, B) - c)) (Mayer et al.
        2011; 0 = chance), averaged over pairs of clusters.
    Exact through n × n matrices: a sum over all pairs of clusters is the squared norm of one weighted Gram matrix.

    Args:
        ranks: Samples × genes standardized ranks (no constant columns).
        labels: Cluster per gene (at least two clusters).
        chunk: Genes per matrix product.

    Returns:
        Dict with within, rv_adjusted (pairs weighted by |A| |B|: every pair of genes in different clusters counts
        equally) and rv_adjusted_unweighted (every pair of clusters counts equally).
    """
    n, d = ranks.shape
    chance = 1 / (n - 1)
    members = cluster_members(labels)[1]
    sizes = np.array([len(genes) for genes in members])
    self_similarity = np.ones(len(members))  # mean rho^2(A, A)
    for k in np.flatnonzero(sizes > 1):
        columns = ranks[:, members[k]]
        gram = columns.T @ columns if sizes[k] < n else columns @ columns.T  # the same norm, the smaller matrix
        self_similarity[k] = np.sum(gram ** 2) / (n * sizes[k]) ** 2
    cluster = np.empty(d, dtype=int)
    cluster[np.concatenate(members)] = np.repeat(np.arange(len(members)), sizes)

    out = dict(within=float(np.sum(sizes * self_similarity) / d))
    for name, weight in (("rv_adjusted", sizes.astype(float)), ("rv_adjusted_unweighted", np.ones(len(sizes)))):
        scale = weight / np.sqrt(self_similarity - chance)
        # Gram matrix of scale_A × (mean Gram matrix of A), summed over the clusters
        gene_scale = (scale / sizes)[cluster]
        gram = sum((ranks[:, i:i + chunk] * gene_scale[i:i + chunk]) @ ranks[:, i:i + chunk].T
                   for i in range(0, d, chunk)) / n
        # Over all pairs A != B: the squared norm without its A = B terms, minus chance
        total = (np.sum(gram ** 2) - np.sum(scale ** 2 * self_similarity)
                 - chance * (scale.sum() ** 2 - np.sum(scale ** 2)))
        out[name] = float(total / (weight.sum() ** 2 - np.sum(weight ** 2)))
    return out


def single_valued(codes, starts):
    """Whether every cluster holds a single code.

    Args:
        codes: Code per feature, features sorted by cluster.
        starts: Position of each cluster's first feature in that order.

    Returns:
        Boolean per cluster.
    """
    return np.minimum.reduceat(codes, starts) == np.maximum.reduceat(codes, starts)


def information_content(go):
    """Information content of every GO term: -ln of the share of annotated genes that carry it (Resnik).

    Args:
        go: genes × GO terms boolean sparse matrix (propagated).

    Returns:
        IC per term (0 for unused terms and for terms every annotated gene carries).
    """
    annotated = go.getnnz(axis=1) > 0
    share = np.asarray(go[annotated].sum(axis=0)).ravel() / max(annotated.sum(), 1)
    return -np.log(np.where(share > 0, share, 1.))


def simgic_weights(go):
    """IC-weighted GO matrix and each gene's total IC, the inputs of simgic.

    Args:
        go: genes × GO terms boolean sparse matrix (propagated).

    Returns:
        weighted (genes × terms, IC where a gene carries a term), total IC per gene (0 = unannotated).
    """
    weighted = sparse.csr_matrix(go.multiply(information_content(go)[None, :]))
    return weighted, np.asarray(weighted.sum(axis=1)).ravel()


def simgic(weighted, total, first, second):
    """simGIC of gene pairs (Pesquita et al. 2008): IC of the shared terms / IC of all their terms.

    Args:
        weighted, total: Output of simgic_weights.
        first, second: Gene indices of the pairs (both with total IC > 0).

    Returns:
        Similarity per pair, in [0, 1].
    """
    shared = np.asarray(weighted[first].minimum(weighted[second]).sum(axis=1)).ravel()
    return shared / (total[first] + total[second] - shared)


def go_null(gene, go, n_pairs=1_000_000):
    """Mean simGIC of random feature pairs with different, annotated genes (seed 42).

    This is the expected GO coherence of a random partition: there a feature's cluster-mate is a random
    feature.

    Args:
        gene: Gene index per feature (rows of go).
        go: genes × GO terms boolean sparse matrix (propagated).
        n_pairs: Number of sampled pairs.

    Returns:
        Null similarity (NaN if fewer than two different annotated genes).
    """
    rng = np.random.default_rng(SEED)
    weighted, total = simgic_weights(go)
    annotated = np.flatnonzero(total[gene] > 0)
    if len(np.unique(gene[annotated])) < 2:
        return np.nan
    # Draw twice the pairs, then keep pairs of different genes
    a, b = rng.choice(annotated, (2, 2 * n_pairs))
    different = gene[a] != gene[b]
    return float(simgic(weighted, total, gene[a[different][:n_pairs]], gene[b[different][:n_pairs]]).mean())


def go_lift(labels, gene, go, null, n_draws=1_000_000):
    """GO lift: the mean simGIC of a feature to its cluster-mates, over the features in scored clusters,
    divided by the null similarity of random feature pairs (feature weighting; seed 42).

    A cluster is scored if its annotated members have at least two different genes; a feature's valid
    cluster-mates are its annotated members with a different gene. Estimated from n_draws features drawn
    uniformly from the scored clusters, each with one valid cluster-mate drawn uniformly.

    Args:
        labels: Cluster label per feature.
        gene: Gene index per feature (rows of go).
        go: genes × GO terms boolean sparse matrix (propagated).
        null: Null similarity of the dataset (see go_null).
        n_draws: Number of sampled (feature, cluster-mate) pairs.

    Returns:
        Lift (1 = random; NaN when no cluster is scored or the null is not positive), and the GO coverage:
        the share of annotated features that lie in scored clusters.
    """
    rng = np.random.default_rng(SEED)
    weighted, total = simgic_weights(go)
    annotated = np.flatnonzero(total[gene] > 0)
    # Annotated features grouped by cluster
    _, cluster_of = np.unique(labels[annotated], return_inverse=True)
    order = np.argsort(cluster_of, kind="stable")
    members, cluster_of = annotated[order], cluster_of[order]
    starts = np.flatnonzero(np.r_[True, np.diff(cluster_of) > 0])
    sizes = np.diff(np.r_[starts, len(members)])
    scored = np.repeat(~single_valued(gene[members], starts), sizes)
    coverage = scored.mean() if len(scored) else 0.
    if not scored.any() or not null > 0:
        return np.nan, coverage
    # Features drawn uniformly from the scored clusters; cluster-mates by rejection of the same gene
    positions = rng.choice(np.flatnonzero(scored), n_draws)
    first, cluster = members[positions], cluster_of[positions]
    partner = np.empty(n_draws, dtype=np.int64)
    pending = np.arange(n_draws)
    for _ in range(50):
        candidate = members[starts[cluster[pending]] + rng.integers(0, sizes[cluster[pending]])]
        valid = gene[candidate] != gene[first[pending]]
        partner[pending[valid]] = candidate[valid]
        pending = pending[~valid]
        if not len(pending):
            break
    for draw in pending:  # rare: the feature's gene fills almost all of its cluster
        block = members[starts[cluster[draw]]:starts[cluster[draw]] + sizes[cluster[draw]]]
        partner[draw] = rng.choice(block[gene[block] != gene[first[draw]]])
    similarity = simgic(weighted, total, gene[first], gene[partner])
    return float(similarity.mean() / null), float(coverage)


def member_mean_correlation(X, labels):
    """Spearman correlation of every member of a cluster (of at least two members) with the cluster's mean column.

    The mean column is the mean aggregation of the raw values, the column the pipeline tests. A member with a
    negative correlation moves against its cluster's column, so the mean cancels its signal (E16).

    Args:
        X: Samples × features matrix (the fitting rows), sparse or dense.
        labels: Cluster label per feature.

    Returns:
        Correlation per feature (NaN for singletons).
    """
    X = sparse.csc_matrix(X, dtype=np.float64)
    n = X.shape[0]
    correlation = np.full(X.shape[1], np.nan)
    for members in cluster_members(labels)[1]:
        if len(members) < 2:
            continue
        values = X[:, members].toarray()
        member_ranks = standardized_ranks(values)
        mean_ranks = standardized_ranks(values.mean(axis=1, keepdims=True))[:, 0]
        correlation[members] = member_ranks.T @ mean_ranks / n
    return correlation
