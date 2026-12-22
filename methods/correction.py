"""Stage 4: multiple testing correction over a complete hypothesis family.

Every correction maps evidence for the tested features to a boolean discovery
mask. n_hypotheses is the family size; hypotheses that were not tested (e.g.
filtered out before testing) count as null evidence (p = 1, e = 0).
"""
from numba import njit
import numpy as np
from scipy import stats


def by(p, n_hypotheses=None, alpha=.10):
    """Benjamini-Yekutieli step-up (FDR control under arbitrary dependence).

    Args:
        p: P-values of the tested features.
        n_hypotheses: Family size; defaults to len(p).
        alpha: Target FDR level.

    Returns:
        Boolean discovery mask aligned with p.
    """
    p = np.asarray(p, dtype=float)
    if not len(p):
        return np.zeros(0, dtype=bool)
    # Untested hypotheses enter the family with p = 1
    n_untested = (len(p) if n_hypotheses is None else n_hypotheses) - len(p)
    q = stats.false_discovery_control(np.r_[p, np.ones(n_untested)], method="by")[:len(p)]
    return q <= alpha


def bh(p, n_hypotheses=None, alpha=.10):
    """Benjamini-Hochberg step-up (FDR control under independence or positive dependence, PRDS).

    Args:
        p: P-values of the tested features.
        n_hypotheses: Family size; defaults to len(p).
        alpha: Target FDR level.

    Returns:
        Boolean discovery mask aligned with p.
    """
    p = np.asarray(p, dtype=float)
    if not len(p):
        return np.zeros(0, dtype=bool)
    # Untested hypotheses enter the family with p = 1
    n_untested = (len(p) if n_hypotheses is None else n_hypotheses) - len(p)
    q = stats.false_discovery_control(np.r_[p, np.ones(n_untested)], method="bh")[:len(p)]
    return q <= alpha


def step_up(p, alpha=.10, method="bh"):
    """BH or BY discoveries over all of p, sorting only the p-values that can be rejected.

    BH rejects the k smallest p-values for the largest k with p_(k) <= alpha k / m (BY: alpha / H_m instead of
    alpha), so every rejected p-value is at most alpha (alpha / H_m).

    Args:
        p: P-values of the whole family.
        alpha: Target FDR level.
        method: "bh" or "by".

    Returns:
        Indices of the discoveries, in increasing order of p.
    """
    m = len(p)
    level = alpha / np.sum(1 / np.arange(1, m + 1)) if method == "by" else alpha
    candidates = np.flatnonzero(p <= level)
    candidates = candidates[np.argsort(p[candidates], kind="stable")]
    passing = np.flatnonzero(p[candidates] <= level * np.arange(1, len(candidates) + 1) / m)
    return candidates[:passing[-1] + 1] if len(passing) else candidates[:0]


# Grouped testing (E20b): every gene has one p-value and a grouping puts each gene in one cluster. simes and tree_bh
# visit the genes once, in increasing order of p, so seen[g] is the rank of the current gene in its cluster. Both also
# work one level up, with clusters in place of genes and bacteria in place of clusters (tree_bh_2_level).

@njit(cache=True)
def simes(p, order, groups, sizes):
    """Simes p-value of every cluster, min_r s p_(r) / r over the cluster's s sorted gene p-values.

    Args:
        p: P-value per gene.
        order: Genes in increasing order of p.
        groups: Cluster (0..m-1) per gene.
        sizes: Genes per cluster.

    Returns:
        P-value per cluster.
    """
    seen, combined = np.zeros(len(sizes), np.int64), np.ones(len(sizes))
    for gene in order:
        group = groups[gene]
        seen[group] += 1
        combined[group] = min(combined[group], sizes[group] * p[gene] / seen[group])
    return combined


@njit(cache=True)
def tree_bh(p, order, groups, sizes, selected, level):
    """One step down the tree of TreeBH (Bogomolov et al. 2021): BH inside every selected cluster. With one grouping,
    the step above is BH at q over the Simes p-values of the m clusters, and every level is q R / m with R of them
    selected.

    Args:
        p, order, groups, sizes: As in simes.
        selected: Boolean mask of the clusters selected one step above.
        level: BH level inside each cluster (array, one per cluster).

    Returns:
        Number of genes kept per cluster: its r smallest p-values, for the largest r with p_(r) <= level r / s.
    """
    seen, kept = np.zeros(len(sizes), np.int64), np.zeros(len(sizes), np.int64)
    for gene in order:
        group = groups[gene]
        seen[group] += 1
        if selected[group] and p[gene] <= level[group] * seen[group] / sizes[group]:
            kept[group] = seen[group]
    return kept


def tree_bh_2_level(p, order, groups, sizes, P, parents, n_children, alpha=.10):
    """TreeBH on the tree root -> bacterium -> cluster -> gene. A bacterium's p-value is Simes over the p-values of its
    clusters. BH runs over the bacteria, inside each selected bacterium and inside each selected cluster, each time at
    alpha times the selected shares of the steps above.

    Args:
        p, order, groups, sizes: As in simes.
        P: Simes p-value per cluster (output of simes).
        parents: Bacterium (0..B-1) per cluster.
        n_children: Clusters per bacterium.
        alpha: Target level of every step.

    Returns:
        Q (p-value per bacterium), the number of selected bacteria, the boolean mask of the selected clusters, and the
        number of genes kept per cluster.
    """
    cluster_order = np.argsort(P)
    Q = simes(P, cluster_order, parents, n_children)
    hits = step_up(Q, alpha)
    selected = np.zeros(len(Q), dtype=bool)
    selected[hits] = True
    # Inside the selected bacteria
    level = np.full(len(Q), alpha * len(hits) / len(Q))
    kept = tree_bh(P, cluster_order, parents, n_children, selected, level)
    # Inside the selected clusters: the bacterium's level times its share of selected clusters
    cluster_level = (level * kept / n_children)[parents]
    cluster_selected = selected[parents] & (P <= cluster_level)
    return Q, len(hits), cluster_selected, tree_bh(p, order, groups, sizes, cluster_selected, cluster_level)


def kept_gene_mask(order, groups, sizes, kept):
    """The genes behind the counts of tree_bh: the kept[c] smallest p-values of every cluster c (E23).

    Args:
        order, groups, sizes: As in simes. order may leave out genes that cannot be kept (p above the level).
        kept: Number of genes kept per cluster.

    Returns:
        Boolean mask over the genes.
    """
    by_cluster = order[np.argsort(groups[order], kind="stable")]  # cluster by cluster, each in increasing order of p
    listed = np.bincount(groups[order], minlength=len(sizes))
    rank = np.arange(len(order)) - np.repeat(np.cumsum(listed) - listed, listed)
    mask = np.zeros(len(groups), dtype=bool)
    mask[by_cluster] = rank < np.repeat(kept, listed)
    return mask


# Focused BH (E21): one discovery per cluster, represented by its lead gene, the one with the smallest p-value. A
# threshold t keeps the clusters whose lead p-value is at most t, so only the lead p-values matter.
@njit(cache=True)
def cluster_leads(p, groups, n_clusters):
    """Smallest gene p-value of every cluster.

    Args:
        p: P-value per gene.
        groups: Cluster (0..n_clusters-1) per gene.
        n_clusters: Number of clusters.

    Returns:
        Lead p-value per cluster.
    """
    leads = np.ones(n_clusters)
    for gene in range(len(p)):
        leads[groups[gene]] = min(leads[groups[gene]], p[gene])
    return leads


def focused_bh(leads, n_genes, alpha=.10):
    """Focused BH (Katsevich, Sabatti & Bogomolov 2023) with the filter "one gene per cluster": the largest t with
    n_genes t / (clusters with a gene at p <= t) <= alpha. With single-gene clusters it is BH.

    Args:
        leads: Lead p-value per cluster (output of cluster_leads).
        n_genes: Number of tested genes.
        alpha: Target FDR level.

    Returns:
        Threshold t = alpha C / n_genes for the C kept clusters, those with a lead p-value at most t (no further lead
        lies below it, or C would be larger). -1 if there are none.
    """
    candidates = np.sort(leads[leads <= alpha])
    passing = np.flatnonzero(candidates <= alpha * np.arange(1, len(candidates) + 1) / n_genes)
    return alpha * (passing[-1] + 1) / n_genes if len(passing) else -1.


def focused_bh_permutation(hits, expected, edges, alpha=.10):
    """Permutation Focused BH: as focused_bh, with the expected number of false clusters at t estimated by the mean
    number of clusters hit under shuffled labels. The thresholds are limited to a grid.

    Args:
        hits: Label vectors × thresholds, the clusters with a gene at p <= t.
        expected: Mean hits over the shuffled labels, per threshold (or one row per label vector).
        edges: The increasing thresholds t.
        alpha: Target FDR level.

    Returns:
        Threshold t per label vector, -1 if it has no discovery.
    """
    passing = (hits > 0) & (expected <= alpha * hits)
    last = passing.shape[1] - 1 - np.argmax(passing[:, ::-1], axis=1)
    return np.where(passing.any(axis=1), edges[last], -1.)


def ebh(log_e, n_hypotheses=None, alpha=.10):
    """e-BH: reject the k largest e-values, with k the largest i such that e_(i) >= n / (alpha i).

    Ties never straddle the cutoff (if e_(k+1) = e_(k), rank k+1 passes too), so
    the discovery set does not depend on tie-breaking.

    Args:
        log_e: Log e-values of the tested features.
        n_hypotheses: Family size; defaults to len(log_e).
        alpha: Target FDR level.

    Returns:
        Boolean discovery mask aligned with log_e.
    """
    log_e = np.asarray(log_e, dtype=float)
    n_hypotheses = len(log_e) if n_hypotheses is None else n_hypotheses
    # Largest rank k whose k-th largest e-value reaches n / (alpha k)
    sorted_log_e = np.sort(log_e)[::-1]
    ranks = np.arange(1, len(log_e) + 1)
    passing = np.flatnonzero(sorted_log_e + np.log(ranks) >= np.log(n_hypotheses / alpha))
    if not len(passing):
        return np.zeros(len(log_e), dtype=bool)
    return log_e >= sorted_log_e[passing[-1]]


# Baselines of E25 that need no clustering

def bh_within(p, groups, alpha=.10):
    """BH run separately inside every group (species), each time at alpha.

    Args:
        p: P-value per gene.
        groups: Group 0..G-1 per gene.
        alpha: Target FDR level inside a group.

    Returns:
        Boolean mask over the genes.
    """
    found = np.zeros(len(p), dtype=bool)
    order = np.argsort(groups, kind="stable")
    for members in np.split(order, np.cumsum(np.bincount(groups))[:-1]):
        found[members[step_up(p[members], alpha)]] = True
    return found


def bh_min_share(p, groups, min_share=.10, alpha=.10):
    """BH, keeping only the groups (species) with discoveries in at least min_share of their genes. No guarantee.

    Args:
        p, groups, alpha: As in bh_within, with BH over all genes together.
        min_share: Smallest share of a group's genes that BH must report.

    Returns:
        Boolean mask over the genes.
    """
    found = np.zeros(len(p), dtype=bool)
    found[step_up(p, alpha)] = True
    share = np.bincount(groups[found], minlength=groups.max() + 1) / np.bincount(groups)
    return found & (share >= min_share)[groups]


def p_filter(p, layers, alpha=.10):
    """The p-filter (Barber & Ramdas 2017, Algorithm 1): FDR control for the genes and for every partition of them at
    once. A gene is reported if the Simes p-value of its group is at most the layer's threshold in every layer. The
    thresholds are the largest with (groups of the layer) x (threshold) <= alpha x (its reported groups).

    Args:
        p: P-value per gene.
        layers: List of partitions, each a group 0..G-1 per gene. Single genes are a partition too.
        alpha: Target FDR level of every layer.

    Returns:
        Boolean mask over the genes.
    """
    order = np.flatnonzero(p <= alpha)  # a gene above alpha cannot give its group a Simes p-value of at most alpha
    order = order[np.argsort(p[order])]
    combined = [simes(p, order, groups, np.bincount(groups)) for groups in layers]
    thresholds = np.full(len(layers), float(alpha))
    while True:
        previous = thresholds.copy()
        for m, groups in enumerate(layers):
            others = np.ones(len(p), dtype=bool)
            for k, other in enumerate(layers):
                if k != m:
                    others &= (combined[k] <= thresholds[k])[other]
            # Only a group with a gene that passes the other layers can be reported
            eligible = np.unique(groups[others])
            candidates = np.sort(combined[m][eligible])
            candidates = candidates[candidates <= thresholds[m]]
            passing = np.flatnonzero(len(combined[m]) * candidates <= alpha * np.arange(1, len(candidates) + 1))
            n_groups = passing[-1] + 1 if len(passing) else 0
            thresholds[m] = min(thresholds[m], alpha * n_groups / len(combined[m]))
        if np.array_equal(thresholds, previous):
            break
    found = np.ones(len(p), dtype=bool)
    for simes_p, groups, threshold in zip(combined, layers, thresholds):
        found &= (simes_p <= threshold)[groups]
    return found if thresholds.min() > 0 else np.zeros(len(p), dtype=bool)
