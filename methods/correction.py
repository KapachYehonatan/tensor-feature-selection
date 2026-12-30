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


def tree_bh_2_level(p, order, groups, sizes, P, parents, n_children, alpha=.10, parent_groups=None):
    """TreeBH on the tree root -> bacterium -> cluster -> gene. A bacterium's p-value is Simes over the p-values of its
    clusters. BH runs over the bacteria, inside each selected bacterium and inside each selected cluster, each time at
    alpha times the selected shares of the steps above.

    Args:
        p, order, groups, sizes: As in simes.
        P: Simes p-value per cluster (output of simes).
        parents: Bacterium (0..B-1) per cluster.
        n_children: Clusters per bacterium.
        alpha: Target level of every step.
        parent_groups: Group (0..F-1) per bacterium (E28). If given, Focused BH replaces BH over the bacteria and keeps the
            best one of every group.

    Returns:
        Q (p-value per bacterium), the number of selected bacteria, the boolean mask of the selected clusters, and the
        number of genes kept per cluster.
    """
    cluster_order = np.argsort(P)
    Q = simes(P, cluster_order, parents, n_children)
    hits = step_up(Q, alpha) if parent_groups is None else one_per_group(Q, parent_groups, alpha)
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


# Groups that overlap (E28): genes[i] and parents[i] are the gene and the parent (pathway) of copy i. A gene has one copy in each of its
# parents, and every gene has at least one. With one parent per gene the copies are the genes.

def one_per_group(P, parent_groups, alpha=.10):
    """Focused BH over the parents, keeping the best parent of every group. With one parent per group it is BH.

    Args:
        P: P-value per parent.
        parent_groups: Group (0..F-1) per parent, fixed without the labels.
        alpha: Target FDR level.

    Returns:
        Indices of the kept parents.
    """
    threshold = focused_bh(cluster_leads(P, parent_groups, parent_groups.max() + 1), len(P), alpha)
    order = np.argsort(P, kind="stable")
    best = order[np.unique(parent_groups[order], return_index=True)[1]]
    return best[P[best] <= threshold]


def tree_bh_overlapping(p, genes, parents, clusters=None, parent_groups=None, alpha=.10):
    """TreeBH on the tree of copies: parent -> copy, or parent -> cluster -> copy. With parent_groups, Focused BH selects the parents.

    Args:
        p: P-value per gene.
        genes, parents: Gene and parent (0..m-1) per copy.
        clusters: Cluster (0..n_clusters-1) per copy, each inside one parent (None: no clusters).
        parent_groups: Group per parent, as in one_per_group (None: BH over the parents).
        alpha: Target level of every step.

    Returns:
        Boolean masks of the reported genes (those with a kept copy) and of the kept parents.
    """
    copies = p[genes]
    order = np.flatnonzero(copies <= alpha)  # other copies can neither be kept nor give a group a Simes p-value of at most alpha
    order = order[np.argsort(copies[order], kind="stable")]
    groups = parents if clusters is None else clusters
    sizes = np.bincount(groups)
    P = simes(copies, order, groups, sizes)
    if clusters is None:
        hits = step_up(P, alpha) if parent_groups is None else one_per_group(P, parent_groups, alpha)
        selected = np.zeros(len(P), dtype=bool)
        selected[hits] = True
        kept = tree_bh(copies, order, groups, sizes, selected, np.full(len(P), alpha * len(hits) / len(P)))
    else:
        parent_of = np.empty(len(sizes), dtype=np.int64)
        parent_of[clusters] = parents
        kept = tree_bh_2_level(copies, order, groups, sizes, P, parent_of, np.bincount(parent_of), alpha, parent_groups)[-1]
    kept_copies = kept_gene_mask(order, groups, sizes, kept)
    return np.bincount(genes, kept_copies) > 0, np.bincount(parents, kept_copies) > 0


@njit(cache=True)
def simes_partial_conjunction(p, order, groups, sizes, needed):
    """Partial conjunction p-value of every group (Benjamini and Heller 2008, with Simes): small if at least r of its n hypotheses are false. It is Simes
    over the n - r + 1 largest p-values, min_(k >= r) (n - r + 1) p_(k) / (k - r + 1).

    Args:
        p, order, groups, sizes: As in simes.
        needed: r per group, 1..n.

    Returns:
        P-value per group.
    """
    seen, combined = np.zeros(len(sizes), np.int64), np.ones(len(sizes))
    for i in order:
        group = groups[i]
        seen[group] += 1
        place = seen[group] - needed[group] + 1
        if place > 0:
            combined[group] = min(combined[group], (sizes[group] - needed[group] + 1) * p[i] / place)
    return combined


def cauchy_combination(p, groups, sizes, truncation=.01):
    """Truncated Cauchy combination p-value of every group (Liu and Xie 2020; Fang et al. 2023). The exact test gives p-values of 1, which are minus infinity
    on the Cauchy scale, so p-values above 1 - d count as 1 - d. d = min(truncation, 1/n) (the 1/n is ours) keeps the standard Cauchy law close enough: with a
    fixed d the test becomes too liberal in large groups.

    Args:
        p, groups, sizes: As in simes.
        truncation: Largest d.

    Returns:
        P-value per group; a group of one keeps its p-value.
    """
    capped = np.minimum(p, 1 - np.minimum(truncation, 1 / sizes)[groups])
    mean = np.bincount(groups, 1 / np.tan(np.pi * capped), minlength=len(sizes)) / sizes  # 1 / tan(pi p) = tan(pi (1/2 - p)), exact for tiny p
    combined = np.where(mean > 0, np.arctan(1 / np.where(mean > 0, mean, 1)) / np.pi, .5 - np.arctan(mean) / np.pi)
    alone = sizes[groups] == 1
    combined[groups[alone]] = p[alone]
    return combined


def unit_p_values(p, units, clusters=None, adjusted=False, combination="simes", share=.10):
    """P-value of every unit (E29): Simes over its genes, or Simes over the Simes p-values of its clusters. TreeBH reports a unit if and only if BH selects
    this p-value: a unit with p-value at most a has a cluster and a gene that pass at level a (likewise with adjusted, and BY in every step). With another
    combination the unit is reported by BH over its p-value, and nothing is claimed about the genes inside.

    Args:
        p: P-value per copy of a gene.
        units: Unit (0..m-1) per copy.
        clusters: Cluster (0..c-1) per copy, each inside one unit (None: no clusters).
        adjusted: Multiply every Simes p-value of n p-values by 1 + 1/2 + ... + 1/n, which makes it valid under any dependence (BY).
        combination: "simes"; "cct", the Cauchy combination in every step; or "pc", Simes inside the clusters and a partial conjunction over what is
            combined into the unit: at least a share of its genes (with clusters: of its clusters) is associated.
        share: The share of "pc"; r is n times the share, rounded up.

    Returns:
        P-value per unit.
    """
    def combine(values, groups, last=True):
        """Combined p-value of every group; last: the step that gives the unit's p-value."""
        sizes = np.bincount(groups)
        if combination == "cct":
            return cauchy_combination(values, groups, sizes)
        if combination == "pc" and last:
            return simes_partial_conjunction(values, np.argsort(values), groups, sizes, np.ceil(share * sizes - 1e-9).astype(np.int64))
        combined = simes(values, np.argsort(values), groups, sizes)
        return np.minimum(1, combined * np.cumsum(1 / np.arange(1, sizes.max() + 1))[sizes - 1]) if adjusted else combined
    if clusters is None:
        return combine(p, units)
    unit_of = np.empty(clusters.max() + 1, dtype=np.int64)
    unit_of[clusters] = units
    return combine(combine(p, clusters, last=False), unit_of)


def dagger(p, genes, parents, alpha=.10):
    """DAGGER (Ramdas, Chen, Wainwright & Jordan, arXiv 1709.10250) on two layers, parents with Simes p-values and genes: one FDR over
    both. A gene is tested only if all its parents are rejected.

    Args:
        p, genes, parents, alpha: As in tree_bh_overlapping.

    Returns:
        Boolean masks of the rejected genes and of the rejected parents.
    """
    n_genes, sizes, n_parents = len(p), np.bincount(parents), np.bincount(genes)
    leaves = np.bincount(parents, 1 / n_parents[genes])  # effective number of genes: each gene is shared equally by its parents
    level = lambda r: alpha * leaves / n_genes * (leaves + r) / (leaves + 1)
    copies = p[genes]
    order = np.flatnonzero(copies <= level(len(sizes)).max())  # no parent is rejected above this level
    P = simes(copies, order[np.argsort(copies[order], kind="stable")], parents, sizes)
    # Generalised step-up: the largest r with at least r p-values at or below level(r)
    r, rejected = len(P), P <= level(len(P))
    while rejected.sum() < r:
        r = rejected.sum()
        rejected = P <= level(r)
    rejected &= r > 0
    # The genes whose parents are all rejected
    is_open = np.bincount(genes, rejected[parents]) == n_parents
    candidates = np.sort(p[is_open])
    passing = np.flatnonzero(candidates <= alpha * (np.arange(1, len(candidates) + 1) + rejected.sum()) / n_genes)
    return is_open & (p <= (candidates[passing[-1]] if len(passing) else -1)), rejected


def bh_min_share_overlapping(p, genes, parents, min_share=.10, alpha=.10):
    """bh_min_share for groups that overlap: BH over the genes, then the parents with discoveries in at least min_share of their genes.

    Args:
        p, genes, parents, alpha: As in tree_bh_overlapping.
        min_share: Smallest share of a parent's genes that BH must report.

    Returns:
        Boolean masks of the reported genes (those in a kept parent) and of the kept parents.
    """
    found = np.zeros(len(p), dtype=bool)
    found[step_up(p, alpha)] = True
    hits = np.bincount(parents, found[genes])
    kept = (hits > 0) & (hits / np.bincount(parents) >= min_share)
    return found & (np.bincount(genes, kept[parents]) > 0), kept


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


# Two questions per species (E26). The functions below take the genes sorted by species, then by p; starts holds the first position of
# every species, then the number of genes.

@njit(cache=True)
def cluster_bh(p, clusters, starts, level):
    """BH inside every species with the discoveries counted in clusters: a species of n genes reports its genes up to the
    largest p with n p <= level U(p), where U(p) counts its clusters with a gene at or below p. With single-gene clusters it is BH.

    Args:
        p, clusters: P-value and cluster per gene (sorted, see above).
        starts: Bounds of the species.
        level: Level per species.

    Returns:
        Per species: the cut-off (-1 if nothing is reported), the clusters reported, and the smallest level at which it reports
        a gene, min n p / U(p) (with single-gene clusters its Simes p-value).
    """
    n_species = len(starts) - 1
    cutoff, reported, smallest = np.full(n_species, -1.), np.zeros(n_species, np.int64), np.full(n_species, np.inf)
    seen = np.zeros(clusters.max() + 1, np.bool_)
    for i in range(n_species):
        n_genes, n_seen = starts[i + 1] - starts[i], 0
        for j in range(starts[i], starts[i + 1]):
            if not seen[clusters[j]]:
                seen[clusters[j]] = True
                n_seen += 1
            needed = n_genes * p[j] / n_seen
            smallest[i] = min(smallest[i], needed)
            if needed <= level[i]:
                cutoff[i], reported[i] = p[j], n_seen
    return cutoff, reported, smallest


def null_share(p, starts, above=.05):
    """Estimated share of null genes per species (Storey, lambda = above): its genes with p > above, over the number expected if all were null.

    Args:
        p, starts: As in cluster_bh.
        above: Genes with a larger p-value count as null.

    Returns:
        Share per species, at most 1.
    """
    return np.minimum(1, (1 + np.add.reduceat(p > above, starts[:-1])) / (np.diff(starts) * (1 - above)))


def broad_evidence(p, clusters, starts, level, min_share=.10, null_above=.05):
    """Evidence that at least min_share of a species' genes are associated, and what the species reports if that is accepted.

    Args:
        p, clusters, starts: As in cluster_bh.
        level: Level of cluster_bh inside the species, divided by the estimated share of null genes (Storey, at null_above).
        min_share: Smallest share of associated genes to look for.
        null_above: Genes with a larger p-value count as null in the estimated share.

    Returns:
        Per species: the p-value (Simes over the ranks from min_share n on; 1 if no gene would be reported), the cut-off of the genes to
        report and the number of clusters they fall in.
    """
    sizes = np.diff(starts)
    n_genes, rank = np.repeat(sizes, sizes), np.arange(1, len(p) + 1) - np.repeat(starts[:-1], sizes)
    first = np.repeat(np.ceil(min_share * sizes - 1e-9), sizes)
    P = np.minimum.reduceat(np.where(rank >= first, n_genes * p / rank, np.inf), starts[:-1])
    cutoff, reported, _ = cluster_bh(p, clusters, starts, level / null_share(p, starts, null_above))
    return np.where(reported > 0, P, 1.), cutoff, reported


def shuffle_step_up(P, units, chance, n_shuffles, alpha=.10, largest=.05):
    """Step-up over the species with the false ones counted under shuffled labels (after Yekutieli & Benjamini 1999): report the r species
    with the smallest p-values for the largest r at which the mean over the shuffles of min(1, V / r) is at most alpha. V counts the
    species of a shuffle with a p-value at or below the r-th smallest. The same must hold with the clusters the species report.

    Args:
        P, units: P-value and number of clusters to report, per species.
        chance: The species with p <= largest under shuffled labels: arrays of the shuffle, the p-value and the clusters to report.
        n_shuffles: Number of shuffles behind chance.
        alpha: Target level.
        largest: No species with a larger p-value is reported.

    Returns:
        Boolean mask over the species.
    """
    selected = np.zeros(len(P), dtype=bool)
    order = np.argsort(P, kind="stable")
    order = order[P[order] <= largest]
    shuffle, chance_p, chance_units = chance
    enters = np.searchsorted(P[order], chance_p)  # the first r (from 0) whose threshold lets the chance species in
    counted = enters < len(order)
    passing = np.ones(len(order), dtype=bool)
    for weights, reported in ((np.ones(len(chance_p)), np.arange(1, len(order) + 1)), (chance_units, np.cumsum(units[order]))):
        false = np.zeros((n_shuffles, len(order)))
        np.add.at(false, (shuffle[counted], enters[counted]), weights[counted])
        passing &= np.minimum(1, false.cumsum(axis=1) / reported).mean(axis=0) <= alpha
    selected[order[:np.flatnonzero(passing).max(initial=-1) + 1]] = True
    return selected


def narrow_question(p, adjusted, species, clusters, taken, alpha, screen=.01):
    """Does a gene go beyond the shift of its species? TreeBH species → gene on the factor-adjusted p-values, with cluster_bh in place of
    Simes and BH: BH over the m species, then cluster_bh inside the R selected ones at level alpha R / m.

    Args:
        p: Mann-Whitney p-value per gene.
        adjusted: P-value of beyond_shift per gene (statistical_tests.py), from shuffled labels.
        species: Species 0..m-1 per gene.
        clusters: Cluster of similar genes per gene, inside one species, from the tested cohort itself.
        taken: Mask of the species that are left out (they are reported already); they stay in m.
        alpha: Target level.
        screen: Genes with a larger Mann-Whitney p-value are left out.

    Returns:
        Boolean mask over the genes.
    """
    adjusted = np.where(p <= screen, adjusted, 1.)
    order, starts = np.lexsort((adjusted, species)), np.r_[0, np.cumsum(np.bincount(species))]
    level = np.full(len(taken), alpha)
    P = np.where(taken, 1., cluster_bh(adjusted[order], clusters[order], starts, level)[2])
    selected = np.zeros(len(taken), dtype=bool)
    selected[step_up(P, alpha)] = True
    cutoff = cluster_bh(adjusted[order], clusters[order], starts, level * selected.mean())[0]
    return selected[species] & (adjusted <= cutoff[species])


def filter_and_narrow(p, adjusted, species, clusters, alpha=.10):
    """The 10% filter with a second look at the species it drops (E26, candidate 1): bh_min_share at 2 alpha / 3, then the narrow question at
    alpha / 3 in the species without a finding.

    Args:
        p, adjusted, species, clusters: As in narrow_question.
        alpha: Target level of the whole list.

    Returns:
        Boolean mask over the genes.
    """
    found = bh_min_share(p, species, .10, 2 * alpha / 3)
    taken = np.bincount(species, found) > 0
    return found | narrow_question(p, adjusted, species, clusters, taken, alpha / 3)


def two_question_tree(p, adjusted, species, clusters, chance, n_shuffles, alpha=.10):
    """TreeBH species → gene with two questions per species (E26, candidate 2): filter_and_narrow with a broad question in place of the filter.
    Each source of error gets alpha / 3: false species in the broad question, false genes inside its species, and the narrow question.
    Broad: are at least a tenth of the species' genes associated? broad_evidence, selected by shuffle_step_up.

    Args:
        p, adjusted, species, clusters: As in narrow_question.
        chance, n_shuffles: As in shuffle_step_up, from broad_evidence at level alpha / 3 on shuffled labels.
        alpha: Target level of the whole list.

    Returns:
        Boolean mask over the genes.
    """
    order, starts = np.lexsort((p, species)), np.r_[0, np.cumsum(np.bincount(species))]
    P, cutoff, units = broad_evidence(p[order], clusters[order], starts, np.full(len(starts) - 1, alpha / 3))
    broad = shuffle_step_up(P, units, chance, n_shuffles, alpha / 3)
    found = broad[species] & (p <= cutoff[species])
    return found | narrow_question(p, adjusted, species, clusters, broad, alpha / 3)


TREE_LEVELS = np.geomspace(2e-4, .05, 26)  # levels tried for the two trees below


@njit(cache=True)
def p_filter_within(p, clusters, starts, needed, level):
    """The generalised p-filter (Ramdas et al. 2019) inside every species, with two layers: genes, and clusters weighted by size. A species of n
    genes reports the largest set of genes such that each has p <= level K / n, with K genes in the set, and each of the U clusters it touches
    has a Simes p-value of at most level U n_C / n, with n_C genes in the cluster.

    Args:
        p, clusters, starts: As in cluster_bh.
        needed: Simes p-value times n / n_C, per cluster.
        level: Level per species (negative: the species reports nothing).

    Returns:
        Boolean mask over the genes.
    """
    found = np.zeros(len(p), np.bool_)
    for i in range(len(starts) - 1):
        stop = starts[i]
        while stop < starts[i + 1] and p[stop] <= level[i]:
            stop += 1
        values, groups = (starts[i + 1] - starts[i]) * p[starts[i]:stop], clusters[starts[i]:stop]
        # Start from all genes with p <= level and drop genes until both layers hold
        kept, before = np.ones(len(values), np.bool_), -1
        while kept.sum() != before:
            before = kept.sum()
            steps = np.sort(needed[np.unique(groups[kept])])
            passing = np.flatnonzero(steps <= level[i] * np.arange(1, len(steps) + 1))
            n_clusters = passing[-1] + 1 if len(passing) else 0
            kept &= needed[groups] <= level[i] * n_clusters
            rank = np.cumsum(kept)
            passing = np.flatnonzero(kept & (values <= level[i] * rank))
            kept &= rank <= (rank[passing[-1]] if len(passing) else 0)
        found[starts[i]:stop] = kept
    return found


def tree_reports(p, clusters, starts, share):
    """What a tree species → gene reports when all its steps run at one level a, for every a of TREE_LEVELS: the species with a Simes p-value of
    at most a, and inside them the genes of p_filter_within at a / share.

    Args:
        p, clusters, starts: As in cluster_bh.
        share: Estimated share of null genes per species (or ones).

    Returns:
        Boolean masks (levels × genes); numbers of genes, clusters and species reported (levels × 3).
    """
    sizes, cluster_sizes = np.diff(starts), np.bincount(clusters)
    species, order = np.repeat(np.arange(len(sizes)), sizes), np.arange(len(p))  # inside a species the genes are in order of p already
    P = simes(p, order, species, sizes)
    parent = np.zeros(len(cluster_sizes), int)
    parent[clusters] = species
    needed = simes(p, order, clusters, cluster_sizes) * sizes[parent] / np.maximum(1, cluster_sizes)
    found = np.stack([p_filter_within(p, clusters, starts, needed, np.where(P <= a, np.minimum(1, a / share), -1.)) for a in TREE_LEVELS])
    counts = [(mask.sum(), np.count_nonzero(np.bincount(clusters[mask])), np.count_nonzero(np.add.reduceat(mask, starts[:-1]))) for mask in found]
    return found, np.array(counts)


def two_tree_reports(p, adjusted, species, clusters, screen=.01):
    """The broad and the narrow tree at every level. Broad: is any gene of the species associated? The Mann-Whitney p-values, with the estimated
    null share inside. Narrow: does a gene go beyond the shift of its species? The adjusted p-values.

    Args:
        p, adjusted, species, clusters: As in narrow_question.
        screen: Genes with a larger Mann-Whitney p-value count as null: in the null share (broad), or left out (narrow).

    Returns:
        For each tree the output of tree_reports, with the genes in the order of p.
    """
    starts, reports = np.r_[0, np.cumsum(np.bincount(species))], []
    for evidence, estimate in ((p, True), (np.where(p <= screen, adjusted, 1.), False)):
        order = np.lexsort((evidence, species))
        share = null_share(evidence[order], starts, screen) if estimate else np.ones(len(starts) - 1)
        found, counts = tree_reports(evidence[order], clusters[order], starts, share)
        masks = np.empty_like(found)
        masks[:, order] = found
        reports.append((masks, counts))
    return reports


def two_trees(p, adjusted, species, clusters, chance, alpha=.10):
    """The union of the broad and the narrow tree (E26, candidate 3), each at the largest level at which the false share expected from shuffled
    labels, the mean over the shuffles of min(1, V / R), is at most alpha / 4. Half of alpha is so spent on species that enter by chance, and half is
    left for false genes inside associated species, which shuffles cannot show. Broad: V and R are counted in genes, clusters and species, and all three
    must hold. Narrow: the genes of the shuffles against the clusters of the list (stricter), and species against species.

    Args:
        p, adjusted, species, clusters: As in narrow_question; adjusted from a null distribution per species.
        chance: Per tree, the numbers of genes, clusters and species it reports under shuffled labels (shuffles × levels × 3).
        alpha: Target level of the whole list.

    Returns:
        Boolean mask over the genes.
    """
    found = np.zeros(len(p), dtype=bool)
    genes_clusters_species = ([0, 1, 2], [0, 1, 2]), ([0, 2], [1, 2])  # columns of V and R
    for (masks, counts), false, (V, R) in zip(two_tree_reports(p, adjusted, species, clusters), chance, genes_clusters_species):
        share = np.minimum(1, false[..., V] / np.maximum(1, counts[:, R])).mean(axis=0).max(axis=1)
        passing = np.flatnonzero((share <= alpha / 4) & (counts[:, 2] > 0))
        if len(passing):
            found |= masks[passing[-1]]
    return found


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
