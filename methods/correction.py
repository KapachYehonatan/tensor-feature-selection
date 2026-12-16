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


def simes_lambda(p, cap=1.):
    """JER calibration statistic of one null p-value vector for the Simes template t_k(λ) = λ k / m (Blanchard,
    Neuvial & Roquain 2020): the smallest λ at which the template breaks, min_k m p_(k) / k.

    The template breaks at λ when some k has p_(k) <= λ k / m. A p-value above cap gives m p_(k) / k >= p_(k) > cap,
    so only p-values at or below cap are sorted (their rank among them is their rank in p). With cap = 1 the value
    is exact, since λ_b <= m p_(m) / m <= 1; a smaller cap is exact only if the calibrated λ stays below it.

    Args:
        p: P-values of the whole family (one permutation).
        cap: Values at or above cap are returned as cap.

    Returns:
        λ_b, capped at cap.
    """
    small = np.sort(p[p <= cap])
    if not len(small):
        return cap
    return min(cap, np.min(len(p) * small / np.arange(1, len(small) + 1)))


def jer_calibrate(statistics, alpha=.10):
    """Largest λ at which at most a share alpha of the permutations break the template (λ_b <= λ).

    Args:
        statistics: λ_b of every permutation in the bank (output of simes_lambda).
        alpha: Joint error rate.

    Returns:
        Calibrated λ (0 if even the smallest λ_b is shared by too many permutations).
    """
    ordered = np.sort(statistics)
    allowed = int(np.floor(alpha * len(ordered) + 1e-9))
    breaking = np.searchsorted(ordered, ordered, side="right")  # permutations with λ_b at or below each value
    valid = ordered[breaking <= allowed]
    return valid.max() if len(valid) else 0.


def jer_bound(p_set, m, lam):
    """Upper bound on the false discoveries in a set S (Blanchard, Neuvial & Roquain 2020, Simes template):
    V̄(S) = min_k (#{i in S: p_i > λ k / m} + k - 1), valid for every S at once with probability 1 - α.

    Terms with k > |S| exceed |S|, so k runs to |S|; the bound is at most |S|.

    Args:
        p_set: P-values of the hypotheses in S.
        m: Number of hypotheses in the family.
        lam: Calibrated λ.

    Returns:
        V̄(S).
    """
    ordered, size = np.sort(p_set), len(p_set)
    if not size:
        return 0
    k = np.arange(1, size + 1)
    below = np.searchsorted(ordered, lam * k / m, side="right")
    return int(min(size, np.min(size - below + k - 1)))


# Grouped testing (E20b): every gene has one p-value and a grouping puts each gene in one cluster. The three functions
# below visit the genes once, in increasing order of p, so seen[g] is the rank of the current gene in its cluster.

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
    """Second level of TreeBH (Bogomolov et al. 2021): BH inside every selected cluster. The first level is BH at q
    over the Simes p-values of the m clusters; with R of them selected, level is q R / m.

    Args:
        p, order, groups, sizes: As in simes.
        selected: Boolean mask of the clusters selected at the first level.
        level: BH level inside each selected cluster.

    Returns:
        Number of genes kept per cluster: its r smallest p-values, for the largest r with p_(r) <= level r / s.
    """
    seen, kept = np.zeros(len(sizes), np.int64), np.zeros(len(sizes), np.int64)
    for gene in order:
        group = groups[gene]
        seen[group] += 1
        if selected[group] and p[gene] <= level * seen[group] / sizes[group]:
            kept[group] = seen[group]
    return kept


@njit(cache=True)
def guaranteed_genes(p, order, groups, n_groups, n_genes, lam):
    """All-Resolutions Inference (Rosenblatt et al. 2018) with the permutation-calibrated Simes template: a lower bound
    on the associated genes of every cluster, all bounds valid at once with probability 1 - α.

    It equals s - jer_bound(cluster) = max_r (r - ceil(d p_(r) / λ) + 1), at least 0, with the ceiling at least 1.

    Args:
        p, order, groups: As in simes; genes with p > λ s / d cannot change the bound and may be left out.
        n_groups: Number of clusters.
        n_genes: Number of genes d in the family.
        lam: Calibrated λ of the gene p-values.

    Returns:
        Guaranteed number of associated genes per cluster.
    """
    seen, guaranteed = np.zeros(n_groups, np.int64), np.zeros(n_groups, np.int64)
    for gene in order:
        group = groups[gene]
        seen[group] += 1
        # First template index k with p <= λ k / d (the tolerance absorbs rounding when p lies on the template)
        k = max(1, int(np.ceil(n_genes * p[gene] / lam - 1e-9)))
        guaranteed[group] = max(guaranteed[group], seen[group] - k + 1)
    return guaranteed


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
