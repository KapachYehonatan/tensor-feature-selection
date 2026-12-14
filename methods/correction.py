"""Stage 4: multiple testing correction over a complete hypothesis family.

Every correction maps evidence for the tested features to a boolean discovery
mask. n_hypotheses is the family size; hypotheses that were not tested (e.g.
filtered out before testing) count as null evidence (p = 1, e = 0).
"""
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


def hierarchical_bh(p, parent, alpha=.10):
    """Hierarchical FDR (Yekutieli 2008): BH within each family of siblings, top down; a node's children are tested
    only if it is rejected. The roots form the first family.

    Args:
        p: P-value of every node of the forest.
        parent: Parent node of every node, -1 for a root.
        alpha: BH level within each family.

    Returns:
        Boolean mask of the rejected nodes (at every level).
    """
    p, parent = np.asarray(p, dtype=float), np.asarray(parent)
    # Children of each node are a contiguous block of the nodes ordered by parent
    order = np.argsort(parent, kind="stable")
    sorted_parent = parent[order]
    rejected = np.zeros(len(p), dtype=bool)
    families = [order[:np.searchsorted(sorted_parent, -1, side="right")]]
    while families:
        family = families.pop()
        hits = family[bh(p[family], alpha=alpha)]
        rejected[hits] = True
        for node in hits:
            low, high = np.searchsorted(sorted_parent, [node, node + 1])
            if high > low:
                families.append(order[low:high])
    return rejected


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
