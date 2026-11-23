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
