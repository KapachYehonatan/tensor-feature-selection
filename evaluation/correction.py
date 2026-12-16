"""Stage 4 evaluation: discoveries on real labels compared with label-shuffled data, and how well discoveries made on
training rows hold up on held-out rows.

Shuffling the labels (keeping class counts) creates the global null: every
discovery on shuffled labels is false. Comparing the real discovery count with
the shuffled counts tests for discovery enrichment over the global null; it is
not an estimate of the false discovery proportion of the real set.
"""
import hashlib

import numpy as np
from scipy import stats
from scipy.special import gammaln

from evaluation.selection import storey_pi0
from methods.correction import by
from methods.statistical_tests import WORKERS, mann_whitney_p_values, pooled_ranks

MIN_HELD_OUT = 20  # fewest held-out p-values for a replication rate


def label_permutations(y, key, n_shuffles, seed=42):
    """Class-preserving label shuffles, reproducible per dataset key.

    Args:
        y: Labels.
        key: Text mixed into the seed (the dataset), so datasets get different shuffles.
        n_shuffles: Number of shuffles.
        seed: Base seed.

    Returns:
        n_shuffles × samples array of permuted labels.
    """
    identity = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")
    rng = np.random.default_rng(np.random.SeedSequence([seed, identity]))
    return np.stack([rng.permutation(np.asarray(y, dtype=np.int8)) for _ in range(n_shuffles)])


def discovery_statistics(shuffled_counts, real_count):
    """Compare the real discovery count with discovery counts on shuffled labels.

    Args:
        shuffled_counts: Number of discoveries for each label shuffle.
        real_count: Number of discoveries on the real labels.

    Returns:
        Dict with the permutation p-value (ties count, the real labelling included),
        the mean shuffled count, and the global-null rate of >= 1 discovery
        (the FDR under the global null, to compare with the target level).
    """
    counts = np.asarray(shuffled_counts)
    exceedances = int(np.count_nonzero(counts >= real_count))
    return dict(permutations=len(counts), exceedances=exceedances,
                shuffle_p_value=(exceedances + 1) / (len(counts) + 1),
                mean_shuffled_discoveries=float(counts.mean()),
                null_any_discovery_rate=float(np.mean(counts > 0)))


def p_value_cdf(p, edges):
    """Number of p-values at or below each edge: the unnormalised empirical CDF of null p-values, for a QQ-plot
    against the uniform distribution (which has CDF(t) = t).

    Args:
        p: P-values (any shape).
        edges: Increasing thresholds.

    Returns:
        Count of p-values <= edges[i], for each i.
    """
    # Bin i holds edges[i-1] < p <= edges[i]; the cumulative sum counts p <= edges[i]
    bins = np.searchsorted(edges, np.ravel(p), side="left")
    return np.cumsum(np.bincount(bins, minlength=len(edges) + 1)[:len(edges)])


def bh_null_count(m, q, k_max):
    """Distribution of the number of BH rejections R under the global null with m independent uniform p-values.

    P(R = k) = (1 - q) C(m, k) (k q / m)^k (1 - k q / m)^(m - k - 1) (Finner & Roters 2002); P(R = 0) = 1 - q.

    Args:
        m: Number of hypotheses.
        q: BH level.
        k_max: Largest k returned (at most m).

    Returns:
        P(R = k) for k = 0..k_max.
    """
    k = np.arange(k_max + 1)
    rate = np.maximum(k, 1) * q / m
    log_p = (np.log1p(-q) + gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1) + k * np.log(rate)
             + (m - k - 1) * np.log1p(-k * q / m))
    return np.exp(log_p)


def burst_size(V, reference):
    """Mean number of false discoveries in the shuffles that have at least one, relative to independent hypotheses
    (1 = no burstiness).

    Args:
        V: False discoveries per shuffle.
        reference: The same mean for independent hypotheses: 1 / (1 - q)^2 for BH at level q (the limit of
            bh_null_count for large m).

    Returns:
        Burst size, NaN if no shuffle has a false discovery.
    """
    V = np.asarray(V)
    return V[V > 0].mean() / reference if np.any(V > 0) else np.nan


def held_out_p_values(Z_test, y_test, direction, workers=WORKERS):
    """One-sided asymptotic Mann-Whitney p-values on held-out rows, in a given direction (tie and continuity
    corrected, as scipy.stats.mannwhitneyu(alternative="greater" / "less", method="asymptotic")).

    Args:
        Z_test: Held-out rows × columns, nonnegative sparse.
        y_test: Held-out labels.
        direction: +1 per column if cases are expected higher, -1 if lower.
        workers: Threads.

    Returns:
        P-values; NaN for a column constant on the held-out rows (untestable).
    """
    ranks, zero_ranks, tie_terms = pooled_ranks(Z_test, workers)
    y = np.asarray(y_test, dtype=np.float64)
    n, n1 = len(y), y.sum()
    n0 = n - n1
    # U - n1 n0 / 2 equals the cases' rank sum minus its null mean
    centered_u = ranks.T @ (y - y.mean())
    variance = n1 * n0 / 12 * ((n + 1) - tie_terms / (n * (n - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (direction * centered_u - .5) / np.sqrt(variance)
    return np.where(variance > 0, stats.norm.sf(z), np.nan)


def replication_fold(Z_train, y_train, Z_test, y_test, alpha=.10, workers=WORKERS):
    """Discoveries on the training rows and their held-out evidence (E18 stages 3-4).

    Two-sided Mann-Whitney on the training rows with BY at alpha over all tested columns; then, for each discovery,
    a one-sided Mann-Whitney p-value on the held-out rows in the direction of its training effect.

    Args:
        Z_train, Z_test: Training and held-out rows × columns (columns vary on the training rows).
        y_train, y_test: Their labels.
        alpha: BY level.
        workers: Threads.

    Returns:
        Discovered column positions, their held-out p-values.
    """
    ranks, zero_ranks, tie_terms = pooled_ranks(Z_train, workers)
    p = mann_whitney_p_values(ranks, zero_ranks, tie_terms, y_train, workers)[0]
    discovered = np.flatnonzero(by(p, alpha=alpha))
    y = np.asarray(y_train, dtype=np.float64)
    direction = np.sign(ranks[:, discovered].T @ (y - y.mean()))
    return discovered, held_out_p_values(Z_test[:, discovered], y_test, direction, workers)


def replication_rate(p_values, min_count=MIN_HELD_OUT):
    """pi1 = 1 - Storey's pi0 of held-out p-values: a lower bound on the share of discoveries with a real held-out
    effect in the training direction. Not an FDR estimate.

    Args:
        p_values: Held-out p-values pooled over folds (NaN entries are left out).
        min_count: Fewest p-values for an estimate.

    Returns:
        pi1, or NaN if fewer than min_count p-values.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    if np.count_nonzero(~np.isnan(p_values)) < min_count:
        return np.nan
    return 1 - storey_pi0(p_values)
