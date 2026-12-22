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
from methods.correction import by, step_up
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


# Power against genes that replicate in other cohorts (E23, E24)

def replicated_direction(upper, lower, alpha=.10):
    """The true list of E23: genes associated in the same direction in at least two of the other cohorts, by AdaFilter
    BH (Wang, Gui, Su, Sabatti & Owen 2022) over two hypotheses per gene (higher and lower in cases).

    With the one-sided p-values p_(1) <= p_(2) <= ... of a gene in the n cohorts that test it, S = (n - 1) p_(2) and
    F = (n - 1) p_(1). A hypothesis is rejected if S <= g, for the largest g <= alpha with
    g #{F <= g} <= alpha #{S <= g}.

    Args:
        upper, lower: One-sided p-values for "higher in cases" and "lower in cases", genes × cohorts, NaN where a gene
            is not tested.
        alpha: Target FDR level.

    Returns:
        +1 (higher in cases), -1 (lower) or 0 (not on the list) per gene. Genes tested in fewer than two cohorts are 0.
    """
    n_cohorts = np.sum(~np.isnan(upper), axis=1)
    testable = n_cohorts >= 2
    smallest = np.stack([np.sort(p[testable], axis=1)[:, :2] for p in (upper, lower)])  # NaN sorts last
    filtering, selection = np.moveaxis(smallest * (n_cohorts[testable, None] - 1), 2, 0)
    cuts = np.sort(selection[selection <= alpha])
    n_filtered = np.searchsorted(np.sort(filtering, axis=None), cuts, side="right")
    n_selected = np.searchsorted(cuts, cuts, side="right")
    passing = np.flatnonzero(cuts * n_filtered <= alpha * n_selected)
    direction = np.zeros(len(upper), dtype=np.int8)
    if len(passing):
        higher, lower_in_cases = selection <= cuts[passing[-1]]
        direction[testable] = higher.astype(np.int8) - lower_in_cases
    return direction


def fisher_partial_conjunction(p):
    """P-value for "at most one cohort has a signal" (Benjamini & Heller 2008, at least 2 of n, Fisher): the smallest
    p-value is dropped, and T = -2 sum log p of the other n - 1 is compared with a chi-square of 2 (n - 1) df.

    Args:
        p: One-sided p-values, genes × cohorts, NaN where a gene is not tested (at least two values per gene).

    Returns:
        P-value per gene.
    """
    rest = np.sort(p, axis=1)[:, 1:]  # NaN sorts last
    T = -2 * np.nansum(np.log(np.maximum(rest, 1e-300)), axis=1)
    return stats.chi2.sf(T, 2 * np.sum(~np.isnan(rest), axis=1))


def fisher_replicated_direction(upper, lower, alpha=.10):
    """The true list of E24: genes associated in the same direction in at least two of the other cohorts, by BY (valid
    under any dependence) on the partial conjunction p-values of both directions together.

    Args:
        upper, lower: As in replicated_direction.
        alpha: Target FDR level.

    Returns:
        As in replicated_direction. A gene that passes in both directions is 0.
    """
    testable = np.sum(~np.isnan(upper), axis=1) >= 2
    P = np.concatenate([fisher_partial_conjunction(side[testable]) for side in (upper, lower)])
    listed = np.zeros(len(P), dtype=np.int8)
    listed[step_up(P, alpha, "by")] = 1
    higher, lower_in_cases = np.split(listed, 2)
    direction = np.zeros(len(upper), dtype=np.int8)
    direction[testable] = higher - lower_in_cases
    return direction


def recall_and_fdp(found, direction, true_direction, checkable, blocks=None):
    """Power and false discovery proportion of a gene list against a true list. A gene found in the opposite direction
    is not a hit.

    Args:
        found: Boolean mask of the discoveries.
        direction: Their direction in the left-out cohort (+1 or -1 per gene).
        true_direction: +1, -1 or 0 (not true) per gene.
        checkable: Boolean mask of the genes that could be on the true list.
        blocks: Block (bacterium 0..B-1) per gene. If given, both shares are computed inside every block and averaged,
            so that each bacterium counts once.

    Returns:
        recall (share of the true genes found) and FDP (share of the checkable discoveries that are not hits); NaN
        without true genes or without checkable discoveries.
    """
    blocks = np.zeros(len(found), dtype=int) if blocks is None else blocks
    masks = found & (true_direction != 0) & (direction == true_direction), true_direction != 0, found & checkable
    hits, true, checked = [np.bincount(blocks[mask], minlength=blocks.max() + 1) for mask in masks]
    return (np.mean(hits[true > 0] / true[true > 0]) if true.any() else np.nan,
            np.mean(1 - hits[checked > 0] / checked[checked > 0]) if checked.any() else np.nan)


def unit_recall_and_fdp(found, direction, true_direction, checkable, members, units):
    """recall_and_fdp counted in units of genes (Barber & Ramdas 2017), each unit with its direction: a unit is true, or
    reported, in a direction if it holds at least one gene that is. With one gene per unit it equals recall_and_fdp.

    Args:
        found, direction, true_direction, checkable: As in recall_and_fdp.
        members, units: Gene index and unit (0..U-1) of every membership; a gene can be in several units or in none.

    Returns:
        recall (share of the true units reported) and FDP (share of the reported units that are not true); NaN without
        true or without reported units.
    """
    true, reported = np.zeros((2, 3 * (units.max() + 1)), dtype=bool)
    for flags, mask, sign in ((true, true_direction != 0, true_direction), (reported, found & checkable, direction)):
        rows = mask[members]
        flags[3 * units[rows] + sign[members[rows]] + 1] = True
    hits = np.count_nonzero(true & reported)
    return (hits / true.sum() if true.any() else np.nan, 1 - hits / reported.sum() if reported.any() else np.nan)


def non_repeatable_share(p_same, weights):
    """Estimated share of discoveries without a repeatable association, from their direction in the other cohorts: a
    gene without one points in the opposite direction half of the time. This is Storey's pi0 at lambda = 0.5 on the
    combined one-sided p-values, an upper bound on the FDR. Not capped at 1, so that its null mean is 1.

    Args:
        p_same: One-sided p-values of the discoveries in the other cohorts, in the direction of the discovery,
            discoveries × cohorts, NaN where a gene is not tested.
        weights: Weight per cohort of its z-score (square root of the sample size).

    Returns:
        2 × share of the tested discoveries whose combined p-value is above 0.5; NaN without any.
    """
    tested = ~np.isnan(p_same).all(axis=1)
    if not tested.any():
        return np.nan
    z = stats.norm.isf(np.clip(p_same[tested], 1e-300, 1 - 1e-16))  # finite, so that opposite signs can cancel
    return 2 * np.mean(np.nansum(z * weights, axis=1) < 0)
