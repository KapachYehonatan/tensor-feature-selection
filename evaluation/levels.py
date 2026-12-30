"""Error, redundancy and power of a list of reported genes, counted at several levels of what one discovery is (E25).

A level is a partition of the genes into units (a label 0..U-1 per gene). A unit is reported if it holds a reported gene,
and false if it is reported and holds no associated gene (Barber & Ramdas 2017). Definitions and their sources:
docs/problem_definition.md.
"""
import numpy as np
from scipy import stats


def level_scores(found, associated, units):
    """Error and redundancy of a gene list at one level.

    Args:
        found: Boolean mask of the reported genes.
        associated: Boolean mask of the associated genes.
        units: Unit 0..U-1 per gene.

    Returns:
        Dict: R (reported units), V (false ones), fdp = V / R (0 if nothing is reported), redundancy = reported genes per
        reported unit (NaN if nothing is reported), genes_in_false (reported genes inside false units).
    """
    reported = np.zeros(units.max() + 1, dtype=bool)
    reported[units[found]] = True
    holds_signal = np.zeros(len(reported), dtype=bool)
    holds_signal[units[associated]] = True
    false = reported & ~holds_signal
    R, V = np.count_nonzero(reported), np.count_nonzero(false)
    return dict(R=R, V=V, fdp=V / max(R, 1), redundancy=np.count_nonzero(found) / R if R else np.nan,
                genes_in_false=np.count_nonzero(false[units[found]]))


def strict_fdp(found, associated, units):
    """The stricter reading of a false unit: none of its *reported* genes is associated. Never below level_scores' fdp.

    Args:
        found, associated, units: As in level_scores.

    Returns:
        Share of the reported units without a true reported gene (0 if nothing is reported).
    """
    return level_scores(found, found & associated, units)["fdp"]


def gene_recall(found, associated):
    """Power of a gene list: the share of the associated genes that are reported (its mean is the average power).

    Args:
        found, associated: As in level_scores.

    Returns:
        Recall, NaN without associated genes.
    """
    return np.count_nonzero(found & associated) / np.count_nonzero(associated) if associated.any() else np.nan


def recall_per_unit(found, associated, units):
    """Share of the associated genes found, computed inside every unit with a signal and averaged, so that every such
    unit counts once (macro-averaged recall).

    Args:
        found, associated, units: As in level_scores.

    Returns:
        Mean share, NaN without associated genes.
    """
    true = np.bincount(units[associated])
    hits = np.bincount(units[found & associated], minlength=len(true))
    return np.mean(hits[true > 0] / true[true > 0]) if associated.any() else np.nan


# Counts for nested lists, with units that may overlap (E27)

def first_list(first, level):
    """The first list of a nested family that reports each unit. A unit is reported if one of its genes is.

    Args:
        first: Per gene, the first list (0..n_lists-1) that holds it, uint8; 255 if none does.
        level: (members, units, n_units): gene and unit of every membership. A gene can be in several units.

    Returns:
        First list per unit, 255 for units never reported.
    """
    members, units, n_units = level
    nowhere = np.iinfo(first.dtype).max
    out, values = np.full(n_units, nowhere, dtype=first.dtype), first[members]
    listed = np.flatnonzero(values != nowhere)
    np.minimum.at(out, units[listed], values[listed])
    return out


def units_with(mask, level):
    """Units that hold at least one gene of a mask.

    Args:
        mask: Boolean per gene.
        level: As in first_list.

    Returns:
        Boolean per unit.
    """
    members, units, n_units = level
    out = np.zeros(n_units, dtype=bool)
    out[units[mask[members]]] = True
    return out


def nested_counts(first, truth, true_units, level, n_lists):
    """Reported, false and found units of every list of a nested family (definitions: level_scores; found: the unit holds a gene that is both
    reported and true).

    Args:
        first: As in first_list.
        truth: Boolean mask of the true genes.
        true_units: Units with a true gene, units_with(truth, level).
        level: As in first_list.
        n_lists: Number of lists.

    Returns:
        R, V and F, each with one value per list.
    """
    members, units, n_units = level
    listed = np.flatnonzero((first != np.iinfo(first.dtype).max)[members])  # memberships of the reported genes, usually a small part
    genes, hit = members[listed], units[listed]
    true = truth[genes]
    reported = first_list(first, (genes, hit, n_units))
    found = first_list(first, (genes[true], hit[true], n_units))
    return [np.cumsum(np.bincount(values, minlength=n_lists)[:n_lists]) for values in (reported, reported[~true_units], found)]


def rsp(real, shuffled, beta):
    """Real-to-shuffled-positive score (RSP; Shtossel et al. 2024): (beta RP - SP) / (beta RP + SP), so (beta - e) / (beta + e) with the
    estimated error e = SP / RP. It measures error, not power.

    Args:
        real: Reported units on the real labels, RP.
        shuffled: Reported units on shuffled labels, SP.
        beta: Tolerated error.

    Returns:
        RSP in [-1, 1]; NaN if nothing is reported at all.
    """
    total = beta * np.asarray(real, dtype=float) + shuffled
    with np.errstate(invalid="ignore"):
        return np.where(total > 0, (beta * np.asarray(real, dtype=float) - shuffled) / total, np.nan)


# Estimators of the number of false units, for lists whose truth is unknown

def units_hit(found, units):
    """Boolean mask of the units that hold a gene of the list.

    Args:
        found: Boolean mask over the genes.
        units: Unit 0..U-1 per gene.

    Returns:
        Mask over the units.
    """
    hit = np.zeros(units.max() + 1, dtype=bool)
    hit[units[found]] = True
    return hit


def mayu_false_units(n_reported, n_hit, n_units):
    """Expected number of false units given how many units are hit by chance (MAYU; Reiter et al. 2009, for proteins).

    A chance hit is false only if its unit is not truly present. If k of the n_reported units are false, the other
    n_reported - k are true, and the number of the n_hit chance hits that miss them is hypergeometric. The estimate is the
    mean of k, weighted by that probability at k.

    Args:
        n_reported: Units reported on the real labels (h_t).
        n_hit: Units hit by chance, at the same cutoff (h_cf; decoys there, shuffled labels here).
        n_units: All units (N).

    Returns:
        Expected number of false units (h_fp).
    """
    k = np.arange(min(n_reported, n_hit) + 1)
    weight = stats.hypergeom.pmf(k, n_units, n_units - (n_reported - k), n_hit)
    # More chance hits than the unreported units can hold: the model has no solution, so every reported unit may be false
    return np.sum(k * weight) / weight.sum() if weight.sum() > 0 else float(min(n_reported, n_hit))


def mayu_estimate(reported, chance_hits, sizes, n_bins=10):
    """MAYU's estimate of the false units of a list, applied in bins of units of similar size, as published.

    Args:
        reported: Boolean mask over the units.
        chance_hits: Shuffles × units, boolean: units hit under shuffled labels at the list's cutoff.
        sizes: Genes per unit.
        n_bins: Number of size bins.

    Returns:
        Expected number of false units, the mean over the shuffles.
    """
    order = np.argsort(sizes, kind="stable")
    total = 0.
    for members in np.array_split(order, min(n_bins, len(sizes))):
        n_reported = np.count_nonzero(reported[members])
        counts, times = np.unique(chance_hits[:, members].sum(axis=1), return_counts=True)
        total += np.sum(times * [mayu_false_units(n_reported, count, len(members)) for count in counts]) / times.sum()
    return total


def held_out_units_estimate(reported, chance_hits):
    """Estimate of the false units of a list from the units it does not report (ours, E25; the estimator of the null
    share by Storey 2002 with one threshold per unit).

    Unit u is reported by chance with probability pi_u, estimated from B shuffles in which it was hit h_u times. A null
    unit is unreported with probability 1 - pi_u, so the sum of pi_u / (1 - pi_u) over the *unreported* units has the
    expected number of false units as its mean; associated units that are missed only add to it. h / (B + 1 - h) replaces
    pi / (1 - pi), and its mean is not above it.

    Args:
        reported: Boolean mask over the units.
        chance_hits: Shuffles × units, boolean: units reported when their labels are shuffled.

    Returns:
        Estimated number of false units (not capped).
    """
    hits, n_shuffles = chance_hits.sum(axis=0), len(chance_hits)
    return np.sum((hits / (n_shuffles + 1 - hits))[~reported])
