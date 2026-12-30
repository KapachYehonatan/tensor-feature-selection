"""E29: the abundance of a pathway from the abundances of its reactions, as HUMAnN 3 computes it (humann/quantify/modules.py), for all samples at once.

A pathway is a structure of reactions joined by AND (also a plain sequence) and OR. An optional reaction is marked with "-" in HUMAnN's file, all others
are key reactions. A single missing key reaction first gets the smallest abundance among the others (if none is missing, the smallest is raised to the second
smallest). Then AND is the harmonic mean, in which an optional reaction counts only if it is above the mean of
the required ones, and OR is the maximum. HUMAnN's MinPath step, which can drop a whole pathway in a sample, is left out.
"""
import numpy as np

AND, OR, OPTIONAL = "+", ",", "-"


def read_structures(path, reaction_names):
    """Parse HUMAnN's structured pathway file.

    Args:
        path: File with one pathway per line: its name, a tab, and its structure.
        reaction_names: The reactions of the gene file; a name that itself starts with "-" is no mark.

    Returns:
        Dict pathway -> (structure, key reactions). A structure is a list: its join, then reactions and nested structures.
    """
    structures = {}
    with open(path) as handle:
        for line in handle:
            name, text = line.strip().split("\t", 1)
            levels, keys = [[" "]], []
            for item in text.replace("\t", " ").split(" "):
                if not item:
                    continue
                if item == "(":
                    levels[-1].append([" "])
                    levels.append(levels[-1][-1])
                elif item == ")":
                    levels.pop()
                elif item in (AND, OR):
                    levels[-1][0] = item
                else:
                    marks = len(item) - len(item.lstrip(OPTIONAL))
                    optional = item not in reaction_names and marks in (1, 3)
                    if not optional:
                        keys.append(item)
                    levels[-1].append(item[1:] if optional else item)
            structures[name.replace(" ", "_")] = levels[0], keys
    return structures


def reactions_of(structure):
    """All reactions of a structure."""
    return [reaction for item in structure[1:] for reaction in (reactions_of(item) if isinstance(item, list) else [item])]


def harmonic_mean(values, counted):
    """Harmonic mean over the counted rows of values (rows × samples), 0 if a counted value is 0 or none is counted."""
    n = counted.sum(axis=0)
    with np.errstate(divide="ignore"):
        reciprocal = np.where(counted, 1 / values, 0).sum(axis=0)
    return np.where(n > 0, n / np.maximum(reciprocal, np.finfo(float).tiny), 0) * np.isfinite(reciprocal)


def structure_abundance(structure, keys, scores, n_samples):
    """Abundance of a structure after gap filling.

    Args:
        structure: As in read_structures.
        keys: Set of the key reactions.
        scores: Dict reaction -> abundance per sample; a missing reaction has abundance 0.
        n_samples: Number of samples.

    Returns:
        Abundance per sample.
    """
    required, optional, zero = [], [], np.zeros(n_samples)
    for item in structure[1:]:
        if isinstance(item, list):
            required.append(structure_abundance(item, keys, scores, n_samples))
        else:
            (required if item in keys else optional).append(scores.get(item, zero))
    required, optional = [np.array(part).reshape(-1, n_samples) for part in (required, optional)]
    values = np.concatenate([required, optional])
    if structure[0] == OR:
        return values.max(axis=0, initial=0)
    abundance = harmonic_mean(required, np.ones(required.shape, dtype=bool))
    if not len(optional):
        return abundance
    return harmonic_mean(values, np.concatenate([np.ones(required.shape, dtype=bool), optional > abundance]))


def pathway_abundance(structure, keys, scores, n_samples):
    """Abundance of one pathway in every sample.

    Args:
        structure, keys: One entry of read_structures.
        scores: Dict reaction -> abundance per sample, at least for the pathway's reactions that have genes.
        n_samples: Number of samples.

    Returns:
        Abundance per sample.
    """
    names = list(dict.fromkeys(keys))
    if not names:
        return structure_abundance(structure, set(), scores, n_samples)
    counts = np.array([keys.count(name) for name in names])  # HUMAnN's gap rule counts a repeated key reaction each time
    K = np.array([scores.get(name, np.zeros(n_samples)) for name in names]).reshape(-1, n_samples)
    present = K > 0
    n_missing = np.where(present, 0, counts[:, None]).sum(axis=0)
    # The smallest and the second smallest abundance among the key reactions that are present
    ordered = np.sort(np.repeat(np.where(present, K, np.inf), counts, axis=0), axis=0)
    lowest, second = ordered[0], ordered[1] if len(ordered) > 1 else ordered[0]
    filled = np.where((n_missing == 1) & ~present & np.isfinite(lowest), lowest, K)
    filled = np.where((n_missing == 0) & (K == lowest), second, filled)
    return structure_abundance(structure, set(keys), {**scores, **dict(zip(names, filled))}, n_samples)
