"""Stage 4 evaluation: discoveries on real labels compared with label-shuffled data.

Shuffling the labels (keeping class counts) creates the global null: every
discovery on shuffled labels is false. Comparing the real discovery count with
the shuffled counts tests for discovery enrichment over the global null; it is
not an estimate of the false discovery proportion of the real set.
"""
import hashlib

import numpy as np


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
