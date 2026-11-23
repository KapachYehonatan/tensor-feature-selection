"""Stage 0: training-fold prevalence filter on raw supplied values."""
import numpy as np


def prevalence_filter(X_train, fraction=.05, min_samples=5):
    """Keep features detected (value > 0) in enough training samples.

    Args:
        X_train: Training samples × features sparse matrix.
        fraction: Minimum fraction of training samples with a detection.
        min_samples: Lower bound on the required number of detections.

    Returns:
        Sorted column indices of the kept features.
    """
    min_support = max(min_samples, int(np.ceil(fraction * X_train.shape[0])))
    support = np.asarray((X_train > 0).sum(axis=0)).ravel()
    return np.flatnonzero(support >= min_support)
