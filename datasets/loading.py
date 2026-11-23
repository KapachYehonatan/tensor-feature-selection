"""Load one exported cohort from cache/inputs/<name>/ without changing its values or samples."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

INPUTS = Path(__file__).resolve().parents[1] / "cache" / "inputs"
AXIS_NAMES = ("bacteria", "gene")


@dataclass
class Dataset:
    """A binary-target cohort whose features are cells of a (bacterium, gene) tensor.

    X is samples × features (sparse CSR, raw supplied values). feature_axes is
    features × 2: column 0 is the bacterium index and column 1 the gene index of
    each feature, so the matrix columns are the nonzero cells of the tensor.
    """
    name: str
    X: sparse.csr_matrix
    y: np.ndarray
    sample_ids: np.ndarray
    feature_axes: np.ndarray
    axis_names: tuple = AXIS_NAMES


def validate(values, samples, pair_bacteria, pair_gene):
    """Reject invalid values, mappings, labels or repeated participants.

    Args:
        values: Samples × features sparse matrix.
        samples: Sample table with sample_id, y and optionally subject_id.
        pair_bacteria, pair_gene: Bacterium and gene index of each feature.
    """
    if (values.shape != (len(samples), len(pair_bacteria)) or len(pair_gene) != len(pair_bacteria)
            or not np.isfinite(values.data).all() or np.any(values.data < 0)
            or np.any(np.asarray(values.sum(axis=1)).ravel() <= 0)
            or samples.sample_id.isna().any() or samples.sample_id.duplicated().any()
            or ("subject_id" in samples and (samples.subject_id.isna().any() or samples.subject_id.duplicated().any()))
            or set(samples.y.unique()) != {0, 1} or not np.issubdtype(pair_bacteria.dtype, np.integer)
            or not np.issubdtype(pair_gene.dtype, np.integer) or np.any(pair_bacteria < 0) or np.any(pair_gene < 0)):
        raise ValueError("Invalid sparse values, mappings, labels, or independent participants")


def load(name, root=INPUTS):
    """Load and validate one exported cohort.

    Args:
        name: Cohort folder name inside root.
        root: Folder holding the exported cohorts.

    Returns:
        Dataset with X, y, sample IDs and the (bacterium, gene) index of every feature.
    """
    directory = Path(root) / name
    samples = pd.read_csv(directory / "samples.csv", dtype={"sample_id": str})
    X = sparse.load_npz(directory / "X_valid.npz").tocsr()
    X.sum_duplicates()
    X.eliminate_zeros()
    with np.load(directory / "edges.npz") as saved:
        pair_bacteria, pair_gene = saved["pair_bacteria"], saved["pair_gene"]
    validate(X, samples, pair_bacteria, pair_gene)
    feature_axes = np.column_stack((pair_bacteria, pair_gene)).astype(np.int64)
    return Dataset(name, X, samples.y.to_numpy().astype(int), samples.sample_id.to_numpy(), feature_axes)
