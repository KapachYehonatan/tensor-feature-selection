"""Settings-keyed cache for the expensive outputs: cluster labels, correlation graphs and shuffle counts.

A cached result lives in cache/<kind>/<dataset>/<scope>/<name>-<hash8>/ with the
settings that produced it in settings.json. The key does not include code, so
delete the matching folder after changing a method's code.
"""
from dataclasses import asdict, is_dataclass
from functools import partial
from pathlib import Path
import hashlib
import json

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "cache"


def describe(component):
    """Readable description of a method component, used in cache keys.

    Args:
        component: A dataclass (its fields, except workers), a partial or a function.

    Returns:
        JSON-serializable description.
    """
    if is_dataclass(component):
        settings = {k: describe(v) for k, v in asdict(component).items() if k != "workers"}
        return {"type": type(component).__name__, **settings}
    if isinstance(component, partial):
        return {"function": component.func.__name__, **component.keywords}
    if callable(component):
        return component.__name__
    return component


def folder(kind, dataset, scope, name, settings):
    """Cache folder for these settings, with the settings saved in settings.json.

    Args:
        kind: "clustering" or "shuffles".
        dataset, scope: Dataset and scope names.
        name: Readable folder name prefix.
        settings: JSON-serializable dict; its hash completes the folder name.

    Returns:
        Path of the (created) folder.
    """
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    directory = CACHE / kind / dataset / scope / f"{name.replace(' ', '_')}-{key}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2, sort_keys=True))
    return directory


def rows_hash(rows):
    """Short hash of training row indices, so labels from different splits never mix.

    Args:
        rows: Row indices.

    Returns:
        16-character hex string.
    """
    return hashlib.sha256(np.ascontiguousarray(rows, dtype=np.int64).tobytes()).hexdigest()[:16]


def clustering_folder(dataset, scope, train, clustering, prevalence):
    """Cache folder of one clustering fitted on one training split.

    Args:
        dataset, scope: Dataset and scope names.
        train: Training row indices.
        clustering: The clustering dataclass.
        prevalence: Prevalence filter settings.

    Returns:
        Path of the folder.
    """
    settings = dict(clustering=describe(clustering), train_rows=rows_hash(train), prevalence=prevalence)
    return folder("clustering", dataset, scope, type(clustering).__name__, settings)


def save_labels(directory, kept, labels, info):
    """Save labels and their diagnostics (labels written last, so a partial save is never loaded).

    Args:
        directory: Cache folder.
        kept: Kept feature columns the labels belong to.
        labels: kept features × levels cluster labels.
        info: Diagnostics dict.
    """
    np.savez(directory / "labels.tmp.npz", kept=kept, labels=labels)
    (directory / "info.json").write_text(json.dumps(info, indent=2))
    (directory / "labels.tmp.npz").replace(directory / "labels.npz")


def load_labels(directory, kept):
    """Load cached labels, checking they belong to the same kept features.

    Args:
        directory: Cache folder.
        kept: Kept feature columns of the current split.

    Returns:
        (labels as kept features × levels, info), or None if nothing is cached.
    """
    if not (directory / "labels.npz").exists():
        return None
    with np.load(directory / "labels.npz") as saved:
        if not np.array_equal(saved["kept"], kept):
            raise ValueError(f"Cached labels were fitted on other features: {directory}")
        labels = saved["labels"].reshape(len(kept), -1)  # files from before levels hold one level
    return labels, json.loads((directory / "info.json").read_text())


def graph_folder(dataset, scope, train, threshold, prevalence, statistic="phi"):
    """Cache folder of an exact correlation graph of one training split.

    Args:
        dataset, scope: Dataset and scope names.
        train: Training row indices.
        threshold: Minimum absolute correlation of the edges.
        prevalence: Prevalence filter settings.
        statistic: "phi" (detections) or "spearman" (values); it names the folder.

    Returns:
        Path of the folder.
    """
    settings = dict(threshold=threshold, train_rows=rows_hash(train), prevalence=prevalence)
    return folder("graphs", dataset, scope, statistic, settings)


def save_graph(directory, edges):
    """Save edges (i, j[, phi]) as .npy files; j.npy is written last, so a partial save is never loaded.

    Args:
        directory: Cache folder.
        edges: Tuple of arrays i, j and optionally phi.
    """
    names = ("i", "j", "phi")[:len(edges)]
    for name, values in zip(names, edges):
        np.save(directory / f"{name}.tmp.npy", values)
    for name in sorted(names, key=lambda name: name == "j"):
        (directory / f"{name}.tmp.npy").replace(directory / f"{name}.npy")


def load_graph(directory):
    """Load cached edges.

    Args:
        directory: Cache folder.

    Returns:
        (i, j[, phi]), or None if nothing is cached.
    """
    if not (directory / "j.npy").exists():
        return None
    return tuple(np.load(directory / f"{name}.npy") for name in ("i", "j", "phi") if (directory / f"{name}.npy").exists())
