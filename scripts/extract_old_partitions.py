"""One-off: copy the pre-refactor Bernoulli-join labels from cache/stages into the new clustering cache.

Each label file of the default BernoulliJoin() is matched to its dataset and
scope through the archived artifacts.csv tables, checked against the new
prevalence filter, and saved under the key the runner uses. Old cache/stages
is only read.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.loading import load
from experiments import cache
from experiments.runner import Experiment, scopes
from methods.clustering import BernoulliJoin
from methods.preprocessing import prevalence_filter

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "outputs/archive/pre_refactor_2026-11"


def old_partition_folders():
    """Map (dataset, scope) -> old partition folder of the Bernoulli-join method."""
    artifacts = pd.concat([pd.read_csv(path) for path in ARCHIVE.glob("*/tables/artifacts.csv")])
    join = artifacts[artifacts.method.eq("Bernoulli-join")].drop_duplicates(["dataset", "scope", "clustering"])
    if join.duplicated(["dataset", "scope"]).any():
        raise ValueError("More than one old partition per dataset and scope")
    return {(row.dataset, row.scope): PROJECT / "cache/stages" / row.dataset / row.scope / "clustering" / row.clustering / "work"
            for row in join.itertuples()}


def migrate(data, scope, train, old_folder, experiment):
    """Save one old partition under the new cache key, after checking its features.

    Args:
        data: The Dataset.
        scope: Scope name.
        train: Training rows of the scope.
        old_folder: Old partition folder.
        experiment: Experiment holding the prevalence settings.
    """
    kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
    directory = cache.clustering_folder(data.name, scope, train, BernoulliJoin(), experiment.prevalence_settings)
    if (directory / "labels.npz").exists():
        return
    with np.load(old_folder / "assignments.npz") as saved:
        if not np.array_equal(saved["feature_ids"], kept):
            raise ValueError(f"Old partition was fitted on other features: {old_folder}")
        labels = saved["clusters"]
    old = json.loads((old_folder / "integration.json").read_text())
    graph = old["join"]
    info = dict(effective_threshold=old["effective_threshold"],
                n_edges=old["threshold_edge_counts"][str(old["effective_threshold"])],
                n_components=old["community"]["connected_components"], n_edges_requested=graph["edge_count"],
                seconds=graph["wall_s"] + old["community"]["wall_s"], migrated_from=str(old_folder))
    cache.save_labels(directory, kept, labels, info)
    print(f"{data.name}/{scope}: {labels.max() + 1:,} clusters, threshold {info['effective_threshold']}", flush=True)


def main():
    """Migrate every old Bernoulli-join partition."""
    folders = old_partition_folders()
    experiment = Experiment("migration", (), ())
    for dataset in sorted({dataset for dataset, _ in folders}):
        data = load(dataset)
        for scope, train, _ in scopes(data.y, experiment.n_folds, experiment.seed):
            migrate(data, scope, train, folders[dataset, scope], experiment)


if __name__ == "__main__":
    main()
