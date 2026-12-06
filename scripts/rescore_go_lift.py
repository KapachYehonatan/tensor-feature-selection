"""One-off: re-score GO lift (simGIC on propagated BP + MF terms, feature weighting; 2026-12-01) in the saved
stage 1 tables of E5 (clustering_exploration), E6 (clustering_comparison) and E9 (pipeline_comparison).

Only go_lift and go_coverage change; the partitions come from the cache. E5 / E6 ran Ward ρ² and PC1 ρ² at the
nested levels 0.5 / 0.7 / 0.9, which the current classes no longer fit, so their labels are read from the cache
folders of those settings. Usage: python -m scripts.rescore_go_lift
"""
from concurrent.futures import ProcessPoolExecutor
import json

import pandas as pd

from datasets.annotations import load_annotations
from evaluation.clustering import go_lift, go_null
from experiments import cache
from experiments.clustering_exploration import PROCEDURES
from experiments.parallel import scope_data
from experiments.pipeline_comparison import EXPERIMENT, RULE_PROCEDURES
from experiments.runner import fit_clusters, output_folder
from methods.clustering import FeatureContext

EXPERIMENTS = ("clustering_exploration", "clustering_comparison", "pipeline_comparison")
OLD_LEVELS = {"Ward ρ² - bacteria": {"correlations": [0.5, 0.7, 0.9], "type": "SquaredWard"},
              "PC1 ρ² - bacteria": {"correlations": [0.5, 0.7, 0.9], "n_neighbours": 50,
                                    "type": "LatentComponentJoin"}}


def partition_labels(procedure, level, data, scope, train, kept, context):
    """Cached labels of one partition of a saved table.

    Args:
        procedure: Procedure name in the table.
        level: Partition column.
        data, scope, train, kept: The full-data scope.
        context: FeatureContext.

    Returns:
        Cluster label per kept feature.
    """
    if procedure in OLD_LEVELS:
        for directory in sorted((cache.CACHE / "clustering" / data.name / scope).iterdir()):
            settings = json.loads((directory / "settings.json").read_text())
            if settings["clustering"] == OLD_LEVELS[procedure]:
                return cache.load_labels(directory, kept)[0][:, level]
        raise FileNotFoundError(f"No cached {procedure} levels for {data.name}")
    name = procedure.partition(", ")[0]
    clustering = RULE_PROCEDURES[name] if name in RULE_PROCEDURES and ", " in procedure else PROCEDURES[procedure]
    return fit_clusters(data, scope, train, kept, clustering, context, EXPERIMENT)[0][:, level]


def rescore(experiment, dataset):
    """Recompute GO lift and coverage of every partition in one saved table and write it back.

    Args:
        experiment: Experiment folder name.
        dataset: Dataset name.

    Returns:
        Progress line.
    """
    path = output_folder(experiment) / "tables" / f"clustering_metrics_{dataset}.csv"
    table = pd.read_csv(path)
    data, scope, train, _, kept = scope_data(dataset, -1, EXPERIMENT)
    annotations = load_annotations(dataset)
    axes = data.feature_axes[kept]
    context = FeatureContext(axes=axes, taxonomy=annotations.taxonomy[axes[:, 0]])
    null = go_null(axes[:, 1], annotations.go)
    for (procedure, level), rows in table.groupby(["procedure", "level"]).groups.items():
        labels = partition_labels(procedure, level, data, scope, train, kept, context)
        table.loc[rows, ["go_lift", "go_coverage"]] = go_lift(labels, axes[:, 1], annotations.go, null)
    table.to_csv(path, index=False)
    return f"{experiment} {dataset}: {table[['procedure', 'level']].drop_duplicates().shape[0]} partitions"


def main():
    """Re-score every saved stage 1 table, one process per table."""
    jobs = [(experiment, path.stem.removeprefix("clustering_metrics_")) for experiment in EXPERIMENTS
            for path in sorted((output_folder(experiment) / "tables").glob("clustering_metrics_*.csv"))]
    with ProcessPoolExecutor(16) as pool:
        for line in pool.map(rescore, *zip(*jobs)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
