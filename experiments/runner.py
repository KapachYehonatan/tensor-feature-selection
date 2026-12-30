"""Run an experiment: datasets × scopes (5 CV folds + full data) × methods -> evaluation tables.

CV folds evaluate the ranking by Top-K prediction; everything is fitted on the
fold's training rows. The full-data scope evaluates discoveries and compares
them with discoveries on shuffled labels. The two never mix.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
import argparse
import inspect
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from datasets.annotations import load_annotations
from datasets.loading import load
from evaluation.clustering import (cluster_summary, feature_fidelity, go_lift, go_null, inflation,
                                  redundancy_reduction)
from evaluation.correction import discovery_statistics, label_permutations
from evaluation.selection import predict_top_k, set_redundancy, summarize_predictions
from experiments import cache
from methods.clustering import AxisCollapse, ClusterMerge, FeatureContext, Identity, RandomControl, represent
from methods.clustering.aggregation import mean, standardized_ranks
from methods.clustering.bernoulli_join.phi_graph import phi_edges
from methods.method import family_size, select_features
from methods.preprocessing import prevalence_filter
from methods.selection import flat

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
# Output folder of each experiment: <stage>/<research-log step>_<name> (docs/research_log.md, "Output folders")
FOLDERS = {
    "main_comparison": "0_refactor_check/E03_main_comparison_rerun",
    "clustering_exploration": "1_clustering/E05_clustering_exploration",
    "clustering_comparison": "1_clustering/E06_clustering_comparison",
    "ward_variants": "1_clustering/E07_ward_variants",
    "pipeline_comparison": "1_clustering/E09_pipeline_comparison",
    "pipeline_comparison_pilot": "1_clustering/E09_pipeline_comparison/pilot",
    "aggregation_comparison": "1_clustering/E10_aggregation_comparison",
    "merge_criterion": "1_clustering/E11_merge_criterion",
    "average_linkage": "1_clustering/E11b_average_linkage",
    "method_shortlist": "1_clustering/E12_method_shortlist",
    "marginal_summaries": "2_selection/E13_marginal_summaries",
    "representation_gain": "2_selection/E14_representation_gain",
    "feature_target_measures": "2_selection/E15_feature_target_measures",
    "signed_average_linkage": "1_clustering/E16_signed_average_linkage",
    "nested_prediction": "2_selection/E17_nested_prediction",
    "nested_pipelines": "2_selection/E18_nested_pipelines",
    "heldout_top_k": "2_selection/E19_heldout_top_k",
    "heldout_top_k_pilot": "2_selection/E19_heldout_top_k/pilot",
    "global_null": "3_test/E20a_global_null",
    "global_null_pilot": "3_test/E20a_global_null/pilot",
    "grouped_testing": "3_test/E20b_grouped_testing",
    "grouped_testing_pilot": "3_test/E20b_grouped_testing/pilot",
    "focused_bh": "3_test/E21_focused_bh",
    "focused_bh_pilot": "3_test/E21_focused_bh/pilot",
    "discovery_redundancy": "3_test/E22_discovery_redundancy",
    "discovery_redundancy_pilot": "3_test/E22_discovery_redundancy/pilot",
    "cohort_power": "3_test/E23_cohort_power",
    "cohort_power_pilot": "3_test/E23_cohort_power/pilot",
    "cohort_power_fisher": "3_test/E24_power_fisher_truth",
    "cohort_power_fisher_pilot": "3_test/E24_power_fisher_truth/pilot",
    "discovery_levels": "3_test/E25_discovery_levels",
    "discovery_levels_pilot": "3_test/E25_discovery_levels/pilot",
    "level_methods": "3_test/E26_level_methods",
    "full_comparison": "3_test/E27_full_comparison",
    "full_comparison_pilot": "3_test/E27_full_comparison/pilot",
    "pathway_comparison": "3_test/E28_pathway_comparison",
    "pathway_comparison_pilot": "3_test/E28_pathway_comparison/pilot",
    "level_benchmark": "3_test/E29_level_benchmark",
    "level_benchmark_pilot": "3_test/E29_level_benchmark/pilot",
}


def output_folder(name):
    """Output folder of an experiment name (its own name if it has no entry in FOLDERS).

    Args:
        name: Experiment name.

    Returns:
        Path under outputs/.
    """
    return OUTPUTS / FOLDERS.get(name, name)
CHEAP_CLUSTERINGS = (Identity, AxisCollapse)  # fitted in seconds, never cached
SHUFFLE_BATCH = 8
GRAPH_THRESHOLD = .70  # of the cached phi graph


@dataclass(frozen=True)
class Experiment:
    """Datasets, methods and evaluation settings of one experiment (workers: threads of every step)."""
    name: str
    datasets: tuple
    methods: tuple
    n_folds: int = 5
    seed: int = 42
    fine_k: tuple = tuple(range(1, 11))
    coarse_k: tuple = (10, 20, 50, 75)
    n_shuffles: int = 999
    prevalence: float = .05
    min_samples: int = 5
    workers: int = 24

    @property
    def ks(self):
        """All Top-K sizes used for prediction."""
        return tuple(sorted(set(self.fine_k + self.coarse_k)))

    @property
    def prevalence_settings(self):
        """Prevalence filter settings, part of every cache key."""
        return dict(fraction=self.prevalence, min_samples=self.min_samples)

    @property
    def tables(self):
        """Folder of the experiment's tables."""
        return self.folder / "tables"

    @property
    def figures(self):
        """Folder of the experiment's figures."""
        return self.folder / "figures"

    @property
    def folder(self):
        """The experiment's output folder."""
        return output_folder(self.name)


def run(experiment):
    """Run every dataset of the experiment, saving all tables after each dataset.

    Args:
        experiment: The Experiment.
    """
    tables = defaultdict(list)
    for dataset in experiment.datasets:
        start = time.time()
        data = load(dataset)
        print(f"{dataset}: samples={len(data.y)}, features={data.X.shape[1]}", flush=True)
        for name, rows in run_dataset(data, experiment).items():
            tables[name].extend(rows)
        write_tables(tables, experiment.tables)
        print(f"{dataset}: done in {(time.time() - start) / 60:.1f} min", flush=True)


def run_dataset(data, experiment):
    """Evaluate every method on every scope of one dataset.

    Args:
        data: The Dataset.
        experiment: The Experiment.

    Returns:
        Dict table name -> rows (dicts, or dataframes for predictions).
    """
    rows = defaultdict(list)
    for scope, train, valid in scopes(data.y, experiment.n_folds, experiment.seed):
        print(f"{data.name}/{scope}", flush=True)
        for name, scope_table in scope_rows(data, scope, train, valid, experiment).items():
            rows[name] += scope_table
    return rows


def scope_rows(data, scope, train, valid, experiment):
    """Evaluate every method on one scope: predictions on a fold, discoveries on the full data.

    Args:
        data: The Dataset.
        scope: Scope name.
        train, valid: Training and validation rows.
        experiment: The Experiment.

    Returns:
        Dict table name -> rows (dicts, or dataframes for predictions).
    """
    rows = defaultdict(list)
    fitted = fit_methods(data, scope, train, experiment)
    rows["clustering"] = [dict(dataset=data.name, scope=scope, method=method.name,
                               **cluster_summary(result["labels"], result["info"]))
                          for method, result in fitted.items()]
    if scope == "full":
        rows["topk_redundancy"] = topk_redundancy_rows(data, fitted, experiment)
        rows["discoveries"] = discovery_rows(data, fitted, experiment)
    else:
        rows["predictions"] = prediction_tables(data, fitted, train, valid, int(scope.split("_")[1]), experiment)
    return rows


def scopes(y, n_folds, seed):
    """Stratified CV folds, then the full data as one more scope.

    Args:
        y: Labels.
        n_folds: Number of CV folds.
        seed: Seed of the fold split.

    Returns:
        List of (scope name, training rows, validation rows).
    """
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    result = [(f"fold_{k}", train, valid) for k, (train, valid) in enumerate(folds)]
    return result + [("full", np.arange(len(y)), np.array([], dtype=int))]


def fit_methods(data, scope, train, experiment):
    """Run all stages of every method on one training split.

    Methods with the same clustering share it; with the same clustering and test,
    they also share the evidence.

    Args:
        data: The Dataset.
        scope: Scope name (cache key).
        train: Training row indices.
        experiment: The Experiment.

    Returns:
        Dict method -> dict(labels, info, Z, ids, ranking, discoveries, n_hypotheses).
    """
    # Stage 0: prevalence filter on the training rows
    kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
    X_kept = data.X[:, kept].tocsr()
    context = FeatureContext(axes=data.feature_axes[kept])
    partitions, clustered, evidence, fitted = {}, {}, {}, {}
    for method in experiment.methods:
        # Stage 1: clusters fitted on training rows, one feature per cluster for all samples
        if method.clustering not in partitions:
            partitions[method.clustering] = fit_clusters(data, scope, train, kept, method.clustering, context, experiment)
        stage1 = (method.clustering, method.level, method.aggregation)
        if stage1 not in clustered:
            labels, info = partitions[method.clustering]
            Z, ids = represent(X_kept, labels[:, method.level], train, method.aggregation)
            clustered[stage1] = (labels[:, method.level], info, Z, Z[train], ids)
        labels, info, Z, Z_train, ids = clustered[stage1]

        # Stage 3: evidence on the training labels
        if (stage1, method.test) not in evidence:
            evidence[stage1, method.test] = prepare_test(method.test, Z_train, experiment.workers)(data.y[train])[0]

        # Stages 2 and 4: ranking and corrected discoveries
        n_hypotheses = family_size(method, len(ids), data.X.shape[1])
        ranking, discoveries = select_features(method, Z_train, ids, evidence[stage1, method.test],
                                               n_hypotheses, max(experiment.ks))
        fitted[method] = dict(labels=labels, info=info, Z=Z, ids=ids, ranking=ranking,
                              discoveries=discoveries, n_hypotheses=n_hypotheses)
    return fitted


def fit_clusters(data, scope, train, kept, clustering, context, experiment):
    """Stage 1 on the training rows; expensive clusterings are cached.

    Args:
        data: The Dataset.
        scope: Scope name (cache key).
        train: Training row indices.
        kept: Prevalence-kept feature columns.
        clustering: The clustering.
        context: FeatureContext of the kept features.
        experiment: The Experiment (prevalence settings, workers).

    Returns:
        labels (kept features × levels), info dict.
    """
    if isinstance(clustering, CHEAP_CLUSTERINGS):
        return clustering.fit(data.X[train][:, kept], context)
    if isinstance(clustering, RandomControl):
        labels, info = fit_clusters(data, scope, train, kept, clustering.base, context, experiment)
        return clustering.shuffle(labels), info
    clustering = replace(clustering, workers=experiment.workers)  # workers are not part of the cache key
    directory = cache.clustering_folder(data.name, scope, train, clustering, experiment.prevalence_settings)
    saved = cache.load_labels(directory, kept)
    if saved is not None:
        return saved
    print(f"{data.name}/{scope}: fitting {type(clustering).__name__}", flush=True)
    start = time.time()
    if isinstance(clustering, ClusterMerge):  # a second pass over the cached base partition
        base_labels, base_info = fit_clusters(data, scope, train, kept, clustering.base, context, experiment)
        labels, info = clustering.merge(data.X[train][:, kept], context, base_labels, base_info)
    else:
        labels, info = clustering.fit(data.X[train][:, kept], context)
    info["seconds"] = time.time() - start
    cache.save_labels(directory, kept, labels, info)
    return labels, info


def prepare_test(test, Z, workers):
    """Prepare a stage 3 test on Z, with the experiment's threads if the test takes them.

    Args:
        test: Test function (see methods/statistical_tests.py).
        Z: Samples × features matrix.
        workers: Number of threads.

    Returns:
        test(Y) -> evidence.
    """
    if "workers" in inspect.signature(test).parameters:
        return test(Z, workers=workers)
    return test(Z)


def prediction_tables(data, fitted, train, valid, fold, experiment):
    """Validation probabilities of Top-K logistic regression for every method and K.

    Args:
        data: The Dataset.
        fitted: Output of fit_methods on this fold.
        train, valid: Training and validation rows.
        fold: Fold number.
        experiment: The Experiment.

    Returns:
        List of dataframes, one row per validation sample.
    """
    tables = []
    for method, result in fitted.items():
        Z, ranking = result["Z"], result["ranking"]
        probabilities = predict_top_k(Z[train][:, ranking], data.y[train], Z[valid][:, ranking], experiment.ks)
        tables += [pd.DataFrame(dict(dataset=data.name, method=method.name, fold=fold, requested_k=k,
                                     effective_k=min(k, len(ranking)), sample_index=valid,
                                     sample_id=data.sample_ids[valid], y=data.y[valid], probability=probability))
                   for k, probability in probabilities.items()]
    return tables


def topk_redundancy_rows(data, fitted, experiment):
    """Nearest-neighbour redundancy (NNR) of the Top-K ranked clusters on the full data, and its chance level.

    Args:
        data: The Dataset.
        fitted: Output of fit_methods on the full data.
        experiment: The Experiment.

    Returns:
        List of row dicts.
    """
    return [dict(dataset=data.name, method=method.name, requested_k=k, effective_k=len(result["ranking"][:k]),
                 **redundancy_columns(result["Z"], result["ranking"][:k]))
            for method, result in fitted.items() for k in experiment.coarse_k]


def redundancy_columns(Z, columns):
    """NNR of a feature set and its chance level, as table columns.

    Args:
        Z: Samples × clusters matrix.
        columns: Columns of the set.

    Returns:
        Dict with redundancy and redundancy_chance.
    """
    redundancy, chance = set_redundancy(Z, columns)
    return dict(redundancy=redundancy, redundancy_chance=chance)


def discovery_rows(data, fitted, experiment):
    """Real discoveries on the full data compared with discoveries on shuffled labels.

    Args:
        data: The Dataset.
        fitted: Output of fit_methods on the full data.
        experiment: The Experiment.

    Returns:
        List of row dicts.
    """
    # Methods sharing stage 1 and the test share the shuffled evidence
    groups = defaultdict(list)
    for method in fitted:
        groups[method.clustering, method.level, method.aggregation, method.test].append(method)
    rows = []
    for methods in groups.values():
        Z, ids = fitted[methods[0]]["Z"], fitted[methods[0]]["ids"]
        counts = shuffled_counts(data, methods, Z, ids, experiment)
        for method in methods:
            discoveries = fitted[method]["discoveries"]
            rows.append(dict(dataset=data.name, method=method.name, tested_features=fitted[method]["n_hypotheses"],
                             real_discoveries=len(discoveries), **redundancy_columns(Z, discoveries),
                             **discovery_statistics(counts[method], len(discoveries))))
    return rows


def shuffled_counts(data, methods, Z, ids, experiment):
    """Discovery counts on shuffled labels, loaded from or saved to the cache (one folder per method).

    Args:
        data: The Dataset.
        methods: Methods sharing one clustering and test.
        Z, ids: Their full-data cluster matrix and cluster IDs.
        experiment: The Experiment.

    Returns:
        Dict method -> discovery count per shuffle.
    """
    folders = {method: shuffle_folder(data, method, experiment) for method in methods}
    pending = [method for method in methods if not (folders[method] / "counts.npy").exists()]
    if pending:
        counts = count_shuffled_discoveries(data, pending, Z, ids, experiment)
        for method in pending:
            np.save(folders[method] / "counts.npy", counts[method])
    return {method: np.load(folders[method] / "counts.npy") for method in methods}


def shuffle_folder(data, method, experiment):
    """Cache folder of one method's shuffle counts on one dataset.

    Args:
        data: The Dataset.
        method: The Method.
        experiment: The Experiment.

    Returns:
        Path of the folder.
    """
    components = {field: cache.describe(getattr(method, field))
                  for field in ("clustering", "test", "correction", "selection", "count_filtered")}
    # Stage 1 choices enter the key only when not the default, so earlier caches stay valid
    if method.aggregation is not mean or method.level != -1:
        components.update(aggregation=cache.describe(method.aggregation), level=method.level)
    settings = dict(method=components, n_shuffles=experiment.n_shuffles, seed=experiment.seed,
                    prevalence=experiment.prevalence_settings)
    return cache.folder("shuffles", data.name, "full", method.name, settings)


def count_shuffled_discoveries(data, methods, Z, ids, experiment):
    """Run stages 2-4 of each method on every label shuffle; the test is prepared once.

    Args:
        data: The Dataset.
        methods: Methods sharing one clustering and test.
        Z, ids: Their full-data cluster matrix and cluster IDs.
        experiment: The Experiment.

    Returns:
        Dict method -> discovery count per shuffle.
    """
    labels = label_permutations(data.y, data.name + "/full_data", experiment.n_shuffles, experiment.seed)
    test = prepare_test(methods[0].test, Z, experiment.workers)
    counts = {method: np.empty(experiment.n_shuffles, dtype=int) for method in methods}
    for start in range(0, experiment.n_shuffles, SHUFFLE_BATCH):
        batch = test(labels[start:start + SHUFFLE_BATCH])
        for (offset, evidence), method in product(enumerate(batch), methods):
            n_hypotheses = family_size(method, len(ids), data.X.shape[1])
            counts[method][start + offset] = discovery_count(method, Z, ids, evidence, n_hypotheses)
        if start % 200 == 0:
            print(f"{data.name}: shuffles {start}/{experiment.n_shuffles}", flush=True)
    return counts


def discovery_count(method, Z, ids, evidence, n_hypotheses):
    """Number of discoveries of a method on given evidence; flat selection needs no ranking for this.

    Args:
        method: The Method.
        Z, ids: Cluster matrix and cluster IDs.
        evidence: P-values or log e-values per column.
        n_hypotheses: Size of the corrected family.

    Returns:
        Number of discoveries.
    """
    if method.selection is flat:
        return int(np.count_nonzero(method.correction(evidence, n_hypotheses)))
    return len(select_features(method, Z, ids, evidence, n_hypotheses, 0)[1])


def write_tables(tables, directory):
    """Save one CSV per evaluation table, plus the CV prediction summary.

    Args:
        tables: Dict table name -> rows (dataframes for predictions, dicts otherwise).
        directory: Output folder.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if name == "predictions":
            predictions = pd.concat(rows, ignore_index=True)
            predictions.to_csv(directory / "predictions.csv.gz", index=False)
            summarize_predictions(predictions).to_csv(directory / "prediction_summary.csv", index=False)
        else:
            pd.DataFrame(rows).to_csv(directory / f"{name}.csv", index=False)


def run_clustering_evaluation(experiment, procedures, aggregations):
    """Stage 1 exploration: label-free metrics of every procedure, level and aggregation on the full data.

    Writes tables/clustering_metrics_<dataset>.csv (the stage 1 metrics), updated after every procedure.

    Args:
        experiment: The Experiment (datasets, prevalence settings, workers, output folder).
        procedures: Dict name -> clustering.
        aggregations: Dict name -> aggregation function.
    """
    experiment.tables.mkdir(parents=True, exist_ok=True)
    for dataset in experiment.datasets:
        data = load(dataset)
        train = np.arange(len(data.y))
        kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
        X = data.X[:, kept].tocsr()
        annotations = load_annotations(dataset)
        axes = data.feature_axes[kept]
        context = FeatureContext(axes=axes, taxonomy=annotations.taxonomy[axes[:, 0]],
                                 graph=full_graph(data, train, kept, X, experiment), graph_threshold=GRAPH_THRESHOLD)

        # Shared by every partition: raw ranks and the GO null (mean GO Jaccard of random feature pairs)
        shared = dict(ranks=standardized_ranks(X.toarray()), go=annotations.go,
                      go_null=go_null(axes[:, 1], annotations.go))
        # λ of the raw features: the reference of the redundancy reduction
        shared["raw_lambda"] = inflation(shared["ranks"])
        print(f"{dataset}: features={len(kept)}, phi edges={len(context.graph[0])}, "
              f"GO null {shared['go_null']:.4f}", flush=True)
        metric_rows = []
        for name, procedure in procedures.items():
            start = time.time()
            labels, info = fit_clusters(data, "full", train, kept, procedure, context, experiment)
            for level in range(labels.shape[1]):
                metric_rows += level_rows(dataset, name, level, labels[:, level], X, context, shared, aggregations)
                print(f"{dataset}: {name} L{level} {scalar_info(info, level)}", flush=True)
            pd.DataFrame(metric_rows).to_csv(experiment.tables / f"clustering_metrics_{dataset}.csv", index=False)
            print(f"{dataset}: {name} done in {(time.time() - start) / 60:.1f} min", flush=True)


def full_graph(data, train, kept, X, experiment):
    """Exact phi graph at GRAPH_THRESHOLD of the kept features, cached per dataset and scope.

    Args:
        data: The Dataset.
        train: Rows used (all samples for the full scope).
        kept: Prevalence-kept feature columns.
        X: Samples × kept features matrix.
        experiment: The Experiment (prevalence settings, workers).

    Returns:
        (i, j, phi) edge arrays.
    """
    directory = cache.graph_folder(data.name, "full", train, GRAPH_THRESHOLD, experiment.prevalence_settings)
    edges = cache.load_graph(directory)
    if edges is None:
        print(f"{data.name}: building the phi graph", flush=True)
        edges = phi_edges(X[train], GRAPH_THRESHOLD, experiment.workers)
        cache.save_graph(directory, edges)
    return edges


def scalar_info(info, level):
    """Scalar diagnostics of one level, for the log.

    Args:
        info: Diagnostics returned by a clustering.
        level: Level index.

    Returns:
        Dict of the scalar entries (a hierarchical join keeps one entry per level).
    """
    info = info["levels"][level] if "levels" in info else info
    return {key: value for key, value in info.items() if np.isscalar(value)}


def level_rows(dataset, procedure, level, labels, X, context, shared, aggregations):
    """The stage 1 metrics of one partition, one row per aggregation (only the mean if all clusters are singletons).

    Args:
        dataset, procedure: Names for the table.
        level: Level index (0 = coarsest).
        labels: Cluster label per feature.
        X: Samples × features matrix (all samples).
        context: FeatureContext with axes and taxonomy.
        shared: Dict with the raw ranks and their λ, the GO matrix and the GO null.
        aggregations: Dict name -> aggregation function.

    Returns:
        Metric rows (list of dicts).
    """
    # Partition metrics: compression, GO lift
    n_clusters = len(np.unique(labels))
    lift, go_coverage = go_lift(labels, context.axes[:, 1], shared["go"], shared["go_null"])
    partition = dict(dataset=dataset, procedure=procedure, level=level, n_features=len(labels),
                     n_clusters=n_clusters, compression=n_clusters / len(labels), go_lift=lift,
                     go_coverage=go_coverage)

    rows = []
    for name, aggregation in (dict(mean=mean) if n_clusters == len(labels) else aggregations).items():
        # Aggregation metrics: λ and fidelity, on the cluster features that vary
        Z, ids = aggregation(X, labels, np.arange(X.shape[0]))
        ranks = standardized_ranks(Z.toarray())
        varies = ranks.any(axis=0)
        ranks, ids = ranks[:, varies], ids[varies]
        cluster_lambda = inflation(ranks)
        per_feature = feature_fidelity(shared["ranks"], labels, ranks, ids)
        rows.append(dict(partition, aggregation=name, redundancy_lambda=cluster_lambda,
                         redundancy_reduction=redundancy_reduction(cluster_lambda, shared["raw_lambda"]),
                         fidelity=per_feature.mean(), fidelity_q10=np.quantile(per_feature, .1)))
    return rows


def main(experiment, plot):
    """Command line: run the experiment, then draw its figures (--plot-only skips running).

    Args:
        experiment: The Experiment.
        plot: Function drawing the experiment's figures from its tables.
    """
    parser = argparse.ArgumentParser(description=f"Run the {experiment.name} experiment.")
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from saved tables.")
    parser.add_argument("--workers", type=int, default=experiment.workers, help="Threads of every step.")
    parser.add_argument("--processes", type=int, help="Run in parallel tasks (experiments/parallel.py).")
    args = parser.parse_args()
    if args.processes and not args.plot_only:
        from experiments.parallel import run_parallel  # imported here: it imports this module
        run_parallel(experiment, args.processes)
    elif not args.plot_only:
        run(replace(experiment, workers=args.workers))
    plot(experiment)
