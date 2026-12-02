"""Run an experiment as independent tasks in parallel processes, within a memory budget.

runner.run loops dataset -> scope -> method. Here the same work is split into three phases of
independent tasks. The first two only fill the cache that the next phase reads, so the tables are
the same as runner.run writes:
    1. stage 1: every expensive clustering per (dataset, scope), into the clustering cache;
    2. shuffles: discovery counts on label shuffles per (dataset, method group), into the shuffle cache;
    3. evaluation: runner.scope_rows per (dataset, scope), collected into the tables.
Each task runs in a fresh process. It starts only while the peak-memory estimates of the running
tasks plus its own fit in the budget; the largest tasks start first.
"""
from collections import defaultdict, namedtuple
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from multiprocessing import get_context
import json
import resource
import time

import numpy as np
from threadpoolctl import threadpool_limits

from datasets.loading import load
from experiments import cache
from experiments.runner import (CHEAP_CLUSTERINGS, fit_clusters, scope_rows, scopes, shuffle_folder, shuffled_counts,
                                write_tables)
from methods.clustering import (BacteriumJoin, ClusterMerge, FeatureContext, LatentComponentJoin, RandomControl,
                                SquaredWard, represent)
from methods.preprocessing import prevalence_filter

# Peak memory model (GB), measured on JoS_2022 and QinJ_2012 (research log, 2026-11-30)
PADDING = 1.25
UNMEASURED_GB = 60.  # clusterings without a model reserve a third of the default budget

Task = namedtuple("Task", "memory_gb key function args")  # key: tasks with similar peaks (dataset, kind), or None
THREAD_LIMITS = []  # keeps each worker's thread limit alive


def run_parallel(experiment, processes, memory_gb=180, cores=90):
    """Run the experiment in three phases of parallel tasks and write the same tables as runner.run.

    Args:
        experiment: The Experiment.
        processes: Largest number of tasks running at once.
        memory_gb: Budget for the sum of the running tasks' peak-memory estimates.
        cores: Threads shared by the processes (each gets cores // processes).
    """
    threads = max(1, cores // processes)
    worker = replace(experiment, workers=threads)
    plans = [plan_dataset(dataset, experiment, worker) for dataset in experiment.datasets]
    for phase, name in enumerate(("stage 1", "shuffles")):
        tasks = [task for plan in plans for task in plan[phase]]
        print(f"{name}: {len(tasks)} tasks", flush=True)
        run_tasks(tasks, processes, memory_gb, threads)
    tasks = [task for plan in plans for task in plan[2]]
    print(f"evaluation: {len(tasks)} tasks", flush=True)
    tables = defaultdict(list)
    for rows in run_tasks(tasks, processes, memory_gb, threads):
        for name, table_rows in rows.items():
            tables[name] += table_rows
    write_tables(tables, experiment.tables)


def plan_dataset(dataset, experiment, worker):
    """Tasks of one dataset: uncached stage 1 fits, uncached shuffle groups, and every scope's evaluation.

    Args:
        dataset: Dataset name.
        experiment: The Experiment.
        worker: The Experiment as the tasks run it (threads per process).

    Returns:
        Lists of stage 1, shuffle and evaluation Tasks.
    """
    data = load(dataset)
    data_gb = loaded_gb(data.X.nnz)
    expensive = list(dict.fromkeys(method.clustering.base if isinstance(method.clustering, RandomControl)
                                   else method.clustering for method in experiment.methods))
    expensive = [clustering for clustering in expensive if not isinstance(clustering, CHEAP_CLUSTERINGS)]
    fits, evaluations = [], []
    for index, (scope, train, _) in enumerate(scopes(data.y, experiment.n_folds, experiment.seed)):
        kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
        d_max = int(np.bincount(data.feature_axes[kept][:, 0]).max())
        for clustering in expensive:
            directory = cache.clustering_folder(dataset, scope, train, clustering, experiment.prevalence_settings)
            if not (directory / "labels.npz").exists():
                memory = stage1_gb(clustering, data_gb, d_max, within_edges(data, clustering, experiment))
                # Ward and PC1 peaks follow their model closely; other fits learn from the cohort's finished fits
                key = None if isinstance(clustering, (SquaredWard, LatentComponentJoin)) else (dataset, clustering)
                fits.append(Task(memory, key, fit_task, (dataset, index, clustering, worker)))
        evaluations.append(Task(evaluation_gb(len(data.y), len(kept)), (dataset, "evaluation"), evaluation_task,
                                (dataset, index, worker)))
    shuffles = [Task(evaluation_gb(len(data.y), len(kept)), (dataset, "shuffles"), shuffle_task,
                     (dataset, group, worker))
                for group in method_groups(experiment.methods)
                if any(not (shuffle_folder(data, method, experiment) / "counts.npy").exists() for method in group)]
    return fits, shuffles, evaluations


def method_groups(methods):
    """Methods sharing stage 1 and the test, which share their shuffled evidence (as in runner.discovery_rows).

    Args:
        methods: The experiment's methods.

    Returns:
        List of method tuples.
    """
    groups = defaultdict(list)
    for method in methods:
        groups[method.clustering, method.level, method.aggregation, method.test].append(method)
    return [tuple(group) for group in groups.values()]


def loaded_gb(nnz):
    """Memory of a loaded cohort and its prevalence-filtered copy (GB).

    Args:
        nnz: Nonzero values of the cohort.

    Returns:
        Estimate in GB.
    """
    return .6 + 2.5e-8 * nnz


def stage1_gb(clustering, data_gb, d_max, edges):
    """Padded peak-memory estimate of one stage 1 fit (GB).

    Args:
        clustering: The clustering.
        data_gb: Memory of the loaded cohort.
        d_max: Features of the largest bacterium in this scope.
        edges: Within-bacterium phi edges of the cohort (None if unknown).

    Returns:
        Estimate in GB.
    """
    if isinstance(clustering, SquaredWard):
        extra = 4e-9 * d_max ** 2  # condensed distances of the largest bacterium (merged in place)
    elif isinstance(clustering, (LatentComponentJoin, ClusterMerge)):
        extra = 7e-5 * d_max  # neighbour sets and the merge heap
    elif isinstance(clustering, BacteriumJoin) and edges is not None:
        extra = 6e-8 * edges  # edge arrays and the Leiden graph of the largest component
    else:
        extra = UNMEASURED_GB
    return PADDING * (data_gb + extra)


def evaluation_gb(n_samples, n_features):
    """Padded peak-memory estimate of a shuffle or evaluation task (GB): cluster matrices, ranks and medoid batches.

    Args:
        n_samples: Samples of the cohort.
        n_features: Prevalence-kept features.

    Returns:
        Estimate in GB.
    """
    return PADDING * (2 + 4 * 8e-9 * n_samples * n_features)  # four dense copies of the data


def within_edges(data, clustering, experiment):
    """Within-bacterium phi edges recorded by a cached full-data fit of Bernoulli-join - bacteria, if any.

    Args:
        data: The Dataset.
        clustering: The clustering (only BacteriumJoin has edges).
        experiment: The Experiment.

    Returns:
        Number of edges, or None.
    """
    if not isinstance(clustering, BacteriumJoin):
        return None
    directory = cache.clustering_folder(data.name, "full", np.arange(len(data.y)), clustering,
                                        experiment.prevalence_settings)
    info = directory / "info.json"
    return json.loads(info.read_text())["n_edges_requested"] if info.exists() else None


def run_tasks(tasks, processes, memory_gb, threads):
    """Run tasks in fresh processes, largest memory first, within the memory budget.

    A task starts only while the running tasks' reservations plus its own are at most memory_gb (or when nothing
    else runs). Smaller tasks fill the remaining budget while a larger one waits. A task reserves its model
    estimate until a task with the same key (dataset and kind) has finished; then it reserves that peak, padded.

    Args:
        tasks: List of Tasks.
        processes: Largest number of tasks running at once.
        memory_gb: Memory budget.
        threads: Native threads per process.

    Returns:
        The tasks' results, in task order.
    """
    measured = {}  # largest peak so far per task key (same dataset and kind)

    def estimate(index):
        """The model's estimate until a task with the same key has finished, then its padded measured peak."""
        key = tasks[index].key
        return PADDING * measured[key] if key is not None and key in measured else tasks[index].memory_gb

    pending = list(range(len(tasks)))
    results, running = [None] * len(tasks), {}
    start = time.time()
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn"), initializer=limit_threads,
                             initargs=(threads,), max_tasks_per_child=1) as pool:
        while pending or running:
            used = sum(reserved for _, reserved in running.values())
            for index in sorted(pending, key=lambda index: -estimate(index)):
                reserve = estimate(index)
                if len(running) < processes and (used + reserve <= memory_gb or not running):
                    running[pool.submit(tasks[index].function, *tasks[index].args)] = (index, reserve)
                    used += reserve
                    pending.remove(index)
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                index, reserve = running.pop(future)
                results[index], report = future.result()
                measured[tasks[index].key] = max(measured.get(tasks[index].key, 0), report["peak_gb"])
                print(f"[{(time.time() - start) / 60:.1f} min] {len(tasks) - len(pending) - len(running)}/{len(tasks)} "
                      f"{report['task']}: {report['minutes']:.1f} min, peak {report['peak_gb']:.1f} GB "
                      f"(reserved {reserve:.1f})", flush=True)
    return results


def limit_threads(threads):
    """Worker initializer: limit the native math libraries to this process's share of the cores.

    Args:
        threads: Number of threads.
    """
    THREAD_LIMITS.append(threadpool_limits(limits=threads))


def report(task, start):
    """Name, wall time and peak memory of a finished task (each task runs in its own process).

    Args:
        task: Task description.
        start: Start time (time.time()).

    Returns:
        Dict for the progress log.
    """
    return dict(task=task, minutes=(time.time() - start) / 60,
                peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2)


def scope_data(dataset, scope_index, experiment):
    """Load a dataset and one of its scopes, with the prevalence-kept features of the scope's training rows.

    Args:
        dataset: Dataset name.
        scope_index: Position in runner.scopes (the last one is the full data).
        experiment: The Experiment.

    Returns:
        data, scope, train, valid, kept.
    """
    data = load(dataset)
    scope, train, valid = scopes(data.y, experiment.n_folds, experiment.seed)[scope_index]
    kept = prevalence_filter(data.X[train], experiment.prevalence, experiment.min_samples)
    return data, scope, train, valid, kept


def fit_task(dataset, scope_index, clustering, experiment):
    """Phase 1: fit one clustering on one scope's training rows, into the cache.

    Args:
        dataset: Dataset name.
        scope_index: Position in runner.scopes.
        clustering: The clustering.
        experiment: The Experiment (worker threads).

    Returns:
        None, progress report.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, scope_index, experiment)
    fit_clusters(data, scope, train, kept, clustering, FeatureContext(axes=data.feature_axes[kept]), experiment)
    return None, report(f"{dataset}/{scope} {type(clustering).__name__}", start)


def shuffle_task(dataset, methods, experiment):
    """Phase 2: discovery counts on label shuffles of one method group on the full data, into the cache.

    Args:
        dataset: Dataset name.
        methods: Methods sharing stage 1 and the test.
        experiment: The Experiment (worker threads).

    Returns:
        None, progress report.
    """
    start = time.time()
    data, scope, train, _, kept = scope_data(dataset, -1, experiment)
    method = methods[0]
    labels, _ = fit_clusters(data, scope, train, kept, method.clustering, FeatureContext(axes=data.feature_axes[kept]),
                             experiment)
    Z, ids = represent(data.X[:, kept].tocsr(), labels[:, method.level], train, method.aggregation)
    shuffled_counts(data, methods, Z, ids, experiment)
    return None, report(f"{dataset}/full shuffles {method.name}", start)


def evaluation_task(dataset, scope_index, experiment):
    """Phase 3: every method on one scope (stage 1 and shuffle counts come from the cache).

    Args:
        dataset: Dataset name.
        scope_index: Position in runner.scopes.
        experiment: The Experiment (worker threads).

    Returns:
        Dict table name -> rows, progress report.
    """
    start = time.time()
    data, scope, train, valid, _ = scope_data(dataset, scope_index, experiment)
    return scope_rows(data, scope, train, valid, experiment), report(f"{dataset}/{scope} evaluation", start)
