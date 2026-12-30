"""E27, steps 1 and 2: the slow data of the combined comparison, saved once and reused by every later step.

Step 1: the exact Mann-Whitney p-value of every gene under the real labels and all 999 shuffles. Step 2: the planted data
sets of shuffles 201 to 999, saved beside those of E26 (shuffles 1 to 200), with the same signals, seeds and test.

    python -m experiments.full_comparison_data --datasets JoS_2022 --p-values
    python -m experiments.full_comparison_data --datasets JoS_2022 --plant

Everything is saved per cohort (p-values) or per data set (signals), so a stopped run continues where it was.
Spec: docs/research_log.md, E27.
"""
from dataclasses import replace
import argparse
import os
import time

import numpy as np
from scipy import sparse

from datasets.loading import load
from evaluation.correction import label_permutations
from experiments import level_methods, reference_units
from experiments.cache import CACHE
from experiments.global_null import N_SHUFFLES, SEED
from experiments.level_errors import SHARED, planted_species
from experiments.level_methods import CONFIRM_PLANTED, CONFIRM_REAL, DEVELOPMENT, NOTHING, PLANTED, STRENGTHS, in_parallel, list_file
from experiments.reference_units import tested_genes
from methods.clustering.agglomerative import average_levels
from methods.clustering.aggregation import standardized_ranks
from methods.statistical_tests import mann_whitney_exact, pooled_ranks

EXPERIMENT = replace(reference_units.EXPERIMENT, name="full_comparison", workers=1)
SAME_STUDY = "MetaCardis_2020_a_IHD"  # the second cohort of the MetaCardis study, left out of E27
PLANTED_COHORTS = tuple(name for name in (*DEVELOPMENT, *CONFIRM_PLANTED) if name != SAME_STUDY)
REAL_COHORTS = (*PLANTED_COHORTS, *CONFIRM_REAL)
LABEL_P = CACHE / "label_p"  # one file per cohort: label sets (row 0 the real labels, then the shuffles) × genes
SAL_LEVELS = (.5, .7, .9)  # r of the refitted SAL clusters; the methods use 0.7
BATCH = 100  # label sets tested at once


def save_p_values(dataset, workers):
    """Step 1: the p-values under all 1,000 label sets of one cohort. The rows of E26 are copied, and two are recomputed as a check.

    Args:
        dataset: Dataset name.
        workers: Threads of the exact test.
    """
    file = LABEL_P / f"{dataset}.npy"
    if file.exists():
        return
    start = time.time()
    y, test = load(dataset).y, mann_whitney_exact(tested_genes(dataset)[0], workers=workers)
    labels = np.vstack([y, label_permutations(y, dataset + "/full_data", N_SHUFFLES, SEED)])
    saved = np.load(level_methods.PARTS / f"{dataset}_p.npy", mmap_mode="r")
    known = len(saved)
    assert np.array_equal(test(labels[[0, known - 1]]), saved[[0, known - 1]]), f"{dataset}: the p-values differ from E26"
    partial = file.with_suffix(f".{os.getpid()}.npy")
    P = np.lib.format.open_memmap(partial, mode="w+", dtype=saved.dtype, shape=(len(labels), saved.shape[1]))
    P[:known] = saved
    for first in range(known, len(labels), BATCH):
        P[first:first + BATCH] = test(labels[first:first + BATCH])
    P.flush()
    partial.rename(file)
    print(f"{dataset}: p-values of {P.shape[1]:,} genes under {len(labels):,} label sets, {time.time() - start:.0f} s", flush=True)


def prepare(dataset, workers):
    """Fill SHARED with one cohort as in E26, but with the p-values and labels of all 999 shuffles.

    Args:
        dataset: Dataset name.
        workers: Threads.
    """
    level_methods.prepare(dataset, workers, clusters=True)
    P = np.load(LABEL_P / f"{dataset}.npy", mmap_mode="r")
    SHARED.update(P=P, Y=label_permutations(load(dataset).y, dataset + "/full_data", N_SHUFFLES, SEED))


def plant_task(task):
    """Plant one signal and save what is slow to compute: the planted genes with their p-values and observed effects, and the refitted SAL
    clusters of the planted species. Nothing is done if the file is there already.

    Args:
        task: (cell, index of the shuffle).
    """
    cell, index = task
    file = list_file(SHARED["dataset"], cell, index)
    if file.exists():
        return
    kind, strength = PLANTED[cell]
    y, parts, offset = SHARED["Y"][index], [], 0
    cases = y == 1
    for genes, values, columns, _ in planted_species(kind, index, *STRENGTHS[strength]):
        planted = values[:, columns]
        Z = sparse.csc_matrix(planted)
        p = mann_whitney_exact(Z, workers=1)(y[None])[0]
        # Observed effects, positive if higher in cases
        auroc = pooled_ranks(Z, 1)[0].T @ (y - y.mean()) / (cases.sum() * (~cases).sum())
        prevalence = (planted[cases] > 0).mean(axis=0) - (planted[~cases] > 0).mean(axis=0)
        # Planting changes the correlations: refit the clusters of this species
        clusters = average_levels(standardized_ranks(values) / np.sqrt(len(values)), SAL_LEVELS, signed=True)
        parts.append((genes[columns], p, auroc, prevalence, genes, offset + clusters))
        offset += len(genes) + 1
    signal, p, auroc, prevalence, refitted, clusters = (np.concatenate(column) for column in zip(*parts))
    # In the order of the genes, as in E26
    order, by_gene = np.argsort(signal), np.argsort(refitted)
    signal, p, auroc, prevalence, refitted, clusters = signal[order], p[order], auroc[order], prevalence[order], refitted[by_gene], clusters[by_gene]
    partial = file.with_suffix(f".{os.getpid()}.npz")
    np.savez(partial, signal=signal.astype(np.int32), p=p, auroc_deviation=auroc.astype(np.float32),
             prevalence_difference=prevalence.astype(np.float32), refitted=refitted.astype(np.int32),
             **{sal_key(r): clusters[:, column].astype(np.int32) for column, r in enumerate(SAL_LEVELS)})
    partial.rename(file)


def sal_key(r):
    """Name of the SAL clusters at level r in a saved data set ("sal" at 0.7, as in E26)."""
    return "sal" if r == .7 else f"sal_{r}"


def plant_cohort(dataset, processes, n_sets):
    """Step 2: plant and save the data sets of one cohort. No method is run.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
        n_sets: Data sets per cell, counted from the first shuffle.
    """
    prepare(dataset, processes)
    (level_methods.LISTS / dataset).mkdir(parents=True, exist_ok=True)
    mann_whitney_exact(SHARED["X"][:, :10], workers=1)(SHARED["Y"][:1])  # the workers inherit the exact tables
    tasks = [(cell, k) for k in range(n_sets) for cell in PLANTED if not list_file(dataset, cell, k).exists()]
    in_parallel(plant_task, tasks, processes, f"{dataset} plant")


def load_set(cell, index):
    """The p-values, truth and SAL clusters of one data set.

    Args:
        cell: A planted cell, or NOTHING.
        index: Position of the label shuffle.

    Returns:
        p-value per gene, mask of the planted genes, SAL cluster 0..m-1 per gene.
    """
    p, truth, sal = SHARED["P"][1 + index].copy(), np.zeros(SHARED["P"].shape[1], dtype=bool), SHARED["sal"]
    if cell == NOTHING:
        return p, truth, sal
    with np.load(list_file(SHARED["dataset"], cell, index)) as saved:
        p[saved["signal"]], truth[saved["signal"]] = saved["p"], True
        sal = sal.copy()
        sal[saved["refitted"]] = sal.max() + 1 + saved["sal"]
    return p, truth, np.unique(sal, return_inverse=True)[1]


def main():
    """Command line: p-values or planted data sets."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=REAL_COHORTS, choices=REAL_COHORTS)
    parser.add_argument("--p-values", action="store_true")
    parser.add_argument("--plant", action="store_true")
    parser.add_argument("--processes", type=int, default=24)
    parser.add_argument("--sets", type=int, default=N_SHUFFLES, help="Data sets per cell.")
    args = parser.parse_args()
    LABEL_P.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        if args.p_values:
            save_p_values(dataset, args.processes)
        if args.plant and dataset in PLANTED_COHORTS:
            plant_cohort(dataset, args.processes, args.sets)


if __name__ == "__main__":
    main()
