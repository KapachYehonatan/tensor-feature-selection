"""E25: units of genes between the single gene and the species, defined in a reference cohort without its labels.

Two genes of a species share a unit at level r if complete linkage on 1 - rho (Spearman, reference cohort) puts them
together at height 1 - r, so every two genes of a unit correlate at least r there. The units are nested over r and do not
depend on the cohort being tested. The same with average linkage (mean rho >= r) is kept for the sensitivity checks.

Spec: docs/research_log.md, E25; definitions: docs/problem_definition.md.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import argparse
import gzip
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from datasets.loading import INPUTS, load
from experiments import grouped_testing
from methods.clustering.aggregation import cluster_members, standardized_ranks
from methods.preprocessing import prevalence_filter

FIVE = ("JoS_2022", "WirbelJ_2018", "YachidaS_2019", "YuJ_2015", "ZellerG_2014")  # the cohorts E25 may score
REFERENCES = ("JieZ_2017", "QinJ_2012")  # main and sensitivity reference; their labels are never read into an analysis
R_LEVELS = (.9, .7, .5)
LINKAGES = ("complete", "average")
LARGE = 15000  # species above this size are fitted a few at a time (memory: 16 d^2 / 2 bytes)
EXPERIMENT = replace(grouped_testing.EXPERIMENT, name="discovery_levels", workers=2)
UNITS = Path(__file__).resolve().parents[1] / "cache" / "reference_units"


def tested_genes(dataset):
    """The genes of one cohort that pass the prevalence filter, with a name shared by all cohorts.

    Args:
        dataset: Dataset name.

    Returns:
        X (samples × genes, csc), gene ids (hash of "species|gene"), species index per gene.
    """
    data = load(dataset)
    kept = prevalence_filter(data.X, EXPERIMENT.prevalence, EXPERIMENT.min_samples)
    axes = data.feature_axes[kept]
    species, genes = [np.array(gzip.open(INPUTS / dataset / f"{axis}.txt.gz", "rt").read().split(), dtype=object)
                      for axis in ("bacteria", "genes")]
    ids = pd.util.hash_array(species[axes[:, 0]] + "|" + genes[axes[:, 1]])
    return data.X[:, kept].tocsc(), ids, np.unique(axes[:, 0], return_inverse=True)[1]


def correlation_units(values, levels=R_LEVELS, linkages=LINKAGES, block=2000):
    """Units of one species: linkage on 1 - rho, cut at 1 - r.

    Args:
        values: Samples × genes, dense, no constant column.
        levels: Correlations r.
        linkages: scipy linkage methods.
        block: Genes whose correlations are computed at once.

    Returns:
        Labels, genes × linkages × levels.
    """
    U = (standardized_ranks(values) / np.sqrt(len(values))).astype(np.float32)
    d = U.shape[1]
    if d == 1:
        return np.zeros((1, len(linkages), len(levels)), dtype=np.int64)
    condensed, position = np.empty(d * (d - 1) // 2), 0
    for start in range(0, d, block):
        rho = U[:, start:start + block].T @ U[:, start:]
        for i in range(len(rho)):
            row = 1 - rho[i, i + 1:]
            condensed[position:position + len(row)] = np.maximum(row, 0)
            position += len(row)
    trees = [linkage(condensed, method) for method in linkages]
    return np.stack([np.column_stack([fcluster(tree, 1 - r + 1e-6, "distance") for r in levels]) for tree in trees], axis=1)


def species_task(task):
    """correlation_units of one species, with its position (for the process pool)."""
    position, values = task
    start = time.time()
    labels = correlation_units(values)
    if values.shape[1] > LARGE:
        print(f"species {position}: {values.shape[1]:,} genes, {time.time() - start:.0f} s", flush=True)
    return position, labels


def reference_units(reference, processes, cohorts=FIVE, suffix=""):
    """Fit and save the units of one reference cohort, for the genes that at least one of the tested cohorts holds.

    Args:
        reference: Reference cohort.
        processes: Species fitted at once (a quarter of it for the large ones).
        cohorts: The tested cohorts.
        suffix: End of the file name, for other cohorts than FIVE.
    """
    start = time.time()
    X, ids, species = tested_genes(reference)
    wanted = np.unique(np.concatenate([tested_genes(dataset)[1] for dataset in cohorts if dataset != reference]))
    keep = np.isin(ids, wanted)
    X, ids, species = X[:, keep], ids[keep], species[keep]
    members = cluster_members(species)[1]
    labels = np.empty((len(ids), len(LINKAGES), len(R_LEVELS)), dtype=np.int64)
    print(f"{reference}: {len(ids):,} genes, {len(members)} species, largest {max(map(len, members)):,}", flush=True)
    for large, workers in ((False, processes), (True, max(1, processes // 6))):
        tasks = [(k, X[:, genes].toarray()) for k, genes in enumerate(members) if (len(genes) > LARGE) == large]
        tasks.sort(key=lambda task: -task[1].shape[1])
        with ProcessPoolExecutor(workers) as pool:
            for k, local in pool.map(species_task, tasks):
                labels[members[k]] = local
    # One label per (species, local unit)
    units = {method: np.column_stack([pd.factorize(species * 10**7 + labels[:, m, level])[0]
                                      for level in range(len(R_LEVELS))]) for m, method in enumerate(LINKAGES)}
    np.savez(UNITS / f"{reference}{suffix}.npz", gene_ids=ids, species=species, levels=R_LEVELS, **units)
    print(f"{reference}: units {[units[m].max(axis=0) + 1 for m in LINKAGES]}, {time.time() - start:.0f} s", flush=True)


def discovery_levels(gene_ids, species, reference=REFERENCES[0], method="complete", suffix=""):
    """The nested family of levels for the genes of one tested cohort: gene, r = 0.9, 0.7, 0.5, species.

    Args:
        gene_ids: Gene ids of the tested cohort (tested_genes).
        species: Species index per gene.
        reference: Reference cohort.
        method: "complete" or "average" linkage.
        suffix: End of the file name (reference_units).

    Returns:
        Dict level name -> unit 0..U-1 per gene, and the mask of the genes the reference cohort holds. A gene it does
        not hold is a unit of its own below the species level.
    """
    with np.load(UNITS / f"{reference}{suffix}.npz") as saved:
        position = pd.Index(saved["gene_ids"]).get_indexer(gene_ids)
        units = saved[method]
    held = position >= 0
    levels = {"gene": np.arange(len(gene_ids))}
    for column, r in enumerate(R_LEVELS):
        names = np.where(held, units[position, column], units.max() + 1 + np.arange(len(gene_ids)))
        levels[f"r = {r}"] = np.unique(names, return_inverse=True)[1]
    levels["species"] = np.unique(species, return_inverse=True)[1]
    return levels, held


def main():
    """Command line: fit the units of the reference cohorts that are missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", nargs="+", default=REFERENCES)
    parser.add_argument("--processes", type=int, default=24)
    args = parser.parse_args()
    UNITS.mkdir(parents=True, exist_ok=True)
    for reference in args.references:
        if not (UNITS / f"{reference}.npz").exists():
            reference_units(reference, args.processes)


if __name__ == "__main__":
    main()
