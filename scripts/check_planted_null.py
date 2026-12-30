"""E26 check: in the scoring, the null distributions of the new methods come from shuffles of the unplanted abundances. Here they are
recomputed for single lists from the abundances with the signal, as in real use, and the resulting gene lists are compared.

    python -m scripts.check_planted_null --datasets ZellerG_2014 --lists 2 --processes 40
"""
import argparse

import numpy as np
import pandas as pd
from scipy import sparse

from datasets.loading import load
from evaluation.levels import level_scores
from experiments.level_errors import SHARED, planted_species
from experiments.level_methods import (CANDIDATES, EXPERIMENT, PLANTED, STRENGTHS, candidate_lists, centred_labels, load_list, null_distributions,
                                       prepare, prepare_candidates)
from methods.statistical_tests import factor_loadings, mann_whitney_exact


def plant_in_cohort(cell, index, processes):
    """Replace p-values, signs and loadings of the planted species by those of the abundances with the signal, for every shuffle.

    Args:
        cell, index: The list.
        processes: Threads of the exact test.
    """
    labels = np.vstack([load(SHARED["dataset"]).y, SHARED["Y"]])
    kind, strength = PLANTED[cell]
    for genes, values, columns, _ in planted_species(kind, index, *STRENGTHS[strength]):
        loadings, ranks = factor_loadings(values)
        SHARED["loadings"][genes], SHARED["signs"][:, genes] = loadings, np.sign(centred_labels(labels) @ ranks)
        SHARED["P"][:, genes[columns]] = mann_whitney_exact(sparse.csc_matrix(values[:, columns]), workers=processes)(labels)


def compare(dataset, cell, index, processes):
    """One list with both null distributions.

    Args:
        dataset, cell, index: The list.
        processes: Workers.

    Returns:
        One dict per method: genes reported with either null, their overlap (Jaccard), recall and FDP at r = 0.7.
    """
    p, associated, truth, _, clusters, _ = load_list(cell, index, clusters=True)
    names = ("P", "signs", "loadings", "sal", "null_bins", "null_counts", "chance", "tree_chance")
    before = {name: SHARED[name] for name in names}
    lists = {"approximate": candidate_lists(cell, index, p, clusters, CANDIDATES)}
    SHARED.update({name: before[name].copy() for name in ("P", "signs", "loadings")}, sal=clusters)
    plant_in_cohort(cell, index, processes)
    null_distributions(processes, f"{dataset}, {cell}, {index}")
    lists["exact"] = candidate_lists(cell, index, p, clusters, CANDIDATES)
    SHARED.update(before)
    rows, units = [], SHARED["levels"]["main"]["r = 0.7"]
    for method in CANDIDATES:
        a, b = lists["approximate"][method], lists["exact"][method]
        row = dict(dataset=dataset, cell=cell, list=index, method=method, overlap=np.sum(a & b) / max(1, np.sum(a | b)) if (a | b).any() else 1.)
        for name, found in (("approximate", a), ("exact", b)):
            row.update({f"genes, {name}": found.sum(), f"recall, {name}": found[truth].mean(), f"fdp, {name}": level_scores(found, associated, units)["fdp"]})
        rows.append(row)
    return rows


def main():
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--lists", type=int, default=2)
    parser.add_argument("--processes", type=int, default=9)
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, args.processes, clusters=True)
        prepare_candidates(dataset, args.processes)
        rows = [row for index in range(args.lists) for cell in PLANTED for row in compare(dataset, cell, index, args.processes)]
        table = pd.DataFrame(rows)
        table.to_csv(EXPERIMENT.tables / f"planted_null_check_{dataset}.csv", index=False)
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
