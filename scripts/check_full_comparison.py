"""Checks of E27's scores against the saved results of E22, E24 and E26 (docs/research_log.md, E27).

    python -m scripts.check_full_comparison --datasets JoS_2022 --sets 37
"""
import argparse

import numpy as np
import pandas as pd

from experiments import cohort_power, discovery_redundancy, level_methods
from experiments.full_comparison import (KS, LEVELS, MAIN_Q, METHODS, NOTHING, NOWHERE, REAL, REPLICATION_COHORTS, SETS_PER_FILE,
                                         data_set, nested_lists, read_lists, result_file, slug)
from experiments.full_comparison_data import PLANTED_COHORTS, prepare
from experiments.global_null import N_SHUFFLES
from experiments.level_methods import N_LISTS, PLANTED

E24_NAMES = {"BH": "Identity", "TreeBH species → gene": "Bacteria collapse", "TreeBH, SAL": "Signed average ρ² r = 0.7"}


def scores_of(dataset, cell, n_sets):
    """The saved counts of one cell."""
    with np.load(result_file(dataset, slug(cell), n_sets)) as saved:
        return {name: saved[name] for name in ("counts", "T", "inside")}


def against_e26(dataset, n_sets):
    """Largest difference to E26 in R, V and gene recall at q = 0.10, over the shared data sets, methods and levels."""
    tag = "baselines" if dataset in level_methods.DEVELOPMENT else "confirmation"  # E26 saved the two groups of cohorts apart
    errors = pd.read_csv(level_methods.PARTS / f"{dataset}_errors_{tag}.csv.gz")
    power = pd.read_csv(level_methods.PARTS / f"{dataset}_power_{tag}.csv.gz")
    n, worst, compared = min(n_sets, N_LISTS), 0, 0
    for cell in (*PLANTED, NOTHING):
        new = scores_of(dataset, cell, n_sets)
        for m, method in enumerate(METHODS):
            for level, old_level, family in (("gene", "gene", "main"), ("species", "species", "main"), ("cluster, complete", "r = 0.7", "main"),
                                             ("cluster, average", "r = 0.7", "average linkage")):
                rows = errors[(errors.cell == cell) & (errors.method == method) & (errors.level == old_level) & (errors.family == family)]
                rows = rows.set_index("list").loc[np.arange(n)] if len(rows) else None
                if rows is None:
                    continue
                for column, name in enumerate(("R", "V")):
                    worst = max(worst, np.abs(new["counts"][:n, m, LEVELS.index(level), column, MAIN_Q] - rows[name].to_numpy()).max())
                    compared += n
            if cell != NOTHING:
                recall = new["counts"][:n, m, 0, 2, MAIN_Q] / new["T"][:n, 0]
                rows = power[(power.cell == cell) & (power.method == method)].set_index("list").loc[np.arange(n)]
                worst = max(worst, np.abs(recall - rows.recall.to_numpy()).max())
                compared += n
    return worst, compared


def against_e24(dataset, n_sets):
    """Largest difference to E24 in recall and unconfirmed share (genes, Mann-Whitney, q = 0.10)."""
    old = pd.read_csv(cohort_power.EXPERIMENT.tables / "scores.csv")
    old = old[(old.dataset == dataset) & (old.true_list == cohort_power.MAIN) & (old.test == cohort_power.MW) & (old.q == .10)].set_index("method")
    with np.load(result_file(dataset, "replicated", n_sets)) as saved:
        counts, T = saved["counts"], saved["T"]
    worst = 0
    for method, name in E24_NAMES.items():
        reported, found = counts[METHODS.index(method), 0, :2, MAIN_Q]
        worst = max(worst, abs(found / T[0] - old.recall[name]), abs(1 - found / reported - old.fdp[name]) if reported else 0)
    return worst


def against_e22(dataset, n_sets):
    """Difference to E22 in the redundancy of BH's Top-20 genes on the real labels (four metrics)."""
    old = pd.read_csv(discovery_redundancy.EXPERIMENT.tables / "redundancy.csv")
    old = old[(old.dataset == dataset) & (old.method == "Identity") & (old.test == cohort_power.MW) & (old.K == 20)]
    if old.empty:
        return np.nan
    with np.load(result_file(dataset, f"redundancy_{REAL}", n_sets)) as saved:
        new = saved["values"][0, 0, 0, KS.index(20)]
    return np.abs(new - old.set_index("metric").real[list(discovery_redundancy.REDUNDANCY)].to_numpy()).max()


def main():
    """Command line: print every check of every cohort."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--sets", type=int, default=N_SHUFFLES)
    args = parser.parse_args()
    for dataset in args.datasets:
        checks = {}
        if dataset in PLANTED_COHORTS:
            checks["E26, largest difference (values compared)"] = against_e26(dataset, args.sets)
        if dataset in REPLICATION_COHORTS:
            checks["E24, largest difference"] = against_e24(dataset, args.sets)
        checks["E22, largest difference"] = against_e22(dataset, args.sets)
        # Nothing planted: every reported unit is false, and the FDR is the share of non-empty lists at every level
        nothing = scores_of(dataset, NOTHING, args.sets)["counts"][:, :, :, :, MAIN_Q]
        checks["nothing planted, V = R"] = bool(np.array_equal(nothing[:, :, :, 0], nothing[:, :, :, 1]))
        # One list, made again and compared with the saved one
        prepare(dataset, 2)
        for cell, index in ((REAL, 0), (NOTHING, SETS_PER_FILE - 1)):
            saved = list(read_lists(dataset, cell, 0))[index]
            again = nested_lists(*data_set(cell, index))
            checks[f"{cell}, list made again"] = all(np.array_equal(genes, np.flatnonzero(first != NOWHERE)) and np.array_equal(first_q, first[genes])
                                                     for (genes, first_q), first in zip(saved, again))
        print(dataset, *[f"{name}: {value}" for name, value in checks.items()], sep="\n  ", flush=True)


if __name__ == "__main__":
    main()
