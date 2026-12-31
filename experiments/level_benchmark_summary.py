"""E29: tables and figures from the counts saved by experiments/level_benchmark.py.

    python -m experiments.level_benchmark_summary

Every number is first a mean over the data sets of one cohort, then a mean (scenarios A and C) or median (B) over the cohorts. Actual values only, never
ratios to a baseline. Definitions: docs/stages/3_test.md; spec: docs/research_log.md, E29.
"""
from dataclasses import replace
import argparse

import numpy as np
import pandas as pd

from datasets.acquisition.flat_tables import COHORTS
from evaluation.levels import rsp
from experiments.full_comparison import QS, REPLICATION_COHORTS
from experiments.full_comparison_summary import BETAS, curve, ratio
from experiments.global_null import ALPHA
from experiments.level_benchmark import CELLS, EXPERIMENT, LEVELS, LINKED, METHODS, N_SETS, PC_SHARE, TARGET, UNTOUCHED, cell_slug, result_file, scored_levels, step_file
from reporting.plots import plot_planted_tradeoff, plot_power_against_error, plot_real_against_shuffled, plot_replicated_panels

NOTHING = "nothing planted"
SHARE_BINS = (0, .05, .1, .2, .5, 1)  # share of a target's genes that changed
SMALL = round(1 / PC_SHARE)  # units of at most this many genes: the partial conjunction over genes is Simes
LISTS = {"flat": "replicated total", "genes": "replicated gene"}  # the two lists of scenario C
MAIN = {name: name for name in ("Flat + BH", "TreeBH", "TreeBH + SAL")}  # methods in the figures; the tables have all
LEVEL_NAMES = {"species": "Species", "pathway": "Pathways", "pfam": "Pfams"}
UNITS = {"species": "species", "pathway": "pathways", "pfam": "Pfams"}  # inside a sentence


def cell_name(cell):
    """Name of a planted cell in the tables. The bloom has this name at the levels where nothing is a target."""
    return f"{cell[1]}, {cell[2]}"


def tidy(columns, **keys):
    """One row per method and q.

    Args:
        columns: Dict measure -> METHODS × QS.
        keys: Constant columns.

    Returns:
        DataFrame.
    """
    index = pd.MultiIndex.from_product([METHODS, QS], names=["method", "q"])
    return pd.DataFrame({name: np.ravel(values) for name, values in columns.items()}, index=index).reset_index().assign(**keys)


def planted_measures(counts, below, units):
    """Scenario A for one cohort and cell.

    Args:
        counts: Reported units, data sets × METHODS × QS × kinds (untouched, linked, target).
        below: Reported units with less than PC_SHARE of their genes changed, data sets × METHODS × QS.
        units: Units of every kind, data sets × kinds.

    Returns:
        Dict measure -> METHODS × QS, means over the data sets. fdr_all: untouched / all reported units, the FDR that BH controls; fdr: untouched /
        (untouched + targets) among the reported units; strict_fdr: linked units also count as false; share_fdr: units with less than PC_SHARE of their genes changed count as false, targets included, and all others as true; power: targets reported / targets; linked, untouched: share of these units reported; reported: number of units.
    """
    counts, units = counts.astype(float), units[:, None, None].astype(float)
    share = lambda kind: (counts[..., kind] / np.where(units[..., kind] > 0, units[..., kind], np.nan))
    false, linked, true = (counts[..., kind] for kind in (UNTOUCHED, LINKED, TARGET))
    mean = lambda values: np.where(np.isnan(values).all(axis=0), np.nan, np.nansum(values, axis=0) / np.maximum((~np.isnan(values)).sum(axis=0), 1))
    return dict(power=mean(share(TARGET)), fdr_all=(false / np.maximum(counts.sum(axis=-1), 1)).mean(axis=0), share_fdr=(below / np.maximum(counts.sum(axis=-1), 1)).mean(axis=0), fdr=(false / np.maximum(false + true, 1)).mean(axis=0), strict_fdr=((false + linked) / np.maximum(counts.sum(axis=-1), 1)).mean(axis=0),
                linked=mean(share(LINKED)), untouched=mean(share(UNTOUCHED)), reported=counts.sum(axis=-1).mean(axis=0), any=(counts.sum(axis=-1) > 0).mean(axis=0))


def power_by_share(target_shares, target_sizes, target_found):
    """Power of the targets grouped by the share of their genes that changed and by their size: up to SMALL genes, one gene is already PC_SHARE of the unit.

    Args:
        target_shares: Share per target, all data sets of one cell.
        target_sizes: Genes per target.
        target_found: Targets × METHODS × QS.

    Returns:
        DataFrame at q = ALPHA: share (low, high], small, method, targets, power.
    """
    sizes = target_sizes <= SMALL
    bins, rows = np.digitize(target_shares, SHARE_BINS[1:-1], right=True), []
    for k, small in sorted(set(zip(bins.tolist(), sizes.tolist()))):
        inside = (bins == k) & (sizes == small)
        rows += [dict(low=SHARE_BINS[k], high=SHARE_BINS[k + 1], small=small, method=method, targets=inside.sum(), power=target_found[inside, m, QS.index(ALPHA)].mean()) for m, method in enumerate(METHODS)]
    return pd.DataFrame(rows)


def replicated_measures(reported, checkable, replicated):
    """Scenario C for one cohort and list: the units reported on the real labels against the replicated ones. Only checkable units count.

    Args:
        reported: METHODS × QS × units.
        checkable, replicated: Masks over the units.

    Returns:
        Dict measure -> METHODS × QS: found and unconfirmed (share), n_reported, n_replicated.
    """
    n_reported, hits = reported[..., checkable].sum(axis=-1), reported[..., checkable & replicated].sum(axis=-1)
    total = (checkable & replicated).sum()
    return dict(found=hits / total if total else np.full(hits.shape, np.nan), unconfirmed=1 - hits / np.where(n_reported > 0, n_reported, np.nan),
                n_reported=n_reported, n_replicated=np.full(hits.shape, total))


def replicated_among_best(p, ranked, replicated):
    """Replicated units among the k best units of one list. Units with equal p-values enter together, so only the k at the end of a tie are given.

    Args:
        p: P-values, one per unit.
        ranked, replicated: Masks over the units; only the ranked ones enter.

    Returns:
        k and the replicated units among the k best.
    """
    order = np.flatnonzero(ranked)[np.argsort(p[ranked], kind="stable")]
    last = np.flatnonzero(np.diff(p[order], append=np.inf) > 0)
    return last + 1, np.cumsum(replicated[order])[last]


def cohort_curves(dataset, level, saved):
    """Scenario C for one cohort and level: power and unconfirmed share among the k best checkable units of every method.

    Args:
        dataset, level: The left-out cohort and the discovery level.
        saved: Scores of the real labels (step 4).

    Returns:
        DataFrame: list, method, k, power, unconfirmed, reported (the k best units are all in the list at q = ALPHA).
    """
    rows = []
    with np.load(step_file(dataset, "labels")) as labels:
        p = {method: labels[f"{level}_{evidence}"][0] for method, (evidence, _) in METHODS.items()}
    for name, label in LISTS.items():
        checkable, replicated = saved[f"{name}_checkable"], saved[f"{name}_replicated"]
        for m, method in enumerate(METHODS):
            k, found = replicated_among_best(p[method], checkable, replicated)
            n_reported = (saved["real"][m, QS.index(ALPHA)] & checkable).sum()
            rows.append(pd.DataFrame(dict(list=label.capitalize(), method=method, k=k, power=ratio(found, (checkable & replicated).sum()), unconfirmed=1 - found / k,
                                          reported=k <= n_reported)))
    return pd.concat(rows).assign(dataset=dataset, level=level)


def cohort_tables(datasets, n_sets):
    """All values per cohort.

    Args:
        datasets: Dataset names.
        n_sets: Planted data sets per cell of the run.

    Returns:
        Dict: A, shares, B, C and curves, one DataFrame each.
    """
    tables = {name: [] for name in ("A", "shares", "B", "C", "curves")}
    for dataset in datasets:
        for level in LEVELS:
            with np.load(result_file(dataset, f"{level}_labels", n_sets)) as saved:
                saved = dict(saved)
            keys = dict(dataset=dataset, level=level)
            tables["A"].append(tidy(planted_measures(saved["nothing_counts"], saved["nothing_below"], saved["nothing_units"]), cell=NOTHING, targets=0., linked_units=0., units=len(saved["names"]), **keys))
            RP, SP = saved["reported"][0], saved["reported"][1:]
            larger = saved["sizes"] > SMALL
            tables["B"].append(tidy(dict(RP=RP, RP_larger=saved["real"][..., larger].sum(axis=-1), SP=SP.mean(axis=0), any=(SP > 0).mean(axis=0)), units=len(saved["names"]), units_larger=larger.sum(),
                                    one_gene_enough=1 - larger.mean(), one_cluster_enough=(saved["n_clusters"] <= SMALL).mean(), **keys))
            if dataset in REPLICATION_COHORTS:
                tables["C"] += [tidy(replicated_measures(saved["real"], saved[f"{name}_checkable"], saved[f"{name}_replicated"]), list=label, checkable=saved[f"{name}_checkable"].sum(), **keys)
                                for name, label in LISTS.items()]
                tables["curves"].append(cohort_curves(dataset, level, saved))
        for cell in CELLS:
            for level in scored_levels(cell):
                with np.load(result_file(dataset, f"{level}_from_{cell_slug(cell)}", n_sets)) as saved:
                    saved = dict(saved)
                name = cell_name(cell) if level == cell[0] else "species bloom"
                sizes = dict(zip(("linked_units", "targets"), saved["units"].mean(axis=0)[[LINKED, TARGET]]), units=saved["units"][0].sum())
                measures = planted_measures(saved["counts"], saved["below"], saved["units"])
                if name == "species bloom":  # without targets the two ratios say nothing; the shares of linked and untouched units do
                    measures.update(fdr=np.full_like(measures["fdr"], np.nan), strict_fdr=np.full_like(measures["fdr"], np.nan))
                tables["A"].append(tidy(measures, cell=name, dataset=dataset, level=level, **sizes))
                if level == cell[0]:
                    tables["shares"].append(power_by_share(saved["target_shares"], saved["target_sizes"], saved["target_found"]).assign(cell=name, dataset=dataset, level=level))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items() if parts}


def summary_tables(tables):
    """The main numbers at q = ALPHA over the cohorts.

    Args:
        tables: Output of cohort_tables.

    Returns:
        Dict name -> DataFrame with one column per method: A (means), B (medians), C (means).
    """
    result = {}
    for name, keys, columns, statistic in (("A", ["level", "cell"], ["power", "fdr_all", "fdr", "strict_fdr", "share_fdr", "linked", "untouched", "reported", "any"], "mean"),
                                           ("B", ["level"], ["RP", "RP_larger", "SP", "any"], "median"), ("C", ["level", "list"], ["found", "unconfirmed", "n_reported", "n_replicated"], "mean")):
        if name in tables:
            rows = tables[name][tables[name].q == ALPHA].melt([*keys, "method", "dataset"], columns, "measure")
            result[name] = rows.pivot_table(index=[*keys, "measure"], columns="method", values="value", aggfunc=statistic, sort=False)[list(METHODS)]
    return result


def draw_figures(experiment, tables):
    """Figures in the form of E27 and E28, from the cohort tables only. The FDR is the one that BH controls (fdr_all).

    Args:
        experiment: The Experiment (or its pilot), which gives the folder.
        tables: Output of cohort_tables.
    """
    tables = {name: table[table.method.isin(MAIN)] for name, table in tables.items()}
    A = tables["A"].drop(columns="fdr").rename(columns={"fdr_all": "fdr", "cell": "kind"})
    B = tables["B"]
    curves, columns = {}, {}
    for number, (level, name) in zip(("1", "2a", "2b"), UNITS.items()):
        kinds = {cell_name(cell): cell_name(cell).replace("whole unit", f"whole {name.removesuffix('s')}") for cell in CELLS if cell[0] == level}
        planted = A[(A.level == level) & A.kind.isin(kinds)]
        plot_planted_tradeoff(experiment, planted[planted.q == ALPHA], kinds, MAIN, ALPHA, f"A. Planted signal: power against FDR of the reported {name} at q = {ALPHA:.2f}",
                              f"{number}_planted_{name.lower()}.png")
        title = f"A. Planted signal, {name}"
        curves[title], columns[title] = (curve(planted.assign(level=planted.kind), "fdr", "power", "mean", QS), "Counted FDR", "Power (mean)", ""), kinds
    plot_real_against_shuffled(experiment, B[B.q == ALPHA], LEVEL_NAMES, MAIN, BETAS, rsp, "3_real_against_shuffled.png")
    if "curves" in tables:
        by_total = tables["curves"][tables["curves"].list == LISTS["flat"].capitalize()]  # the list by genes is only in the tables
        for number, (level, name) in zip(("4a", "4b", "4c"), UNITS.items()):
            plot_replicated_panels(experiment, by_total[by_total.level == level], MAIN,
                                   f"C. Leave one cohort out (colorectal cancer): {name} ranked by p-value. True: total abundance replicated in the other cohorts\n"
                                   f"(marker: end of the list at q = {ALPHA:.2f}; the thin line after it is ranking only)",
                                   f"{number}_leave_one_cohort_out_{name.lower()}.png", name)
    plot_power_against_error(experiment, curves, columns, MAIN, ALPHA, "5_power_against_error.png", same_axes=False)


def main():
    """Command line: write the tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=COHORTS, choices=COHORTS)
    parser.add_argument("--sets", type=int, default=N_SETS)
    args = parser.parse_args()
    experiment = EXPERIMENT if args.sets == N_SETS else replace(EXPERIMENT, name="level_benchmark_pilot")
    tables, folder = cohort_tables(args.datasets, args.sets), experiment.tables
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"cohorts_{name}.csv", index=False)
    for name, table in summary_tables(tables).items():
        table.to_csv(folder / f"summary_{name}.csv")
        print(f"\n{name}, q = {ALPHA:.2f}\n{table.round(3).to_string()}")
    draw_figures(experiment, tables)


if __name__ == "__main__":
    main()
