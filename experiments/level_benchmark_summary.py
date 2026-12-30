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
from experiments.full_comparison import QS, REPLICATION_COHORTS
from experiments.global_null import ALPHA
from experiments.level_benchmark import CELLS, EXPERIMENT, LEVELS, LINKED, METHODS, N_SETS, PC_SHARE, TARGET, UNTOUCHED, cell_slug, result_file, scored_levels
from reporting.plots import plot_level_measures

NOTHING = "nothing planted"
SHARE_BINS = (0, .05, .1, .2, .5, 1)  # share of a target's genes that changed
SMALL = round(1 / PC_SHARE)  # units of at most this many genes: the partial conjunction over genes is Simes
LISTS = {"flat": "replicated total", "genes": "replicated gene"}  # the two lists of scenario C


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
        Dict measure -> METHODS × QS, means over the data sets. fdr: untouched / (untouched + targets) among the reported units; strict_fdr: linked units
        also count as false; share_fdr: units with less than PC_SHARE of their genes changed count as false, targets included, and all others as true; power: targets reported / targets; linked, untouched: share of these units reported; reported: number of units.
    """
    counts, units = counts.astype(float), units[:, None, None].astype(float)
    share = lambda kind: (counts[..., kind] / np.where(units[..., kind] > 0, units[..., kind], np.nan))
    false, linked, true = (counts[..., kind] for kind in (UNTOUCHED, LINKED, TARGET))
    mean = lambda values: np.where(np.isnan(values).all(axis=0), np.nan, np.nansum(values, axis=0) / np.maximum((~np.isnan(values)).sum(axis=0), 1))
    return dict(power=mean(share(TARGET)), share_fdr=(below / np.maximum(counts.sum(axis=-1), 1)).mean(axis=0), fdr=(false / np.maximum(false + true, 1)).mean(axis=0), strict_fdr=((false + linked) / np.maximum(counts.sum(axis=-1), 1)).mean(axis=0),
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


def cohort_tables(datasets, n_sets):
    """All values per cohort.

    Args:
        datasets: Dataset names.
        n_sets: Planted data sets per cell of the run.

    Returns:
        Dict: A, shares, B and C, one DataFrame each.
    """
    tables = {name: [] for name in ("A", "shares", "B", "C")}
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
    for name, keys, columns, statistic in (("A", ["level", "cell"], ["power", "fdr", "strict_fdr", "share_fdr", "linked", "untouched", "reported", "any"], "mean"),
                                           ("B", ["level"], ["RP", "RP_larger", "SP", "any"], "median"), ("C", ["level", "list"], ["found", "unconfirmed", "n_reported", "n_replicated"], "mean")):
        if name in tables:
            rows = tables[name][tables[name].q == ALPHA].melt([*keys, "method", "dataset"], columns, "measure")
            result[name] = rows.pivot_table(index=[*keys, "measure"], columns="method", values="value", aggfunc=statistic, sort=False)[list(METHODS)]
    return result


def draw_figures(experiment, tables):
    """Figure 1: planted signal. Figure 2: real labels, species bloom and replicated units, all as shares of units.

    Args:
        experiment: The Experiment (or its pilot), which gives the folder.
        tables: Output of cohort_tables.
    """
    main = {name: name for name in METHODS if "BY" not in name}
    levels = {"species": "Species", "pathway": "Pathways", "pfam": "Pfams"}
    A, B = (tables[name][tables[name].q == ALPHA] for name in ("A", "B"))
    planted = A[~A.cell.isin([NOTHING, "species bloom"])].rename(columns={"cell": "scenario"})
    plot_level_measures(experiment, planted, {"power": "Power", "fdr": "FDR\n(untouched units)", "share_fdr": "Share FDR (units with\n< 10% of genes changed)"}, levels, main,
                        f"A. Planted signal: power and FDR of the reported units at q = {ALPHA:.2f}", "1_planted.png", ALPHA)
    keys = ["level", "method", "dataset"]
    parts = [B.assign(share=B.RP / B.units, scenario="Real labels, reported"), A[A.cell == "species bloom"].assign(share=lambda t: t.linked, scenario="Species bloom, linked units")]
    if "C" in tables:
        C = tables["C"][tables["C"].q == ALPHA]
        parts += [C[C.list == name].assign(share=lambda t: t[column], scenario=f"{name.capitalize()}, {column}") for name in LISTS.values() for column in ("found", "unconfirmed")]
    plot_level_measures(experiment, pd.concat(parts)[[*keys, "scenario", "share"]], {"share": "Share of units"}, levels, main,
                        f"B, C. Real labels, whole species changed, and replication in other cohorts at q = {ALPHA:.2f}", "2_real_bloom_replicated.png", size=(1.05, 4.2))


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
