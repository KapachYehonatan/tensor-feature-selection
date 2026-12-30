"""E28: tables and figures from the counts saved by experiments/pathway_comparison.py.

    python -m experiments.pathway_comparison_summary

Every number is first a mean over the data sets of one cohort, then a mean (or median) over the cohorts. Actual values only, never ratios
to a baseline. Definitions: docs/stages/3_test.md; spec: docs/research_log.md, E28.
"""
from dataclasses import replace
import argparse

import numpy as np
import pandas as pd

from evaluation.levels import rsp
from experiments.full_comparison import MAIN_Q, NOTHING, QS, REAL, REPLICATION_COHORTS, slug
from experiments.full_comparison_data import PLANTED_COHORTS, REAL_COHORTS
from experiments.full_comparison_summary import BETAS, FIRST_K, complete_cohorts, curve, mean_over_sets, over_cohorts, ratio
from experiments.global_null import ALPHA, N_SHUFFLES
from experiments.pathway_comparison import EXPERIMENT, LEVELS, METHODS, PLANTED, SHARED, lists_file, prepare, replicated_genes, result_file
from reporting.plots import plot_planted_tradeoff, plot_power_against_error, plot_real_against_shuffled, plot_replicated_panels

SHORT = dict(zip(METHODS, ("BH", "BH + 10% filter", "TreeBH", "TreeBH + SAL", "Focused BH", "Focused BH + SAL", "DAGGER")))
LEVEL_NAMES = {"gene": "Gene", "pathway": "Pathway", "pathway group": "Pathway group"}  # levels in the figures; the tables also have the touched ones
KINDS = {"whole pathway": "whole pathway", "one cluster": "one cluster", "scattered genes": "scattered genes"}
MEASURES = {"A": ("fdr", "burst", "power", "reported", "false", "true"),
            "B": ("RP", "SP", "error", "rsp", "discoveries"),
            "C": ("power", "unconfirmed", "reported", "found")}
KEYS = ["scenario", "cell", "level", "method", "q"]


# ---------- One value per cohort ----------

def read_counts(dataset, cell, n_sets):
    """Reported (R), false (V) and true (T) units of one cell, each data sets × methods × levels × q."""
    with np.load(result_file(dataset, slug(cell), n_sets)) as saved:
        R, V = np.moveaxis(saved["counts"].astype(float), 3, 0)
        return R, V, saved["T"][:, None, :, None].astype(float)


def tidy(dataset, scenario, cell, levels=LEVELS, **metrics):
    """One row per method, level and q, with one column per metric (each methods × levels × q)."""
    index = pd.MultiIndex.from_product([METHODS, levels, QS], names=["method", "level", "q"])
    shape = len(METHODS), len(levels), len(QS)
    table = pd.DataFrame({name: np.broadcast_to(values, shape).ravel() for name, values in metrics.items()}, index=index).reset_index()
    return table.assign(dataset=dataset, scenario=scenario, cell=cell)


def planted_rows(dataset, cell, n_sets):
    """Scenario A: counted error and power of one cohort and cell. With nothing planted every reported unit is false."""
    R, V, T = read_counts(dataset, cell, n_sets)
    fdp = V / np.maximum(R, 1)
    return tidy(dataset, "A", cell, fdr=fdp.mean(axis=0), burst=(fdp > ALPHA).mean(axis=0), power=mean_over_sets(ratio(R - V, T)),
                reported=R.mean(axis=0), false=V.mean(axis=0), true=T.mean(axis=0))


def shuffled_rows(dataset, n_sets):
    """Scenario B: units reported with the real labels (RP) and, as a mean, with shuffled labels (SP), each run alone."""
    RP, SP = (read_counts(dataset, cell, n_sets)[0].mean(axis=0) for cell in (REAL, NOTHING))
    return tidy(dataset, "B", REAL, RP=RP, SP=SP, error=ratio(SP, RP), rsp=rsp(RP, SP, ALPHA), discoveries=RP - SP)


def replicated_rows(dataset, n_sets):
    """Scenario C: the lists of the real labels against the genes that replicate in the other cohorts, and the same for the k best genes.

    Returns:
        Rows of tidy (gene level), and one row per method and k up to the end of its list.
    """
    with np.load(result_file(dataset, "replicated", n_sets)) as saved:
        reported, found = np.moveaxis(saved["counts"].astype(float), 1, 0)[:, :, None]
        T, k, best = int(saved["T"]), saved["k"], saved["found"]
    rows = tidy(dataset, "C", REAL, LEVELS[:1], power=found / T, unconfirmed=1 - ratio(found, reported), reported=reported, found=found)
    curves = pd.concat([pd.DataFrame(dict(dataset=dataset, method=method, k=k, power=row / T, unconfirmed=1 - row / k))[row >= 0]
                        for method, row in zip(METHODS, best)])
    return rows, curves


def cohort_tables(datasets, n_sets):
    """All values per cohort.

    Args:
        datasets: Dataset names.
        n_sets: Data sets per cell of the run.

    Returns:
        Dict: A, B, C and curves, one DataFrame each (C and curves only if a colorectal cancer cohort is among the datasets).
    """
    tables = {"A": pd.concat([planted_rows(name, cell, n_sets) for name in datasets if name in PLANTED_COHORTS for cell in (*PLANTED, NOTHING)]),
              "B": pd.concat([shuffled_rows(name, n_sets) for name in datasets])}
    replicated = [replicated_rows(name, n_sets) for name in REPLICATION_COHORTS if name in datasets]
    if replicated:
        tables["C"], tables["curves"] = (pd.concat(parts) for parts in zip(*replicated))
    return tables


# ---------- Over the cohorts ----------

def planted_mean(rows, cells):
    """Mean of some planted cells within every cohort: one value per cohort, level, method and q."""
    return rows[rows.cell.isin(cells)].groupby(["dataset", "scenario", "level", "method", "q"], sort=False)[list(MEASURES["A"])].mean().reset_index()


def full_table(tables):
    """Every measure of every scenario, cell, level, method and q over the cohorts, in long form.

    Args:
        tables: Output of cohort_tables.

    Returns:
        DataFrame: scenario, cell, level, method, q, measure, mean, se, median, low, high, n_cohorts. A measure is averaged over the cohorts
        in which it is defined for all seven methods.
    """
    parts = []
    for scenario, columns in MEASURES.items():
        if scenario not in tables:
            continue
        rows = tables[scenario]
        if scenario == "A":
            rows = pd.concat([rows, planted_mean(rows, PLANTED).assign(cell="all planted")])
        for column in columns:
            kept = complete_cohorts(rows, column, [key for key in KEYS if key != "method"])
            if len(kept):
                parts.append(over_cohorts(kept, column, KEYS).reset_index().assign(measure=column))
    return pd.concat(parts, ignore_index=True)


def power_at_error(rows, error):
    """Power at the same counted FDR: per cohort, interpolated between the values of q, then the mean over the cohorts.

    Args:
        rows: Table A of cohort_tables.
        error: Counted FDR.

    Returns:
        DataFrame, one row per level, planted signal and method: power and n_cohorts, the cohorts whose curve reaches the error.
    """
    parts = []
    for kind in ("all", *KINDS):
        cells = [cell for cell, (name, _) in PLANTED.items() if kind in ("all", name)]
        for (level, method, _), curve_ in planted_mean(rows, cells).groupby(["level", "method", "dataset"], sort=False):
            parts.append(dict(level=level, kind=kind, method=method, power=np.interp(error, curve_.fdr, curve_.power, left=np.nan, right=np.nan)))
    groups = pd.DataFrame(parts).groupby(["level", "kind", "method"], sort=False).power
    return groups.agg(power="mean", n_cohorts="count").reset_index()


def lost_genes(dataset):
    """Why Focused BH and DAGGER miss replicated genes, on the real labels at q = 0.10.

    Args:
        dataset: Cohort of scenario C.

    Returns:
        Dict of counts: the genes that TreeBH finds and Focused BH does not, by reason; and the replicated genes with some and with all pathways
        selected by DAGGER, next to the pathways each method selects.
    """
    prepare(dataset)
    genes, pathways, groups = SHARED["genes"], SHARED["pathways"], SHARED["groups"]
    hit = replicated_genes(dataset)[2]
    with np.load(lists_file(dataset, REAL, 0)) as saved:
        found, kept = ({name: row <= MAIN_Q for name, row in zip(METHODS, saved[key][0])} for key in ("genes", "pathways"))
    tree, focused = "TreeBH pathway → gene", "Focused BH pathway → gene"
    in_any = lambda chosen: np.bincount(genes, chosen[pathways]) > 0  # genes in at least one of the chosen pathways
    lost, tested = hit & found[tree] & ~found[focused], in_any(kept[focused])
    replaced = in_any(np.isin(groups, groups[kept[focused]]))  # some pathway of the gene belongs to a group with a kept pathway
    open_ = ~in_any(~kept["DAGGER"])
    return {"dataset": dataset, "replicated": hit.sum(), "TreeBH finds": (hit & found[tree]).sum(), "Focused BH misses of these": lost.sum(),
            "tested, not rejected": (lost & tested).sum(), "only in a replaced pathway": (lost & ~tested & replaced).sum(),
            "no pathway selected": (lost & ~tested & ~replaced).sum(), "DAGGER: a pathway selected": (hit & in_any(kept["DAGGER"])).sum(),
            "DAGGER: all pathways selected": (hit & open_).sum(), "DAGGER finds": (hit & found["DAGGER"]).sum(), "pathways": len(groups),
            **{f"pathways, {SHORT[name]}": kept[name].sum() for name in (tree, focused, "DAGGER")}}


def summary_table(full, tables):
    """One row per level and method at q = 0.10.

    Args:
        full: Output of full_table.
        tables: Output of cohort_tables.

    Returns:
        DataFrame: A (FDR over the six cells, FDR in the worst cell with a star above 0.10 + 2 SE, FDR with nothing planted, power), B (medians
        over the cohorts) and, for genes, C. The unconfirmed share is a mean over the cohorts where the method reports a gene (their number).
    """
    at_q = full[full.q == ALPHA].set_index(["scenario", "measure", "cell", "level", "method"]).sort_index()
    rows = []
    for level in LEVEL_NAMES:
        for method in METHODS:
            value = lambda scenario, measure, cell, column="mean": at_q[column].get((scenario, measure, cell, level, method), np.nan)
            cells = pd.DataFrame({cell: at_q.loc[("A", "fdr", cell, level, method), ["mean", "se"]] for cell in PLANTED}).T.astype(float)
            star = "*" if (cells["mean"] > ALPHA + 2 * cells.se.fillna(0)).any() else ""
            C = tables["C"] if "C" in tables and level == "gene" else pd.DataFrame(columns=["method", "q", "unconfirmed"])
            unconfirmed = C[(C.method == method) & (C.q == ALPHA)].unconfirmed
            rows.append({"level": level, "method": SHORT[method], "A: FDR": f"{value('A', 'fdr', 'all planted'):.2f}",
                         "A: FDR, worst signal": f"{cells['mean'].max():.2f}{star}", "A: FDR, nothing planted": f"{value('A', 'fdr', NOTHING):.2f}",
                         "A: power": f"{value('A', 'power', 'all planted'):.2f}", "B: RP": f"{value('B', 'RP', REAL, 'median'):,.0f}",
                         "B: SP": f"{value('B', 'SP', REAL, 'median'):,.1f}", "B: RP - SP": f"{value('B', 'discoveries', REAL, 'median'):,.0f}",
                         "C: unconfirmed share": f"{unconfirmed.mean():.2f} ({unconfirmed.count()})", "C: power": f"{value('C', 'power', REAL):.2f}"})
    return pd.DataFrame(rows)


def redundancy_table(tables):
    """Reported pathways per reported pathway group (1 = no two pathways of one group) and reported genes per reported pathway at q = 0.10.

    Args:
        tables: Output of cohort_tables.

    Returns:
        DataFrame, one row per method: on the real labels (medians over the cohorts) and on the planted data (means over cells and cohorts).
    """
    parts = {}
    for name, rows, column, statistic in (("real labels", tables["B"], "RP", "median"), ("planted", planted_mean(tables["A"], PLANTED), "reported", "mean")):
        wide = rows[rows.q == ALPHA].pivot(index=["method", "dataset"], columns="level", values=column)
        values = pd.DataFrame({"pathways per group": ratio(wide["pathway"], wide["pathway group"]), "genes per pathway": ratio(wide["gene"], wide["pathway"])}, index=wide.index)
        parts[name] = values.groupby("method").agg(statistic).loc[list(METHODS)]
    return pd.concat(parts, axis=1)


# ---------- Figures ----------

def draw_figures(experiment, tables):
    """Figures 1 to 5, from the cohort tables only.

    Args:
        experiment: The Experiment (or its pilot), which gives the folder.
        tables: Output of cohort_tables.
    """
    A, B = tables["A"], tables["B"]
    kinds = pd.concat([planted_mean(A, [cell for cell, (name, _) in PLANTED.items() if name == kind]).assign(kind=kind) for kind in KINDS])
    for number, level, units in ((1, "gene", "genes"), (2, "pathway", "pathways")):
        plot_planted_tradeoff(experiment, kinds[(kinds.level == level) & (kinds.q == ALPHA)], KINDS, SHORT, ALPHA,
                              f"A. Planted signal: power against FDR of the reported {units} at q = {ALPHA:.2f}", f"{number}_planted_{units}.png")
    plot_real_against_shuffled(experiment, B[B.q == ALPHA], LEVEL_NAMES, SHORT, BETAS, rsp, "3_real_against_shuffled.png")
    if "curves" in tables:
        plot_replicated_panels(experiment, tables["curves"][tables["curves"].k >= FIRST_K], SHORT,
                               f"C. Leave one cohort out (colorectal cancer): the best genes at q = {ALPHA:.2f}\n(marker: end of the list)", "4_leave_one_cohort_out.png")
    curves = {"A. Planted signal": (curve(planted_mean(A, PLANTED), "fdr", "power", "mean", QS), "Counted FDR", "Power (mean)", "x"),
              "B. Real against shuffled": (curve(B, "error", "discoveries", "median", QS[2:]), "SP / RP (median)", "RP − SP (median)", "xy")}
    plot_power_against_error(experiment, curves, LEVEL_NAMES, SHORT, ALPHA, "5_power_against_error.png")


def main():
    """Command line: write the tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=REAL_COHORTS, choices=REAL_COHORTS)
    parser.add_argument("--sets", type=int, default=N_SHUFFLES)
    args = parser.parse_args()
    experiment = EXPERIMENT if args.sets == N_SHUFFLES else replace(EXPERIMENT, name="pathway_comparison_pilot")
    tables = cohort_tables(args.datasets, args.sets)
    full, redundancy = full_table(tables), redundancy_table(tables)
    summary = summary_table(full, tables)
    lost = pd.DataFrame([lost_genes(name) for name in REPLICATION_COHORTS if name in args.datasets])
    folder = experiment.tables
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in {**{f"cohorts_{key}": value for key, value in tables.items()}, "full": full, "summary": summary,
                        "power_at_fdr_0.05": power_at_error(tables["A"], .05), "lost_replicated_genes": lost}.items():
        table.to_csv(folder / f"{name}.csv.gz" if len(table) > 5000 else folder / f"{name}.csv", index=False)
    redundancy.to_csv(folder / "redundancy.csv")
    print(summary.to_string(index=False))
    print(redundancy.round(2).to_string())
    print(lost.set_index("dataset").T.to_string())
    draw_figures(experiment, tables)


if __name__ == "__main__":
    main()
