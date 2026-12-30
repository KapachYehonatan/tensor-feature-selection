"""E27: tables and figures from the counts saved by experiments/full_comparison.py.

    python -m experiments.full_comparison_summary

Every number is first a mean over the data sets of one cohort, then a mean (or median) over the cohorts. Actual values only, never ratios
to a baseline. Definitions: docs/stages/3_test.md; spec: docs/research_log.md, E27.
"""
from dataclasses import replace
import argparse
import warnings

import numpy as np
import pandas as pd

from evaluation.levels import rsp
from evaluation.selection import westfall_young
from experiments.full_comparison import (AT_KS, AT_LEVELS, COUNTS, KS, LEVELS, MAIN_LEVELS, METHODS, NOTHING, QS, REAL, REPLICATION_COHORTS, result_file, slug)
from experiments.full_comparison_data import EXPERIMENT, PLANTED_COHORTS, REAL_COHORTS
from experiments.global_null import ALPHA, N_SHUFFLES
from experiments.level_methods import FILTER, PLANTED, TREE
from reporting.plots import (plot_planted_tradeoff, plot_power_against_error, plot_real_against_shuffled,
                             plot_redundancy_curves, plot_replicated_curves, plot_unit_shares)

SHORT = {"BH": "BH", FILTER: "BH + 10% filter", TREE: "TreeBH", "TreeBH, SAL": "TreeBH + SAL"}
LEVEL_NAMES = {"gene": "Gene", "species": "Species"}  # levels in the figures; the tables also have block and domain, which follow gene
REDUNDANCY_LEVELS, REDUNDANCY_METRICS = ("gene", "block", "species"), ("mean_abs", "nnr_abs", "mean_abs_given_y", "nnr_abs_given_y")
SHUFFLED = "shuffled labels"
TOP_K = {"gene": 20, "block": 20, "species": 5}
BETAS = np.linspace(.05, 1, 20)
FIRST_K = 100  # figure 4 starts here: with fewer genes the power is close to 0 for every method
KINDS = {"whole species": "whole species", "module": "module", "scattered": "scattered genes"}


# ---------- One value per cohort ----------

def mean_over_sets(values):
    """Mean over the data sets (first axis), ignoring undefined values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # undefined in every data set: stays NaN
        return np.nanmean(values, axis=0)


def ratio(top, bottom):
    """top / bottom, NaN where the denominator is 0."""
    top, bottom = np.broadcast_arrays(np.asarray(top, dtype=float), np.asarray(bottom, dtype=float))
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0)


def read_counts(dataset, cell, n_sets):
    """The saved counts of one cell, each as data sets × methods × levels × q.

    Args:
        dataset, cell: Cohort and cell.
        n_sets: Data sets per cell of the run.

    Returns:
        Dict: the COUNTS, T (true units) and inside (reported genes inside the species with a true gene; level axis of length 1).
    """
    with np.load(result_file(dataset, slug(cell), n_sets)) as saved:
        counts = {name: saved["counts"][:, :, :, k].astype(float) for k, name in enumerate(COUNTS)}
        return dict(counts, T=saved["T"][:, None, :, None].astype(float), inside=saved["inside"][:, :, None].astype(float))


def tidy(dataset, scenario, cell, **metrics):
    """One row per method, level and q, with one column per metric (each methods × levels × q)."""
    index = pd.MultiIndex.from_product([METHODS, LEVELS, QS], names=["method", "level", "q"])
    shape = len(METHODS), len(LEVELS), len(QS)
    table = pd.DataFrame({name: np.broadcast_to(values, shape).ravel() for name, values in metrics.items()}, index=index).reset_index()
    return table.assign(dataset=dataset, scenario=scenario, cell=cell)


def planted_rows(dataset, cell, n_sets):
    """Scenario A: counted error and power of one cohort and cell."""
    c = read_counts(dataset, cell, n_sets)
    genes = c["R"][:, :, :1]
    fdp = c["V"] / np.maximum(c["R"], 1)
    only_genes = np.where(np.arange(len(LEVELS)) == 0, 1, np.nan)[:, None]  # defined at gene level only
    return tidy(dataset, "A", cell, fdr=fdp.mean(axis=0), burst=(fdp > ALPHA).mean(axis=0), power=mean_over_sets(ratio(c["F"], c["T"])),
                strict=np.where(c["R"] > 0, 1 - c["F"] / np.maximum(c["R"], 1), 0).mean(axis=0),
                chance_fdr=(c["chance V"] / np.maximum(c["chance R"], 1)).mean(axis=0), chance_power=mean_over_sets(ratio(c["chance F"], c["T"])),
                reported=c["R"].mean(axis=0), false=c["V"].mean(axis=0), found=c["F"].mean(axis=0),
                genes_per_unit=mean_over_sets(ratio(genes, c["R"])),
                false_inside=mean_over_sets(ratio(c["inside"] - c["F"][:, :, :1], c["inside"])) * only_genes)


def shuffled_rows(dataset, cell, n_sets):
    """Scenario B: the method runs on the real labels, then on each shuffle alone. On planted cells the truth is known, for the check.

    Args:
        dataset, cell: Cohort, and REAL or a planted cell.
        n_sets: Data sets per cell of the run.

    Returns:
        Rows of tidy. RP, SP: means over the data sets; error = SP / RP (not an FDR estimate: too low when there is signal); discoveries = RP - SP; true_* are only defined on planted cells.
    """
    c = read_counts(dataset, cell, n_sets)
    RP, V = c["R"].mean(axis=0), c["V"].mean(axis=0)
    SP = read_counts(dataset, NOTHING, n_sets)["R"].mean(axis=0)
    known = np.nan if cell == REAL else 1
    return tidy(dataset, "B", cell, RP=RP, SP=SP, error=ratio(SP, RP), rsp=rsp(RP, SP, ALPHA), discoveries=RP - SP,
                true_error=ratio(V, RP) * known, true_discoveries=(RP - V) * known, genes_per_unit=ratio(RP[:, :1], RP))


def replicated_rows(dataset, n_sets):
    """Scenario C: the lists of the real labels against the genes that replicate in the other cohorts."""
    with np.load(result_file(dataset, "replicated", n_sets)) as saved:
        reported, found, chance_reported, chance_found = np.moveaxis(saved["counts"], 2, 0)
        T = saved["T"][None, :, None]
    return tidy(dataset, "C", REAL, power=ratio(found, T), unconfirmed=1 - ratio(found, reported), reported=reported, found=found,
                chance_power=ratio(chance_found, T), chance_unconfirmed=1 - ratio(chance_found, chance_reported))


def redundancy_rows(dataset, cell, n_sets):
    """Correlation inside the Top-K items of one cohort and cell. A data set counts where every method has K items."""
    with np.load(result_file(dataset, f"redundancy_{slug(cell)}", n_sets)) as saved:
        values = saved["values"].astype(float)
    values = np.where(np.isnan(values).any(axis=1, keepdims=True), np.nan, values)
    methods = [SHUFFLED] if cell == NOTHING else METHODS
    index = pd.MultiIndex.from_product([methods, REDUNDANCY_LEVELS, KS], names=["method", "level", "K"])
    table = pd.DataFrame(mean_over_sets(values).reshape(len(index), -1), index=index, columns=REDUNDANCY_METRICS).reset_index()
    return table.assign(dataset=dataset, cell=cell)


def at_k_rows(dataset, cell, n_sets):
    """Error and power among the K best units of every list; a list with fewer than K units counts as a whole.

    Args:
        dataset: Cohort.
        cell: A planted cell, or REAL for the real labels against the replicated genes.
        n_sets: Data sets per cell of the run.

    Returns:
        One row per method, level and K: reported, power, and fdr (planted) or unconfirmed (REAL, NaN for an empty list).
    """
    with np.load(result_file(dataset, f"at_k_{'replicated' if cell == REAL else slug(cell)}", n_sets)) as saved:
        R, V, F = np.moveaxis(saved["counts"].astype(float), 3, 0)
        T = saved["T"][:, None, :, None].astype(float)
    error = {"unconfirmed": mean_over_sets(1 - ratio(F, R))} if cell == REAL else {"fdr": (V / np.maximum(R, 1)).mean(axis=0)}
    metrics = dict(reported=R.mean(axis=0), power=mean_over_sets(ratio(F, T)), **error)
    index = pd.MultiIndex.from_product([METHODS, AT_LEVELS, AT_KS], names=["method", "level", "K"])
    return pd.DataFrame({name: values.ravel() for name, values in metrics.items()}, index=index).reset_index().assign(dataset=dataset, cell=cell)


def curve_rows(dataset, n_sets):
    """Power and unconfirmed share among the k best genes of the real lists (figure 4).

    Args:
        dataset: Cohort of scenario C.
        n_sets: Data sets per cell of the run.

    Returns:
        One row per method and k: found, power and unconfirmed.
    """
    with np.load(result_file(dataset, "replicated_curve", n_sets)) as saved:
        k, found, T = saved["k"], saved["found"], int(saved["T"])
    return pd.concat([pd.DataFrame(dict(dataset=dataset, method=method, k=k, found=row, power=row / T, unconfirmed=1 - row / k))
                      for method, row in zip(METHODS, found)])


def cohort_tables(datasets, n_sets):
    """All values per cohort.

    Args:
        datasets: Dataset names.
        n_sets: Data sets per cell of the run.

    Returns:
        Dict: A, B, C, redundancy, at_k and curves, one DataFrame each.
    """
    planted = [name for name in datasets if name in PLANTED_COHORTS]
    return {"A": pd.concat([planted_rows(name, cell, n_sets) for name in planted for cell in (*PLANTED, NOTHING)]),
            "B": pd.concat([shuffled_rows(name, cell, n_sets) for name in datasets
                            for cell in ((REAL, *PLANTED) if name in planted else (REAL,))]),
            "C": pd.concat([replicated_rows(name, n_sets) for name in datasets if name in REPLICATION_COHORTS]),
            "redundancy": pd.concat([redundancy_rows(name, cell, n_sets) for name in datasets
                                     for cell in ((REAL, NOTHING, *PLANTED) if name in planted else (REAL, NOTHING))]),
            "at_k": pd.concat([at_k_rows(name, cell, n_sets) for name in datasets
                               for cell in (*(PLANTED if name in planted else ()), *((REAL,) if name in REPLICATION_COHORTS else ()))]),
            "curves": pd.concat([curve_rows(name, n_sets) for name in REPLICATION_COHORTS if name in datasets])}


# ---------- Over the cohorts ----------

def over_cohorts(rows, column, keys):
    """Mean, SE, median and quartiles of a value over the cohorts.

    Args:
        rows: Rows with one value per cohort and keys.
        column: The value.
        keys: Columns that identify what is summarized.

    Returns:
        DataFrame indexed by keys.
    """
    groups = rows.groupby(keys, sort=False)[column]
    return groups.agg(mean="mean", se="sem", median="median", low=lambda v: v.quantile(.25), high=lambda v: v.quantile(.75), n_cohorts="count")


def complete_cohorts(rows, column, keys):
    """Keep the cohorts in which the value is defined for all four methods, so that every method is averaged over the same cohorts."""
    defined = rows[column].notna().groupby([rows[key] for key in [*keys, "dataset"]]).transform("all")
    return rows[defined]


def curve(rows, error, power, statistic, qs):
    """Error and power against the nominal q, over the same cohorts at every q: those in which the error of every method is defined at every q.

    Args:
        rows: Rows of one scenario and cell (one value per cohort, level, method and q).
        error, power: Columns.
        statistic: "mean" or "median" over the cohorts.
        qs: Nominal levels of the curve.

    Returns:
        DataFrame with level, method, q, error, power and n_cohorts.
    """
    kept = complete_cohorts(rows[rows.q.isin(qs)], error, ["level"])
    groups = kept.groupby(["level", "method", "q"], sort=False)
    return groups.agg(error=(error, statistic), power=(power, statistic), n_cohorts=("dataset", "nunique")).reset_index()


def full_table(tables):
    """Every measure of every scenario, cell, level, method and q over the cohorts, in long form.

    Args:
        tables: Output of cohort_tables.

    Returns:
        DataFrame: scenario, cell, level, method, q, measure, mean, se, median, low, high, n_cohorts.
    """
    measures = {"A": ("fdr", "burst", "power", "strict", "chance_fdr", "chance_power", "reported", "false", "found", "genes_per_unit", "false_inside"),
                "B": ("RP", "SP", "error", "rsp", "discoveries", "true_error", "true_discoveries", "genes_per_unit"),
                "C": ("power", "unconfirmed", "reported", "found", "chance_power", "chance_unconfirmed")}
    keys = ["scenario", "cell", "level", "method", "q"]
    parts = []
    for scenario, columns in measures.items():
        rows = tables[scenario]
        if scenario == "A":  # one more cell: the mean of the six planted cells of a cohort
            six = rows[rows.cell != NOTHING].groupby(["dataset", "scenario", "level", "method", "q"], sort=False)[list(columns)].mean()
            rows = pd.concat([rows, six.reset_index().assign(cell="all planted")])
        for column in columns:
            kept = complete_cohorts(rows, column, [key for key in keys if key != "method"])
            if len(kept):
                parts.append(over_cohorts(kept, column, keys).reset_index().assign(measure=column))
    return pd.concat(parts, ignore_index=True)


def estimate_check(rows):
    """Scenario B on planted data: the estimates against the counted truth, as means over cells and cohorts.

    Args:
        rows: Table B of cohort_tables.

    Returns:
        DataFrame per level and method (q = 0.10): counted error (total false / total reported), SP / RP, counted and estimated number of true
        discoveries.
    """
    part = rows[(rows.cell != REAL) & (rows.q == ALPHA)]
    means = part.groupby(["level", "method"], sort=False)[["RP", "SP", "discoveries", "true_discoveries"]].mean()
    return pd.DataFrame(dict(true_error=1 - means.true_discoveries / means.RP, sp_over_rp=means.SP / means.RP, true_discoveries=means.true_discoveries,
                             estimated_discoveries=means.discoveries))


def sign_flips(tables):
    """Exact paired sign-flip tests at q = 0.10, exploratory: TreeBH + SAL against TreeBH, and every method against BH.

    Args:
        tables: Output of cohort_tables.

    Returns:
        DataFrame: scenario, measure, level, first, second, mean of each, n_cohorts, p (two-sided, not adjusted for the number of tests).
    """
    six = tables["A"][tables["A"].cell != NOTHING].groupby(["dataset", "level", "method", "q"], sort=False)[["fdr", "power"]].mean().reset_index()
    real = tables["B"][tables["B"].cell == REAL]
    pairs = [("TreeBH, SAL", TREE), *((method, "BH") for method in METHODS[1:])]
    rows = []
    for scenario, table, columns in (("A", six, ("fdr", "power")), ("B", real, ("discoveries",)), ("C", tables["C"], ("power", "unconfirmed"))):
        for column in columns:
            wide = table[table.q == ALPHA].pivot(index=["level", "dataset"], columns="method", values=column)
            for level in MAIN_LEVELS:
                for first, second in pairs:
                    values = wide.loc[level, [first, second]].dropna()
                    if len(values) > 1:
                        p = westfall_young((values[first] - values[second]).to_numpy()[:, None])[0][0]
                        rows.append(dict(scenario=scenario, measure=column, level=level, first=first, second=second, mean_first=values[first].mean(),
                                         mean_second=values[second].mean(), n_cohorts=len(values), p=p))
    return pd.DataFrame(rows)


def summary_table(full, redundancy):
    """One row per level and method at q = 0.10.

    Args:
        full: Output of full_table.
        redundancy: Redundancy table of cohort_tables.

    Returns:
        DataFrame: A (FDR over the six cells, FDR in the worst cell with a star above 0.10 + 2 SE, power), B (medians over the cohorts),
        C and redundancy on the real labels.
    """
    at_q = full[full.q == ALPHA].set_index(["scenario", "measure", "cell", "level", "method"]).sort_index()
    real = redundancy[redundancy.cell == REAL]
    rows = []
    for level in MAIN_LEVELS:
        for method in METHODS:
            value = lambda scenario, measure, cell, column="mean": at_q.loc[(scenario, measure, cell, level, method), column]
            cells = pd.DataFrame({cell: at_q.loc[("A", "fdr", cell, level, method)] for cell in PLANTED}).T
            worst = cells.loc[cells["mean"].astype(float).idxmax()]
            row = {"level": level, "method": SHORT[method], "A: FDR": f"{value('A', 'fdr', 'all planted'):.2f}",
                   "A: FDR, worst signal": f"{worst['mean']:.2f}{'*' if (cells['mean'] > ALPHA + 2 * cells.se.fillna(0)).any() else ''}",
                   "A: power": f"{value('A', 'power', 'all planted'):.2f}",
                   "B: SP / RP": f"{value('B', 'error', REAL, 'median'):.4f}", "B: RSP(0.10)": f"{value('B', 'rsp', REAL, 'median'):.2f}",
                   "B: RP - SP": f"{value('B', 'discoveries', REAL, 'median'):,.0f}",
                   "C: unconfirmed share": f"{value('C', 'unconfirmed', REAL):.2f}", "C: power": f"{value('C', 'power', REAL):.2f}",
                   "genes per unit": f"{value('B', 'genes_per_unit', REAL, 'median'):.1f}"}
            if level in TOP_K:
                top = complete_cohorts(real[(real.level == level) & (real.K == TOP_K[level])], "mean_abs", ["level"])
                row["Top-K: mean |ρ|"], row["Top-K: nearest neighbour"] = (f"{top[top.method == method][name].mean():.2f}" for name in ("mean_abs", "nnr_abs"))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- Figures ----------

def draw_figures(experiment, tables):
    """Figures 1 to 6, from the cohort tables only.

    Args:
        experiment: The Experiment (or its pilot), which gives the folder.
        tables: Output of cohort_tables.
    """
    A, B = (tables[name][tables[name].q == ALPHA] for name in "AB")
    plot_unit_shares(experiment, A[A.cell.isin(PLANTED)], LEVEL_NAMES, SHORT, "1_what_the_levels_mean.png")
    planted = A[A.cell.isin(PLANTED) & (A.level == "gene")]
    planted = planted.assign(kind=planted.cell.str.split(",").str[0]).groupby(["dataset", "kind", "method"], sort=False)[["fdr", "power"]].mean().reset_index()
    plot_planted_tradeoff(experiment, planted, KINDS, SHORT, ALPHA, f"A. Planted signal: power against FDR of the reported genes at q = {ALPHA:.2f}",
                          "2_planted_signal.png")
    real = B[B.cell == REAL]
    plot_real_against_shuffled(experiment, real, LEVEL_NAMES, SHORT, BETAS, rsp, "3_real_against_shuffled.png")
    plot_replicated_curves(experiment, tables["curves"][tables["curves"].k >= FIRST_K], SHORT,
                           "C. Leave one cohort out (colorectal cancer): power and unconfirmed share of the best genes at q = 0.10", "4_leave_one_cohort_out.png")
    six = tables["A"][tables["A"].cell.isin(PLANTED)].groupby(["dataset", "level", "method", "q"], sort=False)[["fdr", "power"]].mean().reset_index()
    real_rows = tables["B"][tables["B"].cell == REAL]
    curves = {"A. Planted signal": (curve(six, "fdr", "power", "mean", QS), "Counted FDR", "Power (mean)", "x"),
              "B. Real against shuffled": (curve(real_rows, "error", "discoveries", "median", QS[2:]), "SP / RP (median)", "RP − SP (median)", "xy")}
    plot_power_against_error(experiment, curves, LEVEL_NAMES, SHORT, ALPHA, "5_power_against_error.png")
    plot_redundancy_curves(experiment, tables["redundancy"][tables["redundancy"].cell.isin([REAL, NOTHING])], real, LEVEL_NAMES, SHORT, SHUFFLED, TOP_K,
                           "6_redundancy.png")


def main():
    """Command line: write the tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=REAL_COHORTS, choices=REAL_COHORTS)
    parser.add_argument("--sets", type=int, default=N_SHUFFLES)
    args = parser.parse_args()
    experiment = EXPERIMENT if args.sets == N_SHUFFLES else replace(EXPERIMENT, name="full_comparison_pilot")
    tables = cohort_tables(args.datasets, args.sets)
    full, check = full_table(tables), estimate_check(tables["B"])
    summary, tests = summary_table(full, tables["redundancy"]), sign_flips(tables)
    folder = experiment.tables
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in {**{f"cohorts_{key}": value for key, value in tables.items()}, "full": full, "summary": summary, "sign_flips": tests}.items():
        table.to_csv(folder / f"{name}.csv.gz" if len(table) > 5000 else folder / f"{name}.csv", index=False)
    check.reset_index().to_csv(folder / "estimate_check.csv", index=False)
    print(summary.to_string(index=False))
    print(check.loc[list(MAIN_LEVELS)].round(3).to_string())
    draw_figures(experiment, tables)


if __name__ == "__main__":
    main()
