"""E26: tables, decision rule and figures from the scores saved by experiments/level_methods.py.

    python -m experiments.level_summary development                            the baselines and every scored candidate
    python -m experiments.level_summary confirmation --new "<frozen method>"   the verdict of the frozen rule
    python -m experiments.level_summary confirmation                           no method was frozen: the tree and the filter in new cohorts

Every number is first a mean over the lists of one cohort, then a mean over the cohorts. Spec: docs/goal_signal_level_error.md.
"""
import argparse

import numpy as np
import pandas as pd

from evaluation.selection import westfall_young
from experiments.global_null import ALPHA
from experiments.level_methods import (BASELINES, CELLS, CONFIRM_PLANTED, CONFIRM_REAL, DEVELOPMENT, EXPERIMENT, FILTER, NOTHING, PARTS,
                                       PLANTED, REAL, TREE)
from reporting.plots import plot_error_by_level, plot_recall_by_cell

LEVELS = {"gene": "gene", "r = 0.9": "unit\nr = 0.9", "r = 0.7": "unit\nr = 0.7", "r = 0.5": "unit\nr = 0.5", "species": "species"}
SAME_STUDY = {"MetaCardis_2020_a_IHD": "MetaCardis_2020_a"}  # the two cohorts of one study are averaged into one value
GAIN, LOSS, P_VALUE = 1.10, .90, .05  # the margins of the decision rule (ours) and the level of the sign-flip test
MARKERS = "osD^vPX"


def read_scores(datasets, name):
    """The saved rows of every full run of the cohorts.

    Args:
        datasets: Dataset names.
        name: "errors" or "power".

    Returns:
        DataFrame, one row per list and method (errors: and family and level).
    """
    files = [file for dataset in datasets for file in sorted(PARTS.glob(f"{dataset}_{name}_*.csv.gz")) if "pilot" not in file.name]
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def cohort_values(rows, column, keys):
    """Mean of a score over the lists of every cohort. Cohorts of the same study are then averaged into one value.

    Args:
        rows: Rows of one list each, with a dataset column.
        column: The score.
        keys: Columns that identify what is averaged (cell, method, ...).

    Returns:
        DataFrame, keys × cohorts.
    """
    per_cohort = rows.groupby([*keys, "dataset"], sort=False)[column].mean().unstack("dataset")
    return per_cohort.T.groupby(lambda dataset: SAME_STUDY.get(dataset, dataset), sort=False).mean().T


def error_summary(errors, column="fdp"):
    """FDR per cell, method and level, over the cohorts.

    Args:
        errors: Rows of one list, method and level.
        column: "fdp", or a sensitivity column.

    Returns:
        DataFrame with fdr, se, lowest, highest, valid (the rule for a new method: at most 0.10) and holds (E25's reading
        rule for the baselines: at most 0.10 + 2 SE).
    """
    values = cohort_values(errors, column, ["cell", "method", "level"])
    table = pd.DataFrame(dict(fdr=values.mean(axis=1), se=values.sem(axis=1), lowest=values.min(axis=1), highest=values.max(axis=1)))
    return table.assign(valid=table.fdr <= ALPHA, holds=table.fdr <= ALPHA + 2 * table.se).reset_index()


def decision(error, recall, method, cells, tested):
    """The decision rule of the brief for one new method.

    Args:
        error: Output of error_summary.
        recall: DataFrame (cell, method) × cohorts.
        method: The new method.
        cells: Cells with a signal in which the recall must not be lower than LOSS times that of a baseline.
        tested: Add the sign-flip test (confirmation).

    Returns:
        Dict: largest FDR over the cells and levels, recall in B, and per baseline its ratio, the lowest ratio of a cell and
        the p-value; and passes.
    """
    planted = [cell for cell in PLANTED]
    result = dict(method=method, largest_fdr=error[error.method.eq(method)].fdr.max())
    in_b = {name: recall.loc[pd.IndexSlice[planted, name], :].mean() for name in (method, TREE, FILTER)}  # one value per cohort
    result.update(valid=bool(error[error.method.eq(method)].valid.all()), recall_b=in_b[method].mean())
    passes = result["valid"]
    per_cell = recall.mean(axis=1).unstack("method").loc[list(cells)]
    for label, baseline in (("tree", TREE), ("filter", FILTER)):
        ratio, lowest = in_b[method].mean() / in_b[baseline].mean(), (per_cell[method] / per_cell[baseline]).min()
        result.update({f"ratio_{label}": ratio, f"lowest_cell_ratio_{label}": lowest})
        passes &= ratio >= GAIN and lowest >= LOSS
        if tested:
            result[f"p_{label}"] = westfall_young((in_b[method] - in_b[baseline]).to_numpy()[:, None])[0][0]
            passes &= result[f"p_{label}"] < P_VALUE
    return dict(result, passes=bool(passes))


def compare_repairs(recall):
    """The tree against the filter: recall per planted cell and in B (the mean of the six cells), with the exact two-sided sign-flip test in B.

    Args:
        recall: DataFrame (cell, method) × cohorts.

    Returns:
        DataFrame, one row per cell and one for B: mean recall of both, their ratio, cohorts in which the tree finds more, p-value (B only).
    """
    rows = []
    for name, cells in {**{cell: [cell] for cell in PLANTED}, "B": list(PLANTED)}.items():
        tree, kept = (recall.loc[pd.IndexSlice[cells, method], :].mean() for method in (TREE, FILTER))  # one value per cohort
        p = westfall_young((tree - kept).to_numpy()[:, None])[0][0] if name == "B" else np.nan
        rows.append(dict(cell=name, tree=tree.mean(), filter=kept.mean(), ratio=tree.mean() / kept.mean(), tree_higher=(tree > kept).sum(), p=p))
    return pd.DataFrame(rows)


def one_table(error, recall, methods):
    """One row per method: FDR at the five levels in A and in B (the highest of its six cells), the largest with nothing
    planted, and recall in A and B. A star marks an error above the reading rule of the baselines in a cell.

    Args:
        error, recall: As in decision.
        methods: Methods, in display order.

    Returns:
        DataFrame of strings.
    """
    rows, means = [], recall.mean(axis=1).unstack("method")
    for method in methods:
        part = error[error.method.eq(method)]
        row = dict(method=method)
        for design, cells in (("A", [REAL]), ("B", list(PLANTED))):
            for level in LEVELS:
                cell = part[part.cell.isin(cells) & part.level.eq(level)]
                if len(cell):
                    row[f"{design} {level}"] = f"{cell.fdr.max():.2f}{'' if cell.holds.all() else '*'}"
        row["nothing planted"] = f"{part[part.cell.eq(NOTHING)].fdr.max():.2f}"
        row.update({f"recall {design}": f"{means.loc[[c for c in cells if c in means.index], method].mean():.3f}"
                    for design, cells in (("A", [REAL]), ("B", list(PLANTED)))})
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivities(errors, power, methods):
    """The largest FDR of every method under other ways of counting (never deciding), and each strength alone.

    Args:
        errors, power: Rows of the planted cells.
        methods: Methods, in display order.

    Returns:
        DataFrame, one row per method: largest FDR over the cells and levels per view, recall in B per strength.
    """
    main = errors[errors.family.eq("main")]
    ends = main[main.level.isin(["gene", "species"])]
    views = {"main": (main, "fdp"), "held genes only": (main, "held_only"), "strict false units": (main, "strict")}
    for family in ("average linkage", "QinJ_2012"):
        views[f"units: {family}"] = (pd.concat([ends, errors[errors.family.eq(family)]]), "fdp")
    table = pd.DataFrame({name: error_summary(rows, column).groupby("method").fdr.max() for name, (rows, column) in views.items()})
    split = main.assign(cell=main.cell, dataset=main.dataset.replace({"MetaCardis_2020_a_IHD": "MetaCardis IHD"}))
    table["MetaCardis separately"] = error_summary(split).groupby("method").fdr.max()
    strength = power[power.cell.isin(PLANTED)].assign(strength=lambda t: t.cell.str.split(", ").str[1])
    recalls = cohort_values(strength, "recall", ["strength", "method"]).mean(axis=1).unstack("strength")
    return table.join(recalls.add_prefix("recall, ")).loc[methods].reset_index()


def summarize(stage, new):
    """Print and save every table and figure of one stage.

    Args:
        stage: "development" or "confirmation".
        new: The frozen method (confirmation), or None: in development every method that is not a baseline is a candidate.
    """
    pd.set_option("display.width", 260, "display.max_columns", 60, "display.max_rows", 500)
    confirming = stage == "confirmation"
    datasets = CONFIRM_PLANTED if confirming else DEVELOPMENT
    datasets = [name for name in datasets if list(PARTS.glob(f"{name}_errors_*.csv.gz"))]
    errors, power = read_scores(datasets, "errors"), read_scores(datasets, "power")
    methods = list(dict.fromkeys(errors.method))
    cells = [cell for cell in CELLS if cell in set(errors.cell)]
    error = error_summary(errors[errors.family.eq("main")])
    recall = cohort_values(power[power.cell.ne(NOTHING)], "recall", ["cell", "method"])
    print(f"{stage.upper()}: {len(datasets)} cohorts ({recall.shape[1]} independent), {errors.groupby(['dataset', 'cell']).list.nunique().min()} lists per cell")

    tables = {"one_table": one_table(error, recall, methods), "error_by_level": error,
              "recall_by_cohort": recall.reset_index(), "sensitivity": sensitivities(errors, power, methods)}
    per_cell = error.pivot(index=["method", "cell"], columns="level", values="fdr")[list(LEVELS)].join(recall.mean(axis=1).rename("recall"))
    tables["per_cell"] = per_cell.loc[[(method, cell) for method in methods for cell in cells]].reset_index()
    exceeds = errors[errors.family.eq("main")].assign(above=lambda t: t.fdp > ALPHA)
    tables["descriptive"] = pd.DataFrame(dict(
        largest_fdr=error.groupby("method").fdr.max(),
        holds=error.groupby("method").holds.all(),
        p_exceeds=cohort_values(exceeds, "above", ["cell", "method", "level"]).mean(axis=1).groupby("method").max(),
        highest_cohort=error.groupby("method").highest.max(),
        genes=cohort_values(power[power.cell.isin(PLANTED)], "genes", ["method"]).mean(axis=1),
        recall_per_species=cohort_values(power[power.cell.isin(PLANTED)], "recall_per_species", ["method"]).mean(axis=1))).loc[methods].reset_index()
    candidates = [new] if confirming and new else [name for name in methods if name not in BASELINES]
    signal_cells = [cell for cell in cells if cell != NOTHING]
    if candidates:
        tables["decision"] = pd.DataFrame([decision(error, recall, name, signal_cells, confirming) for name in candidates])
    if confirming:
        tables["repairs"] = compare_repairs(recall)
        real = [name for name in CONFIRM_REAL if list(PARTS.glob(f"{name}_errors_*.csv.gz"))]
        rows, found = read_scores(real, "errors"), read_scores(real, "power")
        tables["real_signal"] = rows[rows.family.eq("main")].groupby(["dataset", "method", "level"], sort=False).fdp.mean().unstack()[list(LEVELS)].join(
            found.groupby(["dataset", "method"], sort=False)[["recall", "genes"]].mean()).reset_index()

    folder = EXPERIMENT.tables / stage
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
        print(f"\n{name.upper()}\n{table.round(3).to_string(index=False)}")

    drawn = [*(name for name in candidates), TREE, FILTER, "BH", "TreeBH, SAL"]
    titles = {cell: cell if cell in (REAL, NOTHING) else f"B: {cell}" for cell in cells}
    plot_error_by_level(EXPERIMENT, error, titles, LEVELS, dict(zip(drawn, MARKERS)), ALPHA, columns=4, n_cohorts=recall.shape[1],
                        filename=f"error_by_level_{stage}.png", root_scale=True)
    plot_recall_by_cell(EXPERIMENT, recall, {cell: titles[cell] for cell in signal_cells}, [*candidates, TREE, FILTER], f"recall_by_cell_{stage}.png")


def main():
    """Command line: summarize one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("development", "confirmation"))
    parser.add_argument("--new", help="The frozen method (confirmation).")
    args = parser.parse_args()
    summarize(args.stage, args.new)


if __name__ == "__main__":
    main()
