"""E12: the shortlisted methods through stages 2-4 on 16 cohorts, redrawn from saved tables (no fitting).

Six methods: Identity, Bacteria collapse, Gene collapse, Bernoulli-join - bacteria, Ward ρ² - bacteria fitted-fixed
and average linkage at r = 0.7. Bernoulli-join and PC1 ρ² are left out for now: they behave like
Bernoulli-join - bacteria and Ward ρ². The rows are copied from the E11b tables (which hold the E9 rows of the other
methods); the stage 1 metrics are read from E6 and E11b. Log entry: docs/research_log.md, E12.
"""
from dataclasses import replace
import argparse

import pandas as pd

from experiments.average_linkage import AVERAGE, EXPERIMENT as E11B
from experiments.merge_criterion import TABLES, WARD
from experiments.pipeline_comparison import E6_TABLES, plot_stage1
from reporting.plots import plot_comparison, plot_pipeline_summary

NAMES = ("Identity", "Bacteria collapse", "Gene collapse", "Bernoulli-join - bacteria", WARD, AVERAGE)
EXPERIMENT = replace(E11B, name="method_shortlist", methods=tuple(m for m in E11B.methods if m.name in NAMES))
STAGE1_TABLES = (E6_TABLES, E11B.tables)


def copy_tables(experiment):
    """Copy the shortlisted methods' rows of the E11b tables into this experiment's tables.

    Args:
        experiment: The Experiment.
    """
    experiment.tables.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        table = pd.read_csv(E11B.tables / name)
        table[table.method.isin(NAMES)].to_csv(experiment.tables / name, index=False)


def main():
    """Command line: copy the rows (unless --plot-only), then draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from the copied tables.")
    args = parser.parse_args()
    if not args.plot_only:
        copy_tables(EXPERIMENT)
    plot_comparison(EXPERIMENT)
    plot_pipeline_summary(EXPERIMENT, STAGE1_TABLES)
    plot_stage1(EXPERIMENT, STAGE1_TABLES)


if __name__ == "__main__":
    main()
