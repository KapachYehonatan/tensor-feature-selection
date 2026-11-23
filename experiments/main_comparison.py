"""E3: four methods (bacteria / gene collapse, Bernoulli-join, Bins e-value) across the 16 cohorts."""
from functools import partial

from datasets.catalog import REAL_DATASETS
from experiments.runner import Experiment, main
from methods.clustering import AxisCollapse, BernoulliJoin, Identity
from methods.correction import by, ebh
from methods.method import Method
from methods.statistical_tests import bins_evalue, mann_whitney
from reporting.plots import plot_comparison

METHODS = (
    Method("Bacteria-collapsed", AxisCollapse("bacteria"), mann_whitney, partial(by, alpha=.10)),
    Method("Gene-collapsed", AxisCollapse("gene"), mann_whitney, partial(by, alpha=.10)),
    Method("Bernoulli-join", BernoulliJoin(), mann_whitney, partial(by, alpha=.10)),
    Method("Bins e-value", Identity(), bins_evalue, partial(ebh, alpha=.10), count_filtered=True),
)
EXPERIMENT = Experiment("main_comparison", REAL_DATASETS, METHODS)

if __name__ == "__main__":
    main(EXPERIMENT, plot_comparison)
