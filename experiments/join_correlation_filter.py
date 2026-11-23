"""E4: Bernoulli-join with and without a greedy Pearson filter on its clusters."""
from functools import partial

from datasets.catalog import NEW_DATASETS
from experiments.runner import Experiment, main
from methods.clustering import BernoulliJoin
from methods.correction import by
from methods.method import Method
from methods.selection import correlation_filter
from methods.statistical_tests import mann_whitney
from reporting.plots import plot_join_filter

THRESHOLDS = (.8, .7)
METHODS = (Method("Bernoulli-join", BernoulliJoin(), mann_whitney, partial(by, alpha=.10)),) + tuple(
    Method(f"Join + filter {t}", BernoulliJoin(), mann_whitney, partial(by, alpha=.10),
           selection=partial(correlation_filter, threshold=t))
    for t in THRESHOLDS)
EXPERIMENT = Experiment("join_correlation_filter", ("QinJ_2012", "NielsenHB_2014_unique") + NEW_DATASETS, METHODS)

if __name__ == "__main__":
    main(EXPERIMENT, plot_join_filter)
