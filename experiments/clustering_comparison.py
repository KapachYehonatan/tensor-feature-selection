"""E6: stage 1 only. Every clustering procedure × aggregation on all 16 cohorts (full data), five label-free metrics."""
from dataclasses import replace
import argparse

from datasets.catalog import REAL_DATASETS
from experiments.clustering_exploration import PROCEDURES
from experiments.runner import Experiment, run_clustering_evaluation
from methods.clustering import AGGREGATIONS
from reporting.plots import plot_clustering

EXPERIMENT = Experiment("clustering_comparison", REAL_DATASETS, methods=())


def main():
    """Command line: score the procedures on all cohorts (or the chosen ones), then draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(EXPERIMENT.datasets))
    parser.add_argument("--workers", type=int, default=EXPERIMENT.workers, help="Threads of every step.")
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from saved tables.")
    args = parser.parse_args()
    if not args.plot_only:
        run_clustering_evaluation(replace(EXPERIMENT, datasets=tuple(args.datasets), workers=args.workers),
                                  PROCEDURES, AGGREGATIONS)
    plot_clustering(EXPERIMENT)


if __name__ == "__main__":
    main()
