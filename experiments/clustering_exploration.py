"""E5 (exploratory): stage 1 clustering procedures × aggregations, scored by five label-free metrics."""
from dataclasses import replace
import argparse

from experiments.runner import Experiment, run_clustering_evaluation
from methods.clustering import (AGGREGATIONS, AxisCollapse, BacteriumJoin, BernoulliJoin, BlockCoClustering,
                                Identity, LatentComponentJoin, RandomControl, SquaredWard)
from reporting.plots import plot_clustering

PROCEDURES = {
    "Identity": Identity(),
    "Bacteria collapse": AxisCollapse("bacteria"),
    "Gene collapse": AxisCollapse("gene"),
    "Bernoulli-join": BernoulliJoin(),
    "Bernoulli-join - bacteria": BacteriumJoin(),  # class name kept: it is part of the cache key
    "Block co-clustering": BlockCoClustering(),
    "Ward ρ² - bacteria": SquaredWard(),  # one partition per merge-level rule (E9); E6 ran levels 0.5 / 0.7 / 0.9
    "PC1 ρ² - bacteria": LatentComponentJoin(),  # scalable ClustOfVar, rules as Ward
    "Random control": RandomControl(BernoulliJoin()),  # Bernoulli-join sizes, random members
}
EXPERIMENT = Experiment("clustering_exploration", ("JoS_2022", "QinJ_2012"), methods=())


def main():
    """Command line: score the procedures on the chosen datasets, then draw the figures."""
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
