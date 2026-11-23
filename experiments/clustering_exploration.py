"""E5 (exploratory): stage 1 clustering procedures × aggregations, scored by label-free metrics."""
import argparse

from experiments.runner import Experiment, run_clustering_evaluation
from methods.clustering import (AGGREGATIONS, AxisCollapse, BernoulliJoin, BlockCoClustering, ConstrainedJoin,
                                HierarchicalJoin, Identity, PhiComponents, TaxonomyGeneHierarchy, TaxonomyHierarchy)
from reporting.plots import plot_clustering

PROCEDURES = {
    "Identity": Identity(),
    "Bacteria collapse": AxisCollapse("bacteria"),
    "Gene collapse": AxisCollapse("gene"),
    "Taxonomy hierarchy": TaxonomyHierarchy(),
    "Taxonomy x gene hierarchy": TaxonomyGeneHierarchy(),
    "Bernoulli-join": BernoulliJoin(),
    "Bacterium-constrained join": ConstrainedJoin(constraint="same_bacterium"),
    "Gene-constrained join": ConstrainedJoin(constraint="same_gene"),
    "Hierarchical join": HierarchicalJoin(),
    "Phi components": PhiComponents(),
    "Block co-clustering": BlockCoClustering(),
}
EXPERIMENT = Experiment("clustering_exploration", ("JoS_2022", "QinJ_2012"), methods=())


def main():
    """Command line: score the procedures on the chosen datasets, then draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(EXPERIMENT.datasets))
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from saved tables.")
    args = parser.parse_args()
    if not args.plot_only:
        run_clustering_evaluation(Experiment(EXPERIMENT.name, tuple(args.datasets), ()), PROCEDURES, AGGREGATIONS)
    plot_clustering(EXPERIMENT)


if __name__ == "__main__":
    main()
