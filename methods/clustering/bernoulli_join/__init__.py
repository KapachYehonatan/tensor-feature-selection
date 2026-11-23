"""Bernoulli-join: cluster features whose detection patterns are strongly phi-correlated."""
from dataclasses import dataclass

import numpy as np

from methods.clustering.bernoulli_join.leiden import leiden_labels
from methods.clustering.bernoulli_join.phi_graph import phi_edges


@dataclass(frozen=True)
class BernoulliJoin:
    """Exact |phi| >= threshold graph on detections, partitioned by Leiden modularity.

    Weights are |phi|, so strongly anti-correlated features are joined too. The
    threshold is raised by step only if the graph exceeds max_edges.
    """
    threshold: float = .70
    step: float = .05
    max_edges: int = 500_000_000
    resolution: float = 1.0
    seed: int = 17729
    workers: int = 4

    def fit(self, X, context):
        """Build (or reuse) the phi graph and partition it.

        Args:
            X: Samples × features matrix (fitting rows only).
            context: FeatureContext; its graph is reused if built at this threshold.

        Returns:
            labels (features × 1), info (effective threshold, edge and component counts).
        """
        i, j, phi = self.edges(X, context)
        labels, info = self.partition(i, j, phi, X.shape[1])
        return labels[:, None], dict(info, n_edges_requested=len(i))

    def edges(self, X, context):
        """Phi edges at this threshold: the context's graph if it matches, else computed.

        Args:
            X: Samples × features matrix.
            context: FeatureContext.

        Returns:
            i, j, phi edge arrays.
        """
        if context.graph is not None and context.graph_threshold == self.threshold:
            return context.graph
        return phi_edges(X, self.threshold, self.workers)

    def partition(self, i, j, phi, n_features, threshold=None):
        """Leiden partition of the given edges with this join's settings.

        Args:
            i, j, phi: Edges.
            n_features: Number of features.
            threshold: Requested threshold (default: this join's threshold).

        Returns:
            labels (one per feature), info.
        """
        return leiden_labels(i, j, phi, n_features, self.threshold if threshold is None else threshold,
                             self.step, self.max_edges, self.resolution, self.seed)


@dataclass(frozen=True)
class ConstrainedJoin(BernoulliJoin):
    """Bernoulli-join using only edges inside one bacterium or inside one gene.

    constraint="same_bacterium": gene modules co-detected within one genome.
    constraint="same_gene": species whose copies of one gene are co-detected.
    """
    constraint: str = "same_bacterium"

    def fit(self, X, context):
        """Keep the edges allowed by the constraint, then partition.

        Args:
            X: Samples × features matrix.
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × 1), info.
        """
        i, j, phi = self.edges(X, context)
        axis = context.axes[:, 0 if self.constraint == "same_bacterium" else 1]
        allowed = axis[i] == axis[j]
        labels, info = self.partition(i[allowed], j[allowed], phi[allowed], X.shape[1])
        return labels[:, None], dict(info, n_edges_requested=int(allowed.sum()))


@dataclass(frozen=True)
class HierarchicalJoin(BernoulliJoin):
    """Bernoulli-join refined inside each cluster at higher thresholds (nested levels).

    Level 1 is the Bernoulli-join. Each next level keeps the edges with |phi| at least
    its threshold (and at least the previous effective threshold) whose ends share a
    cluster of the previous level, and partitions them again with Leiden.
    """
    refine: tuple = (.80, .90)

    def fit(self, X, context):
        """Partition at the base threshold, then refine level by level.

        Args:
            X: Samples × features matrix.
            context: FeatureContext.

        Returns:
            labels (features × levels, coarse to fine), info of every level.
        """
        i, j, phi = self.edges(X, context)
        weight = np.abs(phi)
        labels, info = self.partition(i, j, phi, X.shape[1])
        levels, infos = [labels], [info]
        for threshold in self.refine:
            threshold = max(threshold, infos[-1]["effective_threshold"])
            inside = (weight >= np.float32(threshold)) & (levels[-1][i] == levels[-1][j])
            labels, info = self.partition(i[inside], j[inside], phi[inside], X.shape[1], threshold)
            levels.append(labels)
            infos.append(info)
        return np.column_stack(levels), dict(levels=infos)
