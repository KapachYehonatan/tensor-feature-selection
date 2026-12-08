"""Bernoulli-join: cluster features whose detection patterns are strongly phi-correlated."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from methods.clustering.aggregation import cluster_members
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
class BacteriumJoin(BernoulliJoin):
    """Bernoulli-join using only edges inside one bacterium: gene modules co-detected within one genome."""

    def fit(self, X, context):
        """Keep the edges between features of the same bacterium, then partition.

        Args:
            X: Samples × features matrix.
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × 1), info.
        """
        i, j, phi = self.within_bacterium_edges(X, context)
        labels, info = self.partition(i, j, phi, X.shape[1])
        return labels[:, None], dict(info, n_edges_requested=len(i))

    def within_bacterium_edges(self, X, context):
        """Phi edges between features of the same bacterium, sorted by (i, j) as phi_edges returns them.

        The context's graph is filtered if it matches this threshold; otherwise phi is computed inside each
        bacterium only (about 2% of all pairs), which gives the same edges.

        Args:
            X: Samples × features matrix.
            context: FeatureContext with the feature axes.

        Returns:
            i, j (int32), phi (float32) edge arrays.
        """
        bacterium = context.axes[:, 0]
        if context.graph is not None and context.graph_threshold == self.threshold:
            i, j, phi = context.graph
            allowed = bacterium[i] == bacterium[j]
            return i[allowed], j[allowed], phi[allowed]
        X = sparse.csc_matrix(X)
        parts = [(np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32))]
        for members in cluster_members(bacterium)[1]:
            if len(members) > 1:
                i, j, phi = phi_edges(X[:, members], self.threshold, self.workers)
                parts.append((members[i].astype(np.int32), members[j].astype(np.int32), phi))
        i, j, phi = (np.concatenate([part[k] for part in parts]) for k in range(3))
        del parts
        order = np.argsort((i.astype(np.uint64) << np.uint64(32)) | j.astype(np.uint64))  # pairs are unique
        return i[order], j[order], phi[order]


@dataclass(frozen=True)
class SignedBacteriumJoin(BacteriumJoin):
    """BacteriumJoin on positive edges only (phi >= threshold): genes that replace each other (anti-co-detected) are
    never joined, so the mean of a cluster's members does not mix opposite detection patterns."""

    def within_bacterium_edges(self, X, context):
        """Edges inside one bacterium with phi >= threshold.

        Args:
            X: Samples × features matrix.
            context: FeatureContext with the feature axes.

        Returns:
            i, j (int32), phi (float32) edge arrays, sorted by (i, j).
        """
        i, j, phi = super().within_bacterium_edges(X, context)
        positive = phi > 0
        return i[positive], j[positive], phi[positive]

