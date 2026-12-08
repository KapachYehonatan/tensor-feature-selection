"""Stage 1: group features into clusters and represent each cluster by one feature.

A clustering is a frozen dataclass (its settings form the cache key) with
fit(X, context) -> (labels, info):
    labels: features × levels integer array of nested partitions, coarse to fine
            (one column for a flat clustering);
    info: dict of diagnostics.
Clusterings never use the labels y. An aggregation (see aggregation.py) then turns
each cluster into one feature.
"""
from dataclasses import dataclass

import numpy as np

from datasets.loading import AXIS_NAMES
from methods.clustering.agglomerative import (AverageLinkage, ClusterMerge, CorrelationJoin, LatentComponentJoin,
                                              SignedAverageLinkage, SquaredWard)
from methods.clustering.aggregation import AGGREGATIONS, mean
from methods.clustering.bernoulli_join import BacteriumJoin, BernoulliJoin, SignedBacteriumJoin
from methods.clustering.structured import BlockCoClustering


@dataclass
class FeatureContext:
    """What a clustering may use besides the data matrix, for the kept features.

    axes: features × 2 array of (bacterium, gene) indices.
    taxonomy: features × 6 taxon codes of the feature's bacterium (species ... phylum),
        -1 if unknown; None when not loaded.
    graph: (i, j, phi) exact phi edges of the same rows and features, or None.
    graph_threshold: Minimum |phi| of the edges in graph.
    """
    axes: np.ndarray
    taxonomy: np.ndarray | None = None
    graph: tuple | None = None
    graph_threshold: float | None = None


@dataclass(frozen=True)
class Identity:
    """Every feature is its own cluster (raw tensor cells)."""

    def fit(self, X, context):
        """One cluster per feature.

        Args:
            X: Samples × features matrix.
            context: FeatureContext (unused).

        Returns:
            labels (features × 1, column positions), empty info dict.
        """
        return np.arange(X.shape[1])[:, None], {}


@dataclass(frozen=True)
class AxisCollapse:
    """Collapse the tensor along one axis: all features sharing a bacterium (or gene) form a cluster."""
    axis: str

    def fit(self, X, context):
        """Cluster features by their index along the kept axis.

        Args:
            X: Samples × features matrix (unused).
            context: FeatureContext with the feature axes.

        Returns:
            labels (features × 1, bacterium or gene index), empty info dict.
        """
        return context.axes[:, AXIS_NAMES.index(self.axis)][:, None], {}


@dataclass(frozen=True)
class RandomControl:
    """A base partition with its labels shuffled across features: same cluster sizes, random members."""
    base: object = BernoulliJoin()
    seed: int = 42

    def fit(self, X, context):
        """Fit the base clustering, then shuffle its labels.

        Args:
            X: Samples × features matrix.
            context: FeatureContext of the base clustering.

        Returns:
            labels (features × levels), info of the base clustering.
        """
        labels, info = self.base.fit(X, context)
        return self.shuffle(labels), info

    def shuffle(self, labels):
        """Permute the features of every level with one seeded permutation.

        Args:
            labels: features × levels base labels.

        Returns:
            Shuffled labels of the same shape.
        """
        return labels[np.random.default_rng(self.seed).permutation(len(labels))]


def represent(X, labels, train, aggregation=mean):
    """Cluster features for all samples, keeping the clusters that vary in training.

    Args:
        X: All samples × features matrix.
        labels: Cluster label per feature (one partition, fitted without y).
        train: Training row indices (fitting rows of the aggregation).
        aggregation: Function (X, labels, rows) -> (Z, ids), see aggregation.py.

    Returns:
        Z: samples × clusters matrix (CSR), ids: cluster label of each Z column.
    """
    Z, ids = aggregation(X, labels, train)
    # Clusters constant on the training rows cannot be tested
    Z_train = Z[train]
    varies = Z_train.max(axis=0).toarray().ravel() > Z_train.min(axis=0).toarray().ravel()
    return Z[:, varies].tocsr(), ids[varies]

