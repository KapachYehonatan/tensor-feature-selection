"""Leiden modularity clustering of the |phi| graph, one connected component at a time."""
from decimal import Decimal, ROUND_FLOOR
import random

import igraph as ig
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def leiden_labels(i, j, phi, n_features, threshold, step, max_edges, resolution, seed):
    """Cluster features from their phi edges; features without edges become singletons.

    Args:
        i, j: Edge endpoints (column positions, i < j, sorted by (i, j)).
        phi: Signed phi of each edge; the edge weight is |phi|.
        n_features: Number of features (graph vertices).
        threshold, step, max_edges: Requested threshold, its fallback step and the edge limit.
        resolution: Modularity resolution of the whole graph.
        seed: Base random seed; the c-th component uses seed + c.

    Returns:
        labels: Cluster per feature, numbered by each cluster's first feature.
        info: Effective threshold, number of edges and of connected components.
    """
    weight = np.abs(phi)

    # Keep the graph within the edge limit of Leiden (a memory limit, not a statistical choice)
    effective = threshold
    if len(weight) > max_edges:
        effective = next(t for t in fallback_thresholds(threshold, step)
                         if np.count_nonzero(weight >= np.float32(t)) <= max_edges)
        keep = weight >= np.float32(effective)
        i, j, weight = i[keep], j[keep], weight[keep]

    # Leiden per component; scaling the resolution by the component's weight share keeps the global objective
    components = edges_by_component(i, j, n_features)
    total_weight = float(weight.sum(dtype=np.float64))
    labels = np.full(n_features, -1, dtype=np.int64)
    next_label = 0
    for rank, edges in enumerate(components):
        component_resolution = resolution * float(weight[edges].sum(dtype=np.float64)) / total_weight
        vertices, membership = leiden_component(i[edges], j[edges], weight[edges], component_resolution, seed + rank)
        labels[vertices] = membership + next_label
        next_label += membership.max() + 1

    # Features without edges are singletons
    alone = np.flatnonzero(labels < 0)
    labels[alone] = next_label + np.arange(len(alone))
    info = dict(effective_threshold=effective, n_edges=len(weight), n_components=len(components))
    return renumber_by_first_feature(labels), info


def edges_by_component(i, j, n_features):
    """Group edges by connected component, components ordered by their smallest feature.

    Args:
        i, j: Edge endpoints, sorted by (i, j).
        n_features: Number of vertices.

    Returns:
        List of edge-index arrays, one per component with edges; edges keep their (i, j) order.
    """
    if not len(i):
        return []
    adjacency = sparse.coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_features, n_features))
    _, component = connected_components(adjacency, directed=False)
    edge_component = component[i]
    order = np.argsort(edge_component, kind="stable")
    boundaries = np.flatnonzero(np.diff(edge_component[order])) + 1
    groups = np.split(order, boundaries)
    # Edges are sorted by i, so a component's first edge starts at its smallest feature
    smallest_feature = [i[group[0]] for group in groups]
    return [groups[k] for k in np.argsort(smallest_feature)]


def leiden_component(i, j, weight, resolution, seed):
    """Weighted modularity Leiden on one connected component.

    Args:
        i, j: Edge endpoints (global feature positions).
        weight: Edge weights.
        resolution: Modularity resolution for this component.
        seed: Random seed.

    Returns:
        vertices: Sorted feature positions of the component, membership: cluster of each.
    """
    vertices = np.unique(np.r_[i, j])
    # Edges pair by pair and weights as an array: a 2-column array or a weight attribute would first become
    # Python lists (about 150 bytes per edge); the graph and the partition are the same
    graph = ig.Graph(n=len(vertices), edges=zip(np.searchsorted(vertices, i), np.searchsorted(vertices, j)),
                     directed=False)
    ig.set_random_number_generator(random.Random(seed))
    partition = graph.community_leiden(objective_function="modularity", weights=weight,
                                       resolution=resolution, n_iterations=-1)
    return vertices, np.asarray(partition.membership, dtype=np.int64)


def renumber_by_first_feature(labels):
    """Renumber clusters 0, 1, ... in order of their first feature, so labels do not depend on fitting order.

    Args:
        labels: Cluster label per feature.

    Returns:
        Renumbered labels.
    """
    _, first_feature, inverse = np.unique(labels, return_index=True, return_inverse=True)
    new_label = np.empty(len(first_feature), dtype=np.int64)
    new_label[np.argsort(first_feature)] = np.arange(len(first_feature))
    return new_label[inverse.ravel()]


def fallback_thresholds(start, step=.05):
    """Threshold grid: start, then the multiples of step above it, then 1.

    Decimal arithmetic keeps the grid exact (0.75, 0.8, ... rather than 0.7500000001).

    Args:
        start: Requested threshold.
        step: Grid step.

    Returns:
        List of thresholds in increasing order.
    """
    values = [float(start)]
    first, increment = Decimal(str(start)), Decimal(str(step))
    candidate = (first / increment).to_integral_value(rounding=ROUND_FLOOR) * increment + increment
    while candidate < 1:
        values.append(float(candidate))
        candidate += increment
    if values[-1] != 1.:
        values.append(1.)
    return values
