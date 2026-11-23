"""Stage 1: clusterings, aggregations, label-free metrics and the exact Bernoulli-join graph."""
import unittest

import numpy as np
from scipy import sparse

from evaluation.clustering import (captured_dependence, go_coherence, random_partition, representativeness,
                                   residual_redundancy, taxonomic_coherence)
from methods.clustering import (AxisCollapse, BernoulliJoin, BlockCoClustering, ConstrainedJoin, FeatureContext,
                                HierarchicalJoin, Identity, PhiComponents, TaxonomyGeneHierarchy, TaxonomyHierarchy,
                                represent)
from methods.clustering.aggregation import detected_fraction, first_component, maximum, mean, medoid
from methods.clustering.bernoulli_join.leiden import fallback_thresholds, leiden_labels
from methods.clustering.bernoulli_join.phi_graph import EPSILON, phi_edges


def brute_force_edges(X, threshold):
    """All pairs with |phi| >= threshold from a dense phi computation."""
    detected = (X.toarray() > 0).astype(np.int64)
    n = detected.shape[0]
    support = detected.sum(axis=0)
    overlap = detected.T @ detected
    i, j = np.triu_indices(detected.shape[1], k=1)
    r, s, c = support[i], support[j], overlap[i, j]
    valid = (r > 0) & (r < n) & (s > 0) & (s < n)
    phi = np.zeros(len(i))
    phi[valid] = (n * c[valid] - r[valid] * s[valid]) / np.sqrt(
        r[valid].astype(float) * s[valid] * (n - r[valid]) * (n - s[valid]))
    keep = valid & ((phi + EPSILON >= threshold) | (phi - EPSILON <= -threshold))
    return i[keep], j[keep], phi[keep].astype(np.float32)


def correlated_detections(n_samples, n_blocks, rng):
    """Random sparse values with duplicated, complemented, noisy and dense columns."""
    columns = []
    for _ in range(n_blocks):
        base = rng.random(n_samples) < rng.uniform(.05, .6)
        columns += [base, base, ~base, base ^ (rng.random(n_samples) < .05), rng.random(n_samples) < .3]
    columns.append(np.ones(n_samples, bool))
    detected = np.column_stack(columns)
    return sparse.csr_matrix(detected * rng.uniform(.1, 5, detected.shape))


class BernoulliGraphTests(unittest.TestCase):
    def test_phi_edges_match_brute_force(self):
        rng = np.random.default_rng(0)
        for n_samples, threshold in ((40, .7), (130, .7), (130, .5), (70, .9)):
            X = correlated_detections(n_samples, 30, rng)
            expected = brute_force_edges(X, threshold)
            for workers in (1, 3):
                i, j, phi = phi_edges(X, threshold, workers)
                np.testing.assert_array_equal(i, expected[0])
                np.testing.assert_array_equal(j, expected[1])
                np.testing.assert_array_equal(phi, expected[2])
            self.assertTrue(np.any(phi < 0) and np.any(phi == 1))

    def test_leiden_separates_cliques_and_keeps_singletons(self):
        i = np.array([0, 0, 1, 3, 3, 4])
        j = np.array([1, 2, 2, 4, 6, 6])
        phi = np.array([.9, .8, -.9, .95, .9, .85], dtype=np.float32)
        labels, info = leiden_labels(i, j, phi, 8, .7, .05, 10, 1.0, 17729)
        np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 2, 1, 3])
        self.assertEqual(info["n_components"], 2)

    def test_edge_limit_raises_threshold(self):
        i, j = np.array([0, 2, 4]), np.array([1, 3, 5])
        phi = np.array([.72, .81, .9], dtype=np.float32)
        labels, info = leiden_labels(i, j, phi, 6, .7, .05, 2, 1.0, 1)
        self.assertEqual(info["effective_threshold"], .75)
        np.testing.assert_array_equal(labels, [0, 1, 2, 2, 3, 3])
        self.assertEqual(fallback_thresholds(.7), [.7, .75, .8, .85, .9, .95, 1.])

    def test_bernoulli_join_groups_duplicates(self):
        rng = np.random.default_rng(1)
        X = correlated_detections(60, 10, rng)
        labels, info = BernoulliJoin(workers=1).fit(X, toy_context(X.shape[1]))
        self.assertEqual(labels.shape, (X.shape[1], 1))
        self.assertEqual(labels[0, 0], labels[1, 0])
        self.assertEqual(labels[0, 0], 0)


def toy_context(n_features, X=None):
    """Axes (3 bacteria, genes in triples), a two-genus taxonomy and, if X is given, its phi graph."""
    bacterium, gene = np.arange(n_features) % 3, np.arange(n_features) // 3
    taxonomy = np.column_stack([bacterium, bacterium // 2, np.zeros((n_features, 3), int), np.full(n_features, -1)])
    graph = phi_edges(X, .7, 1) if X is not None else None
    return FeatureContext(np.column_stack((bacterium, gene)), taxonomy, graph, .7 if graph else None)


def is_nested(coarse, fine):
    """True if every fine cluster lies inside one coarse cluster."""
    pairs = np.unique(np.column_stack((fine, coarse)), axis=0)
    return len(pairs) == len(np.unique(fine))


class StructuredClusteringTests(unittest.TestCase):
    def test_hierarchies_are_nested(self):
        X = correlated_detections(80, 12, np.random.default_rng(2))
        context = toy_context(X.shape[1], X)
        for procedure in (TaxonomyHierarchy(), TaxonomyGeneHierarchy(), HierarchicalJoin(workers=1),
                          PhiComponents(workers=1), BlockCoClustering(gene_join=BernoulliJoin(workers=1))):
            labels, _ = procedure.fit(X, context)
            self.assertGreater(labels.shape[1], 1)
            for level in range(1, labels.shape[1]):
                self.assertTrue(is_nested(labels[:, level - 1], labels[:, level]), type(procedure).__name__)
        # Taxonomy x gene: the coarsest level is the gene, the finest is the feature itself
        labels, _ = TaxonomyGeneHierarchy().fit(X, context)
        self.assertEqual(len(np.unique(labels[:, 0])), len(np.unique(context.axes[:, 1])))
        self.assertEqual(len(np.unique(labels[:, -1])), X.shape[1])

    def test_constrained_joins_stay_within_one_axis(self):
        X = correlated_detections(80, 12, np.random.default_rng(3))
        context = toy_context(X.shape[1], X)
        for constraint, axis in (("same_bacterium", 0), ("same_gene", 1)):
            labels, _ = ConstrainedJoin(constraint=constraint, workers=1).fit(X, context)
            per_cluster = np.unique(np.column_stack((labels[:, 0], context.axes[:, axis])), axis=0)
            self.assertEqual(len(per_cluster), len(np.unique(labels[:, 0])))


class AggregationTests(unittest.TestCase):
    def test_aggregations_on_a_toy_matrix(self):
        X = sparse.csr_matrix([[1., 0, 3], [2, 2, 0], [0, 4, 1], [3, 1, 2]])
        labels, rows = np.array([0, 0, 1]), np.arange(4)
        np.testing.assert_allclose(mean(X, labels)[0].toarray(), [[.5, 3], [2, 0], [2, 1], [2, 2]])
        np.testing.assert_allclose(detected_fraction(X, labels)[0].toarray(), [[.5, 1], [1, 0], [.5, 1], [1, 1]])
        np.testing.assert_allclose(maximum(X, labels)[0].toarray(), [[1, 3], [2, 0], [4, 1], [3, 2]])
        component = first_component(X, labels, rows)[0].toarray()
        np.testing.assert_array_equal(component[:, 1], X.toarray()[:, 2])  # singletons keep their values
        self.assertGreater(np.corrcoef(component[:, 0], X.toarray()[:, :2].mean(axis=1))[0, 1], 0)
        chosen = medoid(X, labels, rows)[0].toarray()[:, 0]
        self.assertTrue(any(np.array_equal(chosen, X.toarray()[:, j]) for j in (0, 1)))


class ClusteringMetricTests(unittest.TestCase):
    def test_metrics_on_hand_made_cases(self):
        graph = (np.array([0, 2]), np.array([1, 3]), np.array([.9, .75], dtype=np.float32))
        self.assertEqual(captured_dependence(np.array([0, 0, 1, 1]), graph, .7), 1)
        self.assertEqual(captured_dependence(np.arange(4), graph, .7), 0)
        self.assertEqual(captured_dependence(np.array([0, 0, 1, 2]), graph, .8), 1)

        # Two identical members: the mean equals each member, and two copies are fully redundant
        x = np.array([[0., 1], [1, 2], [3, 0], [5, 4], [2, 2]])
        X = sparse.csr_matrix(np.column_stack((x[:, 0], x[:, 0], x[:, 1])))
        labels = np.array([0, 0, 1])
        Z, ids = mean(X, labels)
        self.assertAlmostEqual(representativeness(X, labels, Z, ids)["representativeness"], 1)
        self.assertAlmostEqual(residual_redundancy(sparse.hstack([Z, Z[:, :1]]))["redundancy_median"], 1)

        # Taxonomy: cluster {0, 1} shares a genus but not a species; cluster {2, 3} shares a species
        taxonomy = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0]])
        coherence = taxonomic_coherence(np.array([0, 0, 1, 1]), taxonomy)
        self.assertEqual(coherence["taxonomy_species"], .5)
        self.assertEqual(coherence["taxonomy_genus"], 1)

        # GO: genes 0 and 1 share one of two terms (Jaccard 0.5); gene 2 is not annotated
        go = sparse.csr_matrix(np.array([[1, 1], [0, 1], [0, 0]], dtype=bool))
        result = go_coherence(np.array([0, 0, 0]), np.array([0, 1, 2]), go)
        self.assertAlmostEqual(result["go_coherence"], .5)
        self.assertEqual(result["go_cluster_coverage"], 1)
        np.testing.assert_array_equal(np.sort(random_partition(np.array([0, 0, 1]))), [0, 0, 1])


class SimpleClusteringTests(unittest.TestCase):
    def test_axis_collapse_and_cluster_means(self):
        context = FeatureContext(np.array([[0, 5], [0, 6], [2, 5]]))
        X = sparse.csr_matrix([[1., 3, 0], [2, 0, 4], [0, 0, 0]])
        labels, _ = AxisCollapse("bacteria").fit(X, context)
        Z, ids = mean(X, labels[:, 0])
        np.testing.assert_array_equal(ids, [0, 2])
        np.testing.assert_allclose(Z.toarray(), [[2, 0], [1, 4], [0, 0]])
        labels, _ = AxisCollapse("gene").fit(X, context)
        np.testing.assert_array_equal(mean(X, labels[:, 0])[1], [5, 6])
        labels, _ = Identity().fit(X, context)
        np.testing.assert_array_equal(mean(X, labels[:, 0])[0].toarray(), X.toarray())
        # The first cluster is constant on the training rows 0-1 and is dropped
        Z, ids = represent(sparse.csr_matrix([[1., 0, 2], [1, 3, 0], [5, 1, 1]]), np.array([0, 1, 2]), np.array([0, 1]))
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(Z.toarray(), [[0, 2], [3, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
