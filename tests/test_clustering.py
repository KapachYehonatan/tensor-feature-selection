"""Stage 1: clusterings, aggregations, label-free metrics and the exact Bernoulli-join graph."""
import unittest

import numpy as np
from scipy import sparse, stats
from scipy.cluster.hierarchy import linkage

from evaluation.clustering import (cluster_similarity, feature_fidelity, fidelity, go_lift, go_null, inflation,
                                   information_content, member_mean_correlation,
                                   redundancy_reduction, simgic, simgic_weights)
from methods.clustering import (AverageLinkage, AxisCollapse, BacteriumJoin, BernoulliJoin, BlockCoClustering,
                                ClusterMerge, CorrelationJoin, FeatureContext, Identity, LatentComponentJoin,
                                RandomControl, SignedBacteriumJoin, SquaredWard, represent)
from methods.clustering.agglomerative import (RULES, average_levels, latent_component_merges, nearest_neighbours,
                                              squared_ward_tree,
                                              rank1_direction, rank1_merged, rule_levels, shuffle_maxima,
                                              summary_merges, ward_levels, ward_linkage)
from methods.clustering.aggregation import detected_fraction, mean, medoid, standardized_ranks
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
    def test_block_levels_are_nested(self):
        X = correlated_detections(80, 12, np.random.default_rng(2))
        context = toy_context(X.shape[1], X)
        labels, _ = BlockCoClustering(heights=(.7, .3), workers=1).fit(X, context)
        self.assertEqual(labels.shape[1], 2)
        self.assertTrue(is_nested(labels[:, 0], labels[:, 1]))

    def test_bacterium_join_stays_within_one_bacterium(self):
        X = correlated_detections(80, 12, np.random.default_rng(3))
        context = toy_context(X.shape[1], X)
        labels, _ = BacteriumJoin(workers=1).fit(X, context)
        per_cluster = np.unique(np.column_stack((labels[:, 0], context.axes[:, 0])), axis=0)
        self.assertEqual(len(per_cluster), len(np.unique(labels[:, 0])))

    def test_bacterium_join_edges_per_bacterium_equal_filtered_graph(self):
        X = correlated_detections(80, 12, np.random.default_rng(4))
        context = toy_context(X.shape[1], X)
        join = BacteriumJoin(workers=1)
        filtered = join.within_bacterium_edges(X, context)
        per_bacterium = join.within_bacterium_edges(X, toy_context(X.shape[1]))
        self.assertGreater(len(filtered[0]), 0)
        for expected, actual in zip(filtered, per_bacterium):
            np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(join.fit(X, context)[0], join.fit(X, toy_context(X.shape[1]))[0])

    def test_signed_bacterium_join_equals_unsigned_without_negative_edges(self):
        rng = np.random.default_rng(6)
        bases = rng.random((80, 4)) < rng.uniform(.1, .5, 4)
        # Columns c and c + 3 share a base and a bacterium (bacterium = c % 3)
        detected = bases[:, np.arange(24) // 6] ^ (rng.random((80, 24)) < .03)
        X = sparse.csr_matrix(detected * rng.uniform(.1, 5, detected.shape))
        context = toy_context(X.shape[1])
        unsigned = BacteriumJoin(workers=1)
        phi = unsigned.within_bacterium_edges(X, context)[2]
        self.assertGreater(len(phi), 0)
        self.assertTrue(np.all(phi > 0))
        np.testing.assert_array_equal(SignedBacteriumJoin(workers=1).fit(X, context)[0], unsigned.fit(X, context)[0])

    def test_signed_bacterium_join_keeps_exclusive_blocks_apart(self):
        rng = np.random.default_rng(5)
        base = rng.random(80) < .4
        detected = rng.random((80, 12)) < .3
        detected[:, [0, 3]] = base[:, None]  # a co-detected block in bacterium 0
        detected[:, [6, 9]] = ~base[:, None]  # its mutually exclusive partner, also in bacterium 0
        X = sparse.csr_matrix(detected * rng.uniform(.1, 5, detected.shape))
        context = toy_context(X.shape[1])
        unsigned = BacteriumJoin(workers=1).fit(X, context)[0][:, 0]
        signed = SignedBacteriumJoin(workers=1).fit(X, context)[0][:, 0]
        self.assertEqual(len(set(unsigned[[0, 3, 6, 9]])), 1)
        self.assertEqual(signed[0], signed[3])
        self.assertEqual(signed[6], signed[9])
        self.assertNotEqual(signed[0], signed[6])

    def test_random_control_keeps_sizes_and_is_reproducible(self):
        X = correlated_detections(80, 12, np.random.default_rng(3))
        context = toy_context(X.shape[1], X)
        base, _ = BernoulliJoin(workers=1).fit(X, context)
        shuffled, _ = RandomControl(BernoulliJoin(workers=1)).fit(X, context)
        np.testing.assert_array_equal(np.sort(np.bincount(shuffled[:, 0])), np.sort(np.bincount(base[:, 0])))
        self.assertFalse(np.array_equal(shuffled, base))
        np.testing.assert_array_equal(shuffled, RandomControl(BernoulliJoin(workers=1)).fit(X, context)[0])


class AggregationTests(unittest.TestCase):
    def test_aggregations_on_a_toy_matrix(self):
        X = sparse.csr_matrix([[1., 0, 3], [2, 2, 0], [0, 4, 1], [3, 1, 2]])
        labels, rows = np.array([0, 0, 1]), np.arange(4)
        np.testing.assert_allclose(mean(X, labels)[0].toarray(), [[.5, 3], [2, 0], [2, 1], [2, 2]])
        np.testing.assert_allclose(detected_fraction(X, labels)[0].toarray(), [[.5, 1], [1, 0], [.5, 1], [1, 1]])
        chosen = medoid(X, labels, rows)[0].toarray()[:, 0]
        self.assertTrue(any(np.array_equal(chosen, X.toarray()[:, j]) for j in (0, 1)))

    def test_medoid_matches_brute_force(self):
        rng = np.random.default_rng(4)
        X = correlated_detections(50, 8, rng)
        labels = rng.integers(0, 4, X.shape[1])
        Z, ids = medoid(X, labels, np.arange(50), block=7, batch=50 * 5)  # small blocks and batches
        ranks = standardized_ranks(X.toarray())
        correlation = np.abs(ranks.T @ ranks) / 50
        for column, cluster in enumerate(ids):
            members = np.flatnonzero(labels == cluster)
            best = members[np.argmax(correlation[np.ix_(members, members)].sum(axis=1))]
            np.testing.assert_array_equal(Z[:, column].toarray().ravel(), X[:, best].toarray().ravel())


class ClusteringMetricTests(unittest.TestCase):
    def test_inflation_matches_brute_force(self):
        rng = np.random.default_rng(6)
        X = correlated_detections(70, 10, rng)
        Z = mean(X, rng.integers(0, 20, X.shape[1]))[0].toarray()
        rho = stats.spearmanr(Z).statistic
        pairs = np.triu_indices(Z.shape[1], k=1)
        self.assertAlmostEqual(inflation(standardized_ranks(Z)), np.mean(69 * rho[pairs] ** 2), places=10)
        self.assertTrue(np.isnan(inflation(standardized_ranks(Z[:, :1]))))
        # Redundancy reduction anchors: raw level 0, chance level 1, half the excess 0.5
        self.assertEqual(redundancy_reduction(3., 3.), 0)
        self.assertEqual(redundancy_reduction(1., 3.), 1)
        self.assertEqual(redundancy_reduction(2., 3.), .5)

    def test_fidelity_matches_a_feature_loop(self):
        rng = np.random.default_rng(7)
        X = correlated_detections(40, 6, rng)
        labels = rng.integers(0, 5, X.shape[1])
        labels[0] = 99  # a singleton: its own column under the mean, so rho^2 = 1
        Z, ids = mean(X, labels)
        dense_X, dense_Z = X.toarray(), Z.toarray()
        expected = [stats.spearmanr(dense_X[:, j], dense_Z[:, np.searchsorted(ids, labels[j])]).statistic ** 2
                    for j in range(X.shape[1])]
        ranks, cluster_ranks = standardized_ranks(X.toarray()), standardized_ranks(Z.toarray())
        self.assertAlmostEqual(expected[0], 1)
        self.assertAlmostEqual(fidelity(ranks, labels, cluster_ranks, ids), np.mean(expected), places=10)
        np.testing.assert_allclose(feature_fidelity(ranks, labels, cluster_ranks, ids), expected, atol=1e-10)
        # A dropped cluster feature represents nothing: its members count as 0
        kept = ids != labels[1]
        dropped = np.mean(np.where(labels == labels[1], 0, expected))
        self.assertAlmostEqual(fidelity(ranks, labels, cluster_ranks[:, kept], ids[kept]), dropped, places=10)

    def test_go_lift_on_hand_made_cases(self):
        # GO: gene 0 {t0, t1}, gene 1 {t1}, gene 2 none, gene 3 {t0, t1, t2}. t1 is on every annotated gene
        # (IC 0), so gene 1 counts as unannotated; IC(t0) = ln 1.5, IC(t2) = ln 3
        go = sparse.csr_matrix(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 1, 1]], dtype=bool))
        np.testing.assert_allclose(information_content(go), [np.log(1.5), 0, np.log(3)])
        weighted, total = simgic_weights(go)
        expected = np.log(1.5) / (np.log(1.5) + np.log(3))
        self.assertAlmostEqual(simgic(weighted, total, np.array([0]), np.array([3]))[0], expected)
        # One cluster of genes 0, 1, 2, 3: only genes 0 and 3 are scored, each with the other as mate
        lift, coverage = go_lift(np.zeros(4, int), np.arange(4), go, expected, n_draws=100)
        self.assertAlmostEqual(lift, 1)
        self.assertEqual(coverage, 1)
        self.assertAlmostEqual(go_null(np.arange(4), go, n_pairs=100), expected)
        # Too few annotated genes: no null; no scored cluster: no lift
        self.assertTrue(np.isnan(go_null(np.array([0, 0, 2]), go, n_pairs=100)))
        self.assertTrue(np.isnan(go_lift(np.arange(4), np.arange(4), go, expected)[0]))

    def test_go_lift_matches_brute_force(self):
        rng = np.random.default_rng(6)
        go = sparse.csr_matrix(rng.random((12, 8)) < .35)
        gene = rng.integers(0, 12, 60)  # repeated genes, as across bacteria
        labels = rng.integers(0, 9, 60)
        weighted, total = simgic_weights(go)
        terms = [set(np.flatnonzero(row)) for row in go.toarray()]
        ic = information_content(go)
        similarity = np.array([[sum(ic[list(terms[g] & terms[h])]) / sum(ic[list(terms[g] | terms[h])])
                                if total[g] > 0 and total[h] > 0 else np.nan for h in range(12)] for g in range(12)])
        np.testing.assert_allclose(simgic(weighted, total, *np.nonzero(total[:, None] * total[None, :] > 0)),
                                   similarity[np.nonzero(total[:, None] * total[None, :] > 0)])
        # Exact feature-weighted coherence: each feature's mean similarity to its valid mates, averaged
        annotated = np.flatnonzero(total[gene] > 0)
        means = [np.mean([similarity[gene[j], gene[l]] for l in annotated
                          if labels[l] == labels[j] and gene[l] != gene[j]] or [np.nan]) for j in annotated]
        scored = ~np.isnan(means)
        null = np.mean([similarity[gene[a], gene[b]] for a in annotated for b in annotated if gene[a] != gene[b]])
        self.assertAlmostEqual(go_null(gene, go, n_pairs=400_000), null, delta=.01 * null)
        lift, coverage = go_lift(labels, gene, go, null, n_draws=400_000)
        self.assertAlmostEqual(lift, np.nanmean(means) / null, delta=.01 * lift)
        self.assertAlmostEqual(coverage, scored.mean())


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



def unit_pair(rho, rng):
    """Four centered unit vectors (n = 50): the first two with correlation rho, the others orthogonal."""
    raw = rng.standard_normal((50, 4))
    basis = np.linalg.qr(raw - raw.mean(axis=0))[0]  # QR of centered columns stays centered
    second = rho * basis[:, 0] + np.sqrt(1 - rho ** 2) * basis[:, 1]
    return np.column_stack([basis[:, 0], second, basis[:, 2], basis[:, 3]])


def block_vectors(rng, n=60, n_blocks=4, size=5, noise=.3):
    """Unit centered vectors in well-separated blocks (members = block latent + small noise)."""
    latent = rng.standard_normal((n, n_blocks))
    U = np.repeat(latent, size, axis=1) + noise * rng.standard_normal((n, n_blocks * size))
    U -= U.mean(axis=0)
    return U / np.linalg.norm(U, axis=0)


def exact_clustofvar(U, taus):
    """Brute-force ClustOfVar over all pairs with exact eigenvalues (states at the first loss above each tau)."""
    d = U.shape[1]
    clusters = {j: [j] for j in range(d)}

    def top(members):
        block = U[:, members]
        return np.linalg.eigvalsh(block.T @ block)[-1]

    states, pending = {}, sorted(taus)
    while pending:
        pairs = [(top(clusters[a]) + top(clusters[b]) - top(clusters[a] + clusters[b]), a, b)
                 for a in clusters for b in clusters if a < b]
        loss, a, b = min(pairs) if pairs else (np.inf, None, None)
        while pending and loss > pending[0]:
            labels = np.empty(d, int)
            for key, members in clusters.items():
                labels[members] = key
            states[pending.pop(0)] = labels
        if pending:
            clusters[a] += clusters.pop(b)
    return states


def same_partition(first, second):
    """True if two label vectors define the same partition."""
    return len(np.unique(np.column_stack((first, second)), axis=0)) == len(np.unique(first)) == len(np.unique(second))


class AgglomerativeClusteringTests(unittest.TestCase):
    def test_levels_are_calibrated_on_pairs_of_features(self):
        rng = np.random.default_rng(10)
        for rho, together in ((.71, True), (-.71, True), (.69, False)):
            U = unit_pair(rho, rng)
            for labels in (ward_levels(U, (.7,))[:, 0], latent_component_merges(U, nearest_neighbours(U, 50), [.3])[:, 0]):
                self.assertEqual(labels[0] == labels[1], together, rho)

    def test_partitions_ignore_the_sign_of_correlations(self):
        rng = np.random.default_rng(11)
        U = block_vectors(rng)
        flipped = U * np.where(rng.random(U.shape[1]) < .3, -1, 1)
        taus = [.5, .3, .1]
        for run in (lambda V: ward_levels(V, (.5, .7, .9)),
                    lambda V: latent_component_merges(V, nearest_neighbours(V, 50), taus)):
            original, negated = run(U), run(flipped)
            for level in range(3):
                self.assertTrue(same_partition(original[:, level], negated[:, level]))

    def test_in_place_ward_equals_scipy(self):
        rng = np.random.default_rng(13)
        for d in (2, 3, 20, 300):
            U = block_vectors(rng, noise=1.)[:, :d] if d <= 20 else rng.normal(size=(30, d))
            U[:, d // 2] = U[:, 0]  # an exact duplicate: a zero distance and ties
            U = standardized_ranks(U) / np.sqrt(U.shape[0])
            rho = np.clip(U.T @ U, -1, 1)[np.triu_indices(d, 1)]
            condensed = np.sqrt(np.clip(2 * (1 - rho ** 2), 0, None))
            expected = linkage(condensed.copy(), "ward")
            np.testing.assert_array_equal(ward_linkage(condensed, d), expected)

    def test_rank1_merge_never_exceeds_the_exact_eigenvalue(self):
        rng = np.random.default_rng(12)
        U = block_vectors(rng, noise=1.)

        def top_pair(members):
            values, vectors = np.linalg.eigh(U[:, members].T @ U[:, members])
            v = U[:, members] @ vectors[:, -1]
            return values[-1], v / np.linalg.norm(v)

        for _ in range(300):
            size = rng.integers(2, 15)
            a, b = np.split(rng.permutation(U.shape[1])[:size], [rng.integers(1, size)])
            merged = rank1_merged(*top_pair(a), *top_pair(b))
            exact = np.linalg.eigvalsh(U[:, np.r_[a, b]].T @ U[:, np.r_[a, b]])[-1]
            self.assertLessEqual(merged, exact + 1e-9)

    def test_latent_components_match_exact_clustofvar_on_separated_blocks(self):
        rng = np.random.default_rng(13)
        U = block_vectors(rng)
        taus = [.5, .3, .1]
        exact = exact_clustofvar(U, taus)
        scaled = latent_component_merges(U, nearest_neighbours(U, 50), taus)
        for level, tau in enumerate(taus):
            self.assertTrue(same_partition(exact[tau], scaled[:, level]), tau)
        self.assertEqual(len(np.unique(scaled[:, 0])), 4)  # the coarsest level recovers the four blocks

    def test_fits_stay_within_bacteria_with_one_column_per_rule(self):
        X = correlated_detections(80, 12, np.random.default_rng(14))
        context = toy_context(X.shape[1])
        for procedure in (SquaredWard(workers=1), LatentComponentJoin(workers=1)):
            labels, info = procedure.fit(X, context)
            self.assertEqual(labels.shape, (X.shape[1], len(RULES)))
            self.assertEqual([level["n_clusters"] for level in info["levels"]],
                             [len(np.unique(column)) for column in labels.T])
            for column in labels.T:
                per_cluster = np.unique(np.column_stack((column, context.axes[:, 0])), axis=0)
                self.assertEqual(len(per_cluster), len(np.unique(column)))

    def test_shuffle_maxima_match_brute_force(self):
        U = block_vectors(np.random.default_rng(16))
        maxima = shuffle_maxima(U, np.random.default_rng(1), 3, block=7)  # small blocks exercise the blocking
        rng = np.random.default_rng(1)
        for s in range(3):
            V = np.column_stack([rng.permutation(column) for column in U.T])
            rho = np.abs(np.corrcoef(V, rowvar=False))
            np.fill_diagonal(rho, 0)
            np.testing.assert_allclose(maxima[s], rho.max(axis=1))

    def test_rule_levels_and_their_cuts(self):
        X = correlated_detections(80, 12, np.random.default_rng(17))
        context = toy_context(X.shape[1])
        levels, info = rule_levels(X, context.axes[:, 0], .5, .05, 42)
        for fixed, fitted, adaptive, floor in levels:
            self.assertEqual((fixed, fitted), (.5, info["fitted_level"]))
            self.assertEqual(floor, max(adaptive, fitted))
        # Ward and PC1 use the same levels; the fixed column is the plain Ward cut at 0.5
        ward, ward_info = SquaredWard(workers=1).fit(X, context)
        pc1_info = LatentComponentJoin(workers=1).fit(X, context)[1]
        self.assertEqual(ward_info["adaptive_levels"], pc1_info["adaptive_levels"])
        self.assertEqual(ward_info["fitted_level"], pc1_info["fitted_level"])
        U = standardized_ranks(X[:, context.axes[:, 0] == 0].toarray()) / np.sqrt(X.shape[0])
        expected = ward_levels(U[:, U.any(axis=0)], (.5,))[:, 0]
        members = np.flatnonzero(context.axes[:, 0] == 0)[U.any(axis=0)]
        self.assertTrue(same_partition(ward[members, 0], expected))

    def test_constant_features_stay_singletons(self):
        X = correlated_detections(80, 4, np.random.default_rng(15)).toarray()
        X[:, 0] = 2.  # constant abundance across the samples
        X = sparse.csr_matrix(X)
        for procedure in (SquaredWard(workers=1), LatentComponentJoin(workers=1)):
            labels, _ = procedure.fit(X, toy_context(X.shape[1]))
            for column in labels.T:
                self.assertEqual(np.sum(column == column[0]), 1)


def correlated_blocks(rng, n=200, size=20, rho=.9, noise=.5):
    """Two large blocks of unit vectors whose latents correlate at rho: one cluster at the single-feature level."""
    first = rng.standard_normal(n)
    second = rho * first + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    U = np.repeat(np.column_stack((first, second)), size, axis=1) + noise * rng.standard_normal((n, 2 * size))
    U -= U.mean(axis=0)
    return U / np.linalg.norm(U, axis=0)


def brute_force_correlation_merges(U, tau):
    """Greedy correlation-criterion merging over all pairs, without a heap (same rank-1 summaries)."""
    clusters = {j: ([j], 1., U[:, j]) for j in range(U.shape[1])}
    while len(clusters) > 1:
        cost, a, b = min((1 - abs(clusters[a][2] @ clusters[b][2]), a, b) for a in clusters for b in clusters if a < b)
        if cost > tau:
            break
        (members_a, mu_a, v_a), (members_b, mu_b, v_b) = clusters.pop(a), clusters.pop(b)
        clusters[max(clusters, default=0) + U.shape[1] + 1] = (members_a + members_b, rank1_merged(mu_a, v_a, mu_b, v_b),
                                                               rank1_direction(mu_a, v_a, mu_b, v_b))
    labels = np.empty(U.shape[1], int)
    for key, (members, _, _) in clusters.items():
        labels[members] = key
    return labels


class SizeConsistentMergeTests(unittest.TestCase):
    def test_in_place_average_linkage_equals_scipy(self):
        rng = np.random.default_rng(21)
        for d in (2, 3, 20, 300):
            U = block_vectors(rng, noise=1.)[:, :d] if d <= 20 else rng.normal(size=(30, d))
            U[:, d // 2] = U[:, 0]  # an exact duplicate: a zero distance and ties
            U = standardized_ranks(U) / np.sqrt(U.shape[0])
            rho = np.clip(U.T @ U, -1, 1)[np.triu_indices(d, 1)]
            condensed = np.clip(1 - rho ** 2, 0, None)
            expected = linkage(condensed.copy(), "average")
            np.testing.assert_array_equal(ward_linkage(condensed, d, average=True), expected)

    def test_average_cut_leaves_no_pair_of_clusters_above_the_level(self):
        U = block_vectors(np.random.default_rng(22), noise=1.)
        rho2 = (U.T @ U) ** 2
        for r in (.3, .5, .7):
            labels = average_levels(U, (r,))[:, 0]
            clusters = [np.flatnonzero(labels == label) for label in np.unique(labels)]
            for i, first in enumerate(clusters):
                for second in clusters[i + 1:]:
                    self.assertLess(rho2[np.ix_(first, second)].mean(), r ** 2)

    def test_both_criteria_are_calibrated_on_pairs_of_features(self):
        rng = np.random.default_rng(23)
        for rho, together in ((.71, True), (-.71, True), (.69, False)):
            U = unit_pair(rho, rng)
            for labels in (average_levels(U, (.7,))[:, 0],
                           latent_component_merges(U, nearest_neighbours(U, 50), [.3], criterion="correlation")[:, 0]):
                self.assertEqual(labels[0] == labels[1], together, rho)

    def test_correlation_criterion_matches_brute_force(self):
        rng = np.random.default_rng(24)
        for noise in (.3, 1.):
            U = block_vectors(rng, noise=noise)
            for tau in (.2, .5, .8):
                heap = latent_component_merges(U, nearest_neighbours(U, U.shape[1]), [tau], criterion="correlation")
                self.assertTrue(same_partition(heap[:, 0], brute_force_correlation_merges(U, tau)), (noise, tau))

    def test_size_consistent_criteria_merge_large_correlated_blocks(self):
        U = correlated_blocks(np.random.default_rng(20))
        size_dependent = (ward_levels(U, (.5,))[:, 0], latent_component_merges(U, nearest_neighbours(U, 50), [.5])[:, 0])
        size_consistent = (average_levels(U, (.5,))[:, 0],
                           latent_component_merges(U, nearest_neighbours(U, 50), [.5], criterion="correlation")[:, 0])
        for labels in size_dependent:
            self.assertEqual(len(np.unique(labels)), 2)  # Ward and the PC1 loss keep the two blocks apart
        for labels in size_consistent:
            self.assertEqual(len(np.unique(labels)), 1)

    def test_merge_pass_joins_split_blocks(self):
        U = block_vectors(np.random.default_rng(25), n_blocks=2, size=10)
        base = np.repeat(np.arange(4), 5)  # each block split in two halves
        merged = summary_merges(U, base, .5, 50)[:, 0]
        self.assertTrue(same_partition(merged, np.repeat(np.arange(2), 10)))

    def test_new_fits_stay_within_bacteria_and_refine_nothing_away(self):
        X = correlated_detections(80, 12, np.random.default_rng(26)).toarray()
        X[:, 0] = 2.  # constant abundance: stays a singleton
        X = sparse.csr_matrix(X)
        context = toy_context(X.shape[1])
        ward, ward_info = SquaredWard(workers=1).fit(X, context)
        for procedure in (AverageLinkage(workers=1), CorrelationJoin(workers=1), ClusterMerge(SquaredWard(workers=1))):
            labels, info = procedure.fit(X, context)
            self.assertEqual(labels.shape, (X.shape[1], 1))
            self.assertEqual(info["fitted_level"], ward_info["fitted_level"])
            per_cluster = np.unique(np.column_stack((labels[:, 0], context.axes[:, 0])), axis=0)
            self.assertEqual(len(per_cluster), len(np.unique(labels[:, 0])))
            self.assertEqual(np.sum(labels[:, 0] == labels[0, 0]), 1)
        # The merge pass only joins whole base clusters
        merged, _ = ClusterMerge(SquaredWard(workers=1)).fit(X, context)
        self.assertTrue(is_nested(merged[:, 0], ward[:, RULES.index("fitted-fixed")]))



class SignedAverageLinkageTests(unittest.TestCase):
    def unit(self, X):
        """Unit rank vectors of the columns of X (as per_bacterium builds them)."""
        return standardized_ranks(X) / np.sqrt(X.shape[0])

    def test_equals_unsigned_on_positive_data(self):
        rng = np.random.default_rng(30)
        common = rng.normal(size=(80, 1))
        U = self.unit(common + rng.normal(size=(80, 12)) * np.linspace(.3, 2, 12))  # all pairs positive
        self.assertTrue(np.all(U.T @ U > 0))
        np.testing.assert_array_equal(squared_ward_tree(U, average=True, signed=True),
                                      squared_ward_tree(U, average=True))

    def test_matches_scipy_average_linkage(self):
        rng = np.random.default_rng(31)
        U = self.unit(rng.normal(size=(50, 9)) @ rng.normal(size=(9, 9)))  # mixed-sign correlations
        rho = U.T @ U
        distance = 1 - rho * np.abs(rho)
        condensed = np.clip(distance[np.triu_indices(9, 1)], 0, 2)
        np.testing.assert_allclose(squared_ward_tree(U, average=True, signed=True)[:, 2],
                                   linkage(condensed, "average")[:, 2])

    def test_anticorrelated_blocks_stay_apart(self):
        rng = np.random.default_rng(32)
        factor = rng.normal(size=(200, 1))
        X = np.hstack((factor + .2 * rng.normal(size=(200, 4)), -factor + .2 * rng.normal(size=(200, 4))))
        U = self.unit(X)
        unsigned = average_levels(U, (.7,))[:, 0]
        signed = average_levels(U, (.7,), signed=True)[:, 0]
        self.assertEqual(len(np.unique(unsigned)), 1)  # |rho| is high everywhere: one cluster
        self.assertEqual(len(np.unique(signed[:4])), 1)
        self.assertEqual(len(np.unique(signed[4:])), 1)
        self.assertNotEqual(signed[0], signed[4])



class ClusterSimilarityTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(35)
        n, d = 30, 60
        values = rng.normal(size=(n, 4))[:, rng.integers(0, 4, d)] + rng.normal(size=(n, d))
        labels = np.where(np.arange(d) < 35, 100, rng.integers(0, 12, d))  # one cluster larger than n
        rho2 = stats.spearmanr(values).statistic ** 2
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        excess = np.array([[rho2[np.ix_(a, b)].mean() - 1 / (n - 1) for b in groups] for a in groups])
        rv = excess / np.sqrt(np.outer(np.diag(excess), np.diag(excess)))
        pairs = ~np.eye(len(groups), dtype=bool)
        sizes = np.array([len(genes) for genes in groups])
        result = cluster_similarity(standardized_ranks(values), labels, chunk=7)
        self.assertAlmostEqual(result["within"], np.mean([rho2[j, labels == labels[j]].mean() for j in range(d)]))
        self.assertAlmostEqual(result["rv_adjusted"], np.average(rv[pairs], weights=np.outer(sizes, sizes)[pairs]))
        self.assertAlmostEqual(result["rv_adjusted_unweighted"], rv[pairs].mean())

    def test_known_cases(self):
        rng = np.random.default_rng(36)
        ranks = standardized_ranks(np.repeat(rng.normal(size=(50, 3)), 4, axis=1))  # 3 signals, 4 copies of each
        # Singletons: within = 1, and the RV of two genes is their rho^2 above chance
        identity = cluster_similarity(ranks, np.arange(12))
        self.assertAlmostEqual(identity["within"], 1)
        self.assertAlmostEqual(identity["rv_adjusted"], (inflation(ranks) / 49 - 1 / 49) / (1 - 1 / 49))
        self.assertAlmostEqual(identity["rv_adjusted"], identity["rv_adjusted_unweighted"])
        # One signal split in two clusters: RV = 1
        self.assertAlmostEqual(cluster_similarity(ranks[:, :4], np.array([0, 0, 0, 1]))["rv_adjusted"], 1)


class MemberMeanCorrelationTests(unittest.TestCase):
    def test_matches_spearman_loop(self):
        rng = np.random.default_rng(40)
        X = rng.random((30, 7)) * (rng.random((30, 7)) < .7)
        X[:, 3] = X[:, 2].max() - X[:, 2]  # anticorrelated with column 2
        labels = np.array([0, 0, 1, 1, 1, 2, 3])
        correlation = member_mean_correlation(sparse.csr_matrix(X), labels)
        for cluster in (0, 1):
            members = np.flatnonzero(labels == cluster)
            mean = X[:, members].mean(axis=1)
            for j in members:
                self.assertAlmostEqual(correlation[j], stats.spearmanr(X[:, j], mean).statistic)
        self.assertTrue(np.isnan(correlation[5]) and np.isnan(correlation[6]))


if __name__ == "__main__":
    unittest.main()
