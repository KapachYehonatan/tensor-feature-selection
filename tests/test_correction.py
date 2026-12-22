"""Stage 4: BH, BY and e-BH discovery sets, with untested hypotheses in the family; grouped testing (Simes, TreeBH
with one and two grouping levels) and burst size; held-out replication."""
import unittest

import numpy as np
from scipy import sparse, stats

from evaluation.correction import (bh_null_count, burst_size, fisher_partial_conjunction, fisher_replicated_direction,
                                   held_out_p_values, non_repeatable_share, p_value_cdf, recall_and_fdp,
                                   replicated_direction, replication_fold, replication_rate,
                                   unit_recall_and_fdp)
from experiments.grouped_testing import shuffle_within
from methods.correction import (bh, by, cluster_leads, ebh, focused_bh, focused_bh_permutation, kept_gene_mask, simes,
                                step_up, tree_bh, tree_bh_2_level)


class CorrectionTests(unittest.TestCase):
    def test_p_value_cdf_counts_at_or_below_each_edge(self):
        rng = np.random.default_rng(35)
        edges = np.array([1e-3, .01, .05, .5, 1.])
        p = np.r_[rng.uniform(size=(20, 30)).ravel(), edges, 0.]  # values exactly on an edge count as below it
        np.testing.assert_array_equal(p_value_cdf(p, edges), [np.sum(p <= edge) for edge in edges])

    def test_bh_null_count_matches_exact_values_and_simulation(self):
        # m = 2 by hand: R = 2 iff both p <= q; R = 0 with probability 1 - q (Simes)
        for q in (.1, .3):
            np.testing.assert_allclose(bh_null_count(2, q, 2), [1 - q, q - q**2, q**2], rtol=1e-12)
        self.assertAlmostEqual(bh_null_count(40, .1, 40).sum(), 1, places=12)
        # Simulation, m = 10, q = 0.2: within 4 SE for k = 0..3
        rng = np.random.default_rng(36)
        p = rng.uniform(size=(20000, 10))
        counts = np.array([bh(row, 10, .2).sum() for row in p])
        simulated = np.bincount(counts, minlength=4)[:4] / len(counts)
        expected = bh_null_count(10, .2, 3)
        self.assertTrue(np.all(np.abs(simulated - expected) <= 4 * np.sqrt(expected * (1 - expected) / len(counts))))

    def test_by_matches_scipy_and_counts_untested_as_null(self):
        p = np.array([.001, .004, .020, .4, .9])
        np.testing.assert_array_equal(by(p, alpha=.1), stats.false_discovery_control(p, method="by") <= .1)
        np.testing.assert_array_equal(by(p, alpha=.1), [True, True, True, False, False])
        np.testing.assert_array_equal(by(p, n_hypotheses=10, alpha=.1), [True, True, False, False, False])
        self.assertEqual(len(by(np.array([]))), 0)

    def test_bh_matches_scipy_and_a_hand_step_up(self):
        p = np.array([.001, .004, .020, .4, .9])
        np.testing.assert_array_equal(bh(p, alpha=.1), stats.false_discovery_control(p, method="bh") <= .1)
        # Hand step-up: p_(k) <= 0.1 k / 5 holds for k = 1, 2, 3 (0.020 <= 0.06), not for 4
        np.testing.assert_array_equal(bh(p, alpha=.1), [True, True, True, False, False])
        # Family of 50: 0.004 <= 0.1 * 2 / 50 still passes, 0.020 > 0.1 * 3 / 50 does not
        np.testing.assert_array_equal(bh(p, n_hypotheses=50, alpha=.1), [True, True, False, False, False])

    def test_step_up_equals_the_masks(self):
        rng = np.random.default_rng(31)
        for size in (1, 5, 300):
            for _ in range(50):
                p = np.r_[rng.uniform(size=size), rng.uniform(0, 1e-3, size=rng.integers(0, 4))]
                for method, mask in (("bh", bh(p, alpha=.1)), ("by", by(p, alpha=.1))):
                    hits = step_up(p, .1, method)
                    np.testing.assert_array_equal(np.sort(hits), np.flatnonzero(mask))
                    self.assertTrue(np.all(np.diff(p[hits]) >= 0))

    def test_grouped_procedures_match_brute_force(self):
        rng = np.random.default_rng(32)
        for _ in range(500):
            # Clusters of random sizes (many singletons) and p-values with ties and small values
            groups = np.unique(rng.integers(0, 12, rng.integers(1, 40)), return_inverse=True)[1]
            sizes = np.bincount(groups)
            p = np.round(rng.uniform(size=len(groups)) ** rng.integers(1, 6), 3)
            order, q = np.argsort(p), .2
            members = [p[groups == group] for group in range(len(sizes))]

            # Simes: min over the sorted members of s p_(r) / r
            P = simes(p, order, groups, sizes)
            np.testing.assert_allclose(P, [min(len(part) * value / rank for rank, value in enumerate(np.sort(part), 1))
                                           for part in members])
            # TreeBH: BH inside each selected cluster, and every selected cluster keeps a gene
            selected = bh(P, alpha=q)
            level = q * selected.sum() / len(sizes)
            kept = tree_bh(p, order, groups, sizes, selected, np.full(len(sizes), level))
            expected = [bh(part, alpha=level).sum() if keep else 0 for part, keep in zip(members, selected)]
            np.testing.assert_array_equal(kept, expected)
            np.testing.assert_array_equal(kept > 0, selected)

    def test_tree_bh_on_single_genes_is_bh(self):
        p = np.random.default_rng(37).uniform(size=200) ** 3
        groups, sizes, order = np.arange(200), np.ones(200, dtype=int), np.argsort(p)
        np.testing.assert_array_equal(simes(p, order, groups, sizes), p)
        selected = bh(p, alpha=.1)
        level = np.full(200, .1 * selected.mean())
        np.testing.assert_array_equal(tree_bh(p, order, groups, sizes, selected, level), selected)

    def test_tree_bh_2_level_matches_brute_force(self):
        rng, q, n_found = np.random.default_rng(40), .2, 0
        simes_p = lambda values: min(len(values) * value / rank for rank, value in enumerate(np.sort(values), 1))
        for _ in range(500):
            # Genes in clusters, clusters in bacteria
            groups = np.unique(rng.integers(0, 15, rng.integers(1, 60)), return_inverse=True)[1]
            sizes = np.bincount(groups)
            parents = np.unique(rng.integers(0, 5, len(sizes)), return_inverse=True)[1]
            n_children = np.bincount(parents)
            p = rng.uniform(size=len(groups)) ** rng.integers(1, 6)
            order = np.argsort(p)
            P = simes(p, order, groups, sizes)
            Q_found, n_bacteria, clusters_kept, genes_kept = tree_bh_2_level(p, order, groups, sizes, P, parents,
                                                                             n_children, q)

            # Top down with plain BH masks
            Q = np.array([simes_p(P[parents == bacterium]) for bacterium in range(len(n_children))])
            bacteria, expected_clusters = bh(Q, alpha=q), np.zeros(len(sizes), dtype=bool)
            expected_genes = np.zeros(len(sizes), dtype=int)
            for bacterium in np.flatnonzero(bacteria):
                clusters = np.flatnonzero(parents == bacterium)
                level = q * bacteria.mean()
                kept = bh(P[clusters], alpha=level)
                expected_clusters[clusters[kept]] = True
                for cluster in clusters[kept]:
                    expected_genes[cluster] = bh(p[groups == cluster], alpha=level * kept.mean()).sum()
            np.testing.assert_allclose(Q_found, Q)
            self.assertEqual(n_bacteria, bacteria.sum())
            np.testing.assert_array_equal(clusters_kept, expected_clusters)
            np.testing.assert_array_equal(genes_kept, expected_genes)
            np.testing.assert_array_equal(genes_kept > 0, clusters_kept)  # all levels are empty, or none
            self.assertEqual(n_bacteria > 0, clusters_kept.any())
            n_found += clusters_kept.any()
        self.assertTrue(100 < n_found < 500)  # both cases occur

    def test_tree_bh_2_level_on_single_gene_clusters_is_tree_bh_on_bacteria(self):
        rng = np.random.default_rng(41)
        for _ in range(100):
            p = rng.uniform(size=80) ** 3
            bacteria = np.unique(rng.integers(0, 8, 80), return_inverse=True)[1]
            order, sizes = np.argsort(p), np.bincount(bacteria)
            Q, n_bacteria, clusters, genes = tree_bh_2_level(p, order, np.arange(80), np.ones(80, dtype=int), p,
                                                             bacteria, sizes, .1)
            P = simes(p, order, bacteria, sizes)
            selected = bh(P, alpha=.1)
            kept = tree_bh(p, order, bacteria, sizes, selected, np.full(len(sizes), .1 * selected.mean()))
            np.testing.assert_allclose(Q, P)
            self.assertEqual((n_bacteria, clusters.sum(), genes.sum()), (selected.sum(), kept.sum(), kept.sum()))

    def test_kept_gene_mask_is_bh_inside_every_selected_cluster(self):
        rng = np.random.default_rng(38)
        for _ in range(200):
            groups = np.unique(rng.integers(0, 8, rng.integers(1, 60)), return_inverse=True)[1]
            sizes = np.bincount(groups)
            p = rng.uniform(size=len(groups)) ** 4
            selected, level = rng.random(len(sizes)) < .7, rng.uniform(.01, .3, len(sizes))
            order = np.argsort(p)
            mask = kept_gene_mask(order, groups, sizes, tree_bh(p, order, groups, sizes, selected, level))
            expected = np.zeros(len(p), dtype=bool)
            for group in np.flatnonzero(selected):
                members = np.flatnonzero(groups == group)
                expected[members] = bh(p[members], alpha=level[group])
            np.testing.assert_array_equal(mask, expected)

    def test_replicated_direction_matches_brute_force(self):
        rng = np.random.default_rng(39)
        n_listed = 0
        for _ in range(300):
            n_genes, n_cohorts, alpha = rng.integers(1, 40), rng.integers(2, 6), .2
            # Rounded for ties; a shared effect makes some genes replicate; about a fifth of the cells is untested
            z = rng.normal(size=(n_genes, n_cohorts)) + rng.choice([0, 0, 2.5, -2.5], n_genes)[:, None]
            upper = np.round(stats.norm.sf(z), 3)
            lower = np.round(1 - upper, 3)
            upper[rng.random(upper.shape) < .2] = np.nan
            lower[np.isnan(upper)] = np.nan
            # Every hypothesis (gene, direction) with its S and F
            S, F = {}, {}
            for gene in range(n_genes):
                for sign, p in ((1, upper[gene]), (-1, lower[gene])):
                    p = np.sort(p[~np.isnan(p)])
                    if len(p) >= 2:
                        S[gene, sign], F[gene, sign] = (len(p) - 1) * p[1], (len(p) - 1) * p[0]
            cut = max((g for g in S.values() if g <= alpha and g * sum(f <= g for f in F.values())
                       <= alpha * sum(s <= g for s in S.values())), default=-1)
            expected = [sum(sign * (S.get((gene, sign), 1.) <= cut) for sign in (1, -1)) for gene in range(n_genes)]
            np.testing.assert_array_equal(replicated_direction(upper, lower, alpha), expected)
            n_listed += np.count_nonzero(expected)
        self.assertGreater(n_listed, 300)

    def test_replicated_direction_needs_two_cohorts_and_one_direction(self):
        upper = np.array([[1e-9, 1e-9, .5], [1e-9, np.nan, np.nan], [1e-9, 1 - 1e-9, .5], [1 - 1e-9, 1 - 1e-9, .5]])
        np.testing.assert_array_equal(replicated_direction(upper, 1 - upper), [1, 0, 0, -1])

    def test_fisher_replicated_direction_matches_brute_force(self):
        rng = np.random.default_rng(41)
        n_listed = 0
        for _ in range(200):
            n_genes, n_cohorts, alpha = rng.integers(1, 40), rng.integers(2, 6), .2
            # Rounded for ties; a shared effect makes some genes replicate; about a fifth of the cells is untested
            z = rng.normal(size=(n_genes, n_cohorts)) + rng.choice([0, 0, 3.5, -3.5], n_genes)[:, None]
            upper = np.clip(np.round(stats.norm.sf(z), 4), 1e-4, 1)
            lower = np.clip(np.round(1 - upper, 4), 1e-4, 1)
            upper[rng.random(upper.shape) < .2] = np.nan
            lower[np.isnan(upper)] = np.nan
            P = {}
            for gene in range(n_genes):
                for sign, p in ((1, upper[gene]), (-1, lower[gene])):
                    p = sorted(p[~np.isnan(p)])
                    if len(p) >= 2:
                        P[gene, sign] = stats.combine_pvalues(p[1:], method="fisher").pvalue
            # BY by its definition: the largest k with P_(k) <= alpha k / (M H_M)
            harmonic, ordered = sum(1 / i for i in range(1, len(P) + 1)), sorted(P.values())
            cut = max((value for k, value in enumerate(ordered, 1) if value <= alpha * k / (len(P) * harmonic)), default=-1)
            expected = [sum(sign * (P.get((gene, sign), 1.) <= cut) for sign in (1, -1)) for gene in range(n_genes)]
            np.testing.assert_array_equal(fisher_replicated_direction(upper, lower, alpha), expected)
            n_listed += np.count_nonzero(expected)
        self.assertGreater(n_listed, 200)

    def test_fisher_partial_conjunction_by_hand_and_under_the_null(self):
        # Two p-values are left, with product w: P = w (1 - log w); with one left, P is that p-value
        w = .01 * .02
        np.testing.assert_allclose(fisher_partial_conjunction(np.array([[.02, 1e-9, .01], [.3, np.nan, .1]])),
                                   [w * (1 - np.log(w)), .3])
        # Hardest null: one cohort with an extreme signal, the others uniform
        p = np.random.default_rng(42).uniform(size=(20000, 4))
        p[:, 0] = 1e-30
        self.assertGreater(stats.kstest(fisher_partial_conjunction(p), "uniform").pvalue, .01)

    def test_fisher_replicated_direction_needs_two_cohorts_and_one_direction(self):
        # Listed; tested once; one cohort each way; lower; two cohorts each way (passes in both directions)
        upper = np.array([[1e-9, 1e-9, .5, .5], [1e-9, np.nan, np.nan, np.nan], [1e-9, 1 - 1e-9, .5, .5],
                          [1 - 1e-9, 1 - 1e-9, .5, .5], [1e-9, 1e-9, 1 - 1e-9, 1 - 1e-9]])
        np.testing.assert_array_equal(fisher_replicated_direction(upper, 1 - upper), [1, 0, 0, -1, 0])

    def test_recall_and_fdp_by_hand(self):
        # Discoveries: gene 0 a hit, 1 in the opposite direction, 2 not true, 3 not checkable; gene 4 is missed
        found = np.array([True, True, True, True, False])
        direction, true_direction = np.array([1, 1, -1, 1, -1]), np.array([1, -1, 0, 0, -1])
        recall, fdp = recall_and_fdp(found, direction, true_direction, np.array([True, True, True, False, True]))
        self.assertAlmostEqual(recall, 1 / 3)
        self.assertAlmostEqual(fdp, 2 / 3)
        self.assertTrue(np.isnan(recall_and_fdp(np.zeros(5, dtype=bool), direction, true_direction, found)[1]))
        # Genes 0-1 and 2-4 in two bacteria: recall (1/2 + 0) / 2, FDP (1/2 + 1) / 2
        recall, fdp = recall_and_fdp(found, direction, true_direction, np.array([True, True, True, False, True]),
                                     np.array([0, 0, 1, 1, 1]))
        self.assertAlmostEqual(recall, .25)
        self.assertAlmostEqual(fdp, .75)

    def test_unit_recall_and_fdp_matches_brute_force(self):
        rng = np.random.default_rng(47)
        for _ in range(300):
            n = rng.integers(3, 30)
            found, checkable = rng.random((2, n)) < .6
            direction, true_direction = rng.choice([-1, 1], n), rng.choice([-1, 0, 1], n) * checkable
            pairs = np.unique(np.column_stack([rng.integers(0, n, 2 * n), rng.integers(0, 6, 2 * n)]), axis=0)  # overlapping units
            true = {(u, true_direction[g]) for g, u in pairs if true_direction[g] != 0}
            reported = {(u, direction[g]) for g, u in pairs if found[g] and checkable[g]}
            expected = (len(true & reported) / len(true) if true else np.nan,
                        len(reported - true) / len(reported) if reported else np.nan)
            np.testing.assert_allclose(unit_recall_and_fdp(found, direction, true_direction, checkable, *pairs.T), expected)
            # One gene per unit: the gene-level measures
            np.testing.assert_allclose(unit_recall_and_fdp(found, direction, true_direction, checkable, np.arange(n), np.arange(n)),
                                       recall_and_fdp(found, direction, true_direction, checkable))

    def test_non_repeatable_share(self):
        # By hand: one cohort, one of four discoveries points the other way, the fifth is untested
        p = np.array([[.01], [.2], [.4], [.9], [np.nan]])
        self.assertAlmostEqual(non_repeatable_share(p, np.ones(1)), .5)
        # The heavier cohort decides between two that disagree
        self.assertEqual(non_repeatable_share(np.array([[.1, .9]]), np.array([2., 1.])), 0)
        self.assertEqual(non_repeatable_share(np.array([[.1, .9]]), np.array([1., 2.])), 2)
        # Without any association about 1; with a share of 0.7 replicating strongly about 0.3
        rng = np.random.default_rng(40)
        p = rng.uniform(size=(40000, 3))
        self.assertAlmostEqual(non_repeatable_share(p, np.ones(3)), 1, delta=.02)
        p[:28000] = 1e-6
        self.assertAlmostEqual(non_repeatable_share(p, np.ones(3)), .3, delta=.02)

    def test_focused_bh_matches_brute_force(self):
        rng, q, n_found = np.random.default_rng(42), .2, 0
        for _ in range(500):
            groups = np.unique(rng.integers(0, 12, rng.integers(1, 40)), return_inverse=True)[1]
            p = np.maximum(np.round(rng.uniform(size=len(groups)) ** rng.integers(1, 6), 3), 1e-4)  # with ties
            clusters_hit = lambda t: len(np.unique(groups[p <= t]))
            leads = cluster_leads(p, groups, groups.max() + 1)
            np.testing.assert_array_equal(leads, [p[groups == group].min() for group in range(groups.max() + 1)])
            # Every p-value tried as threshold
            allowed = [t for t in p if t <= q * clusters_hit(t) / len(p)]
            threshold = focused_bh(leads, len(p), q)
            np.testing.assert_array_equal(p <= threshold, p <= max(allowed, default=-1))
            # A subset of BH on the genes, and equal to it without clusters
            self.assertTrue(np.all(bh(p, alpha=q)[p <= threshold]))
            np.testing.assert_array_equal(p <= focused_bh(p, len(p), q), bh(p, alpha=q))
            n_found += threshold > 0
        self.assertTrue(100 < n_found < 500)  # both cases occur

    def test_focused_bh_permutation_matches_brute_force(self):
        rng, q, n_found = np.random.default_rng(43), .2, 0
        edges = np.logspace(-5, 0, 60)
        for _ in range(100):
            groups = np.unique(rng.integers(0, 12, 40), return_inverse=True)[1]
            P = rng.uniform(size=(8, 40)) ** rng.integers(1, 4, size=(8, 1))  # label vectors × genes
            hits = np.array([p_value_cdf(cluster_leads(p, groups, groups.max() + 1), edges) for p in P])
            counted = np.array([[len(np.unique(groups[p <= t])) for t in edges] for p in P])
            np.testing.assert_array_equal(hits, counted)
            thresholds = focused_bh_permutation(hits, hits.mean(axis=0), edges, q)
            for row, threshold in zip(counted, thresholds):
                allowed = [t for t, hit, mean in zip(edges, row, counted.mean(axis=0)) if hit and mean <= q * hit]
                self.assertEqual(threshold, max(allowed, default=-1))
                n_found += threshold > 0
        self.assertTrue(50 < n_found < 750)  # both cases occur

    def test_burst_size(self):
        self.assertEqual(burst_size([0, 3, 0, 1, 0], 2.), 1.)  # mean of 3 and 1, over 2
        self.assertTrue(np.isnan(burst_size([0, 0], 1.)))
        # BH on independent hypotheses has burst size 1; on identical copies, the number of copies
        q, m = .1, 100_000
        probability = bh_null_count(m, q, 400)
        mean_given_any = np.sum(np.arange(401) * probability) / probability[1:].sum()
        self.assertAlmostEqual(mean_given_any, 1 / (1 - q) ** 2, places=3)
        independent = np.random.default_rng(38).uniform(size=(4000, 50))
        counts = np.array([len(step_up(row, q)) for row in independent])
        copied = np.array([len(step_up(np.repeat(row, 7), q)) for row in independent])
        self.assertAlmostEqual(burst_size(copied, 1.), 7 * burst_size(counts, 1.))

    def test_random_clusters_keep_sizes_and_bacteria(self):
        rng = np.random.default_rng(39)
        blocks = rng.integers(0, 6, 300)
        labels = blocks * 10 + rng.integers(0, 10, 300)  # clusters nested in the blocks
        shuffled = shuffle_within(labels, blocks)
        np.testing.assert_array_equal(shuffled // 10, blocks)
        np.testing.assert_array_equal(np.bincount(shuffled, minlength=60), np.bincount(labels, minlength=60))
        self.assertLess(np.mean(shuffled == labels), .2)  # about 1/10 stay in place by chance

    def test_ebh_family_size_and_ties(self):
        np.testing.assert_array_equal(ebh(np.log([30.]), 1), [True])
        np.testing.assert_array_equal(ebh(np.log([30.]), 1000), [False])
        # Ties at the cutoff are rejected together
        np.testing.assert_array_equal(ebh(np.log([30., 30., 1.]), 3, alpha=.1), [True, True, False])
        np.testing.assert_array_equal(ebh(np.log([40., 25., 25., .5]), 4, alpha=.1), [True, True, True, False])


def toy_split(rng, n=60, m=30):
    """Nonnegative sparse values with ties and a label effect in both directions, split into two halves."""
    y = (np.arange(n) % 3 == 0).astype(int)
    shift = np.where(np.arange(m) < 8, 1.5, np.where(np.arange(m) < 12, -1.5, 0))
    values = np.round(np.maximum(rng.normal(size=(n, m)) + shift * y[:, None], 0), 1)  # zeros and ties
    Z = sparse.csr_matrix(values)
    return Z[::2], y[::2], Z[1::2], y[1::2]


class ReplicationTests(unittest.TestCase):
    def test_held_out_p_values_match_scipy(self):
        _, _, Z, y = toy_split(np.random.default_rng(40))
        dense = Z.toarray()
        direction = np.where(np.arange(Z.shape[1]) % 2, 1., -1.)
        p = held_out_p_values(Z, y, direction, workers=1)
        for column, sign in enumerate(direction):
            expected = stats.mannwhitneyu(dense[y == 1, column], dense[y == 0, column], method="asymptotic",
                                          alternative="greater" if sign > 0 else "less").pvalue
            self.assertAlmostEqual(p[column], expected)

    def test_replication_fold_uses_by_and_training_direction(self):
        Z_train, y_train, Z_test, y_test = toy_split(np.random.default_rng(41))
        train, test = Z_train.toarray(), Z_test.toarray()
        discovered, p = replication_fold(Z_train, y_train, Z_test, y_test, workers=1)
        two_sided = stats.mannwhitneyu(train[y_train == 1], train[y_train == 0], method="asymptotic").pvalue
        np.testing.assert_array_equal(discovered, np.flatnonzero(by(two_sided, alpha=.1)))
        self.assertGreater(len(discovered), 0)
        for column, value in zip(discovered, p):
            stat =stats.mannwhitneyu(train[y_train == 1, column], train[y_train == 0, column]).statistic
            alternative = "greater" if stat > (y_train == 1).sum() * (y_train == 0).sum() / 2 else "less"
            expected = stats.mannwhitneyu(test[y_test == 1, column], test[y_test == 0, column], method="asymptotic",
                                          alternative=alternative).pvalue
            self.assertAlmostEqual(value, expected)

    def test_replication_rate_by_hand(self):
        p = np.r_[np.full(24, .01), [.6, .7, .8, .9], np.nan]  # 28 p-values, 4 above 1/2
        self.assertAlmostEqual(replication_rate(p), 1 - 4 / (28 * .5))
        self.assertTrue(np.isnan(replication_rate(p[:10])))


if __name__ == "__main__":
    unittest.main()
