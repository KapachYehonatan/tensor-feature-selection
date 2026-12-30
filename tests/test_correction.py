"""Stage 4: BH, BY and e-BH discovery sets, with untested hypotheses in the family; grouped testing (Simes, TreeBH
with one and two grouping levels) and burst size; held-out replication."""
from itertools import product
import unittest

import numpy as np
from scipy import sparse, stats

from evaluation.correction import (bh_null_count, burst_size, fisher_partial_conjunction, fisher_replicated_direction,
                                   held_out_p_values, non_repeatable_share, p_value_cdf, recall_and_fdp,
                                   replicated_direction, replication_fold, replication_rate,
                                   unit_recall_and_fdp)
from experiments.cohort_power import discoveries
from experiments.grouped_testing import shuffle_within
from methods.correction import (TREE_LEVELS, bh, bh_min_share, bh_min_share_overlapping, bh_within, broad_evidence, by, cluster_bh, cluster_leads, dagger, ebh,
                                focused_bh, focused_bh_permutation, filter_and_narrow, kept_gene_mask, narrow_question, null_share, one_per_group,
                                p_filter_within, shuffle_step_up, simes, step_up, tree_bh, tree_bh_2_level, tree_bh_overlapping, tree_reports,
                                two_question_tree, two_tree_reports, two_trees)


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


class TwoQuestionTests(unittest.TestCase):
    """The tree with two questions per species, against its definition written with loops."""

    def setUp(self):
        self.rng = np.random.default_rng(262)

    def species(self, n_species=8, genes=(1, 40), signal=.5):
        """Species of different sizes in random gene order, clusters inside them, p-values with ties and signals in some species."""
        species = self.rng.permutation(np.repeat(np.arange(n_species), self.rng.integers(*genes, n_species)))
        clusters = np.unique(species * 100 + self.rng.integers(0, 12, len(species)), return_inverse=True)[1]
        associated = (self.rng.random(n_species) < signal)[species]
        p = np.round(self.rng.random(len(species)) ** np.where(associated, self.rng.choice([2, 6, 12]), 1), 4) + 1e-5
        return np.minimum(p, 1), species, clusters

    def within(self, p, species, clusters, genes, level):
        """Definition of cluster_bh in one species: cut-off, clusters reported, smallest level."""
        hit = lambda t: len({clusters[g] for g in genes if p[g] <= t})
        needed = {t: len(genes) * t / hit(t) for t in p[genes]}
        cutoff = max((t for t, value in needed.items() if value <= level), default=-1)
        return cutoff, hit(cutoff), min(needed.values())

    def broad(self, p, species, clusters, level):
        """Definition of broad_evidence: p-value, cut-off and clusters per species."""
        rows = []
        for i in range(species.max() + 1):
            genes = np.flatnonzero(species == i)
            n, values = len(genes), np.sort(p[genes])
            evidence = min(n * values[k - 1] / k for k in range(1, n + 1) if 10 * k >= n)
            null_share = min(1, (1 + sum(values > .05)) / (n * .95))
            cutoff, units, _ = self.within(p, species, clusters, genes, level / null_share)
            rows.append((evidence if units else 1., cutoff, units))
        return [np.array(column) for column in zip(*rows)]

    def step_up(self, P, units, chance, n_shuffles, alpha):
        """Definition of shuffle_step_up."""
        order, best = np.argsort(P, kind="stable"), 0
        for r in range(1, len(P) + 1):
            t = P[order[r - 1]]
            if t > .05:
                break
            false = [[(c[2] if weighted else 1) for c in zip(*chance) if c[0] == b and c[1] <= t] for weighted in (0, 1) for b in range(n_shuffles)]
            shares = [min(1, sum(x) / r) for x in false[:n_shuffles]], [min(1, sum(x) / units[order[:r]].sum()) for x in false[n_shuffles:]]
            best = r if max(np.mean(shares[0]), np.mean(shares[1])) <= alpha else best
        return np.isin(np.arange(len(P)), order[:best])

    def chance(self, n_species, n_shuffles):
        """A few species with small p-values under each shuffle."""
        n = self.rng.integers(0, 2 * n_shuffles)
        return self.rng.integers(0, n_shuffles, n), np.round(self.rng.random(n) * .05, 3), self.rng.integers(1, 9, n)

    def sorted(self, p, species, clusters):
        """Arguments of the functions that take the genes sorted by species, then by p."""
        order = np.lexsort((p, species))
        return p[order], clusters[order], np.r_[0, np.cumsum(np.bincount(species))]

    def test_cluster_bh_matches_its_definition(self):
        for _ in range(40):
            p, species, clusters = self.species()
            level = self.rng.choice([.03, .1, .5], species.max() + 1)
            result = cluster_bh(*self.sorted(p, species, clusters), level)
            expected = [self.within(p, species, clusters, np.flatnonzero(species == i), level[i]) for i in range(len(level))]
            for values, column in zip(result, zip(*expected)):
                np.testing.assert_allclose(values, column)

    def test_cluster_bh_with_single_gene_clusters_is_bh_and_simes(self):
        p, species, _ = self.species()
        genes = np.arange(len(p))
        cutoff, _, smallest = cluster_bh(*self.sorted(p, species, genes), np.full(species.max() + 1, .1))
        np.testing.assert_array_equal(p <= cutoff[species], bh_within(p, species, .1))
        np.testing.assert_allclose(np.minimum(1, smallest), simes(p, np.argsort(p), species, np.bincount(species)))

    def test_broad_evidence_matches_its_definition(self):
        for _ in range(40):
            p, species, clusters = self.species()
            result = broad_evidence(*self.sorted(p, species, clusters), np.full(species.max() + 1, .1 / 3))
            for values, expected in zip(result, self.broad(p, species, clusters, .1 / 3)):
                np.testing.assert_allclose(values, expected)

    def test_shuffle_step_up_matches_its_definition(self):
        for _ in range(60):
            P, units = np.round(self.rng.random(10) ** 4, 3), self.rng.integers(1, 9, 10)
            chance = self.chance(10, 12)
            np.testing.assert_array_equal(shuffle_step_up(P, units, chance, 12, .2), self.step_up(P, units, chance, 12, .2))
        # Without chance species everything up to the largest p-value is reported; with one in every shuffle, r must reach 1 / alpha
        none = tuple(np.zeros(0, int) for _ in range(3))
        np.testing.assert_array_equal(shuffle_step_up(np.array([.2, .05, .01]), np.ones(3), none, 5), [False, True, True])
        always = np.arange(5), np.zeros(5), np.ones(5)
        self.assertFalse(shuffle_step_up(np.full(9, .01), np.ones(9), always, 5).any())
        self.assertTrue(shuffle_step_up(np.full(10, .01), np.ones(10), always, 5).all())

    def narrow(self, p, adjusted, species, clusters, taken, alpha):
        """Definition of narrow_question."""
        found, m = np.zeros(len(p), dtype=bool), species.max() + 1
        screened = np.where(p <= .01, adjusted, 1.)
        P = np.array([1. if taken[i] else self.within(screened, species, clusters, np.flatnonzero(species == i), 0)[2] for i in range(m)])
        R = max([r for r in range(1, m + 1) if np.sort(P)[r - 1] <= alpha * r / m], default=0)
        for i in np.flatnonzero(P <= alpha * R / m) if R else []:
            genes = np.flatnonzero(species == i)
            found[genes] = screened[genes] <= self.within(screened, species, clusters, genes, alpha * R / m)[0]
        return found

    def test_the_narrow_question_and_both_candidates_match_their_definitions(self):
        counts, third = np.zeros(3, int), .3 / 3
        for _ in range(150):
            p, species, clusters = self.species(n_species=12)
            adjusted = np.minimum(1, np.round(self.rng.random(len(p)) ** self.rng.choice([1, 12], len(p), p=[.7, .3]), 5) + 1e-6)
            taken = self.rng.random(12) < .3
            np.testing.assert_array_equal(narrow_question(p, adjusted, species, clusters, taken, .2), self.narrow(p, adjusted, species, clusters, taken, .2))
            # Candidate 1: BH at 2 alpha / 3, species with a tenth of their genes, and the narrow question in the others
            found = bh(p, alpha=2 * .3 / 3)
            share = np.bincount(species, found) / np.bincount(species)
            kept = found & (share >= .1)[species]
            first = kept | self.narrow(p, adjusted, species, clusters, np.bincount(species, kept) > 0, third)
            np.testing.assert_array_equal(filter_and_narrow(p, adjusted, species, clusters, alpha=.3), first)
            # Candidate 2: the broad question in place of the filter
            chance = self.chance(12, 10)
            P, cutoff, units = self.broad(p, species, clusters, third)
            broad = self.step_up(P, units, chance, 10, third)
            narrow = self.narrow(p, adjusted, species, clusters, broad, third)
            second = broad[species] & (p <= cutoff[species]) | narrow
            np.testing.assert_array_equal(two_question_tree(p, adjusted, species, clusters, chance, 10, alpha=.3), second)
            counts += (first > kept).any(), broad.any(), broad.any() and narrow.any()
        self.assertTrue((counts > 20).all(), counts)  # the comparison covers lists with findings of both questions

    def simes(self, values):
        """Definition of the Simes p-value."""
        return min(1, min(len(values) * value / rank for rank, value in enumerate(np.sort(values), 1)))

    def largest_set(self, p, clusters, genes, level):
        """Definition of p_filter_within in one species: the union of all sets of its genes that satisfy both layers (it satisfies them too)."""
        n, union, cluster_p = len(genes), set(), {c: self.simes(p[genes[clusters[genes] == c]]) for c in clusters[genes]}
        for choice in product((False, True), repeat=n):
            chosen = genes[list(choice)]
            touched = set(clusters[chosen])
            if all(p[g] <= level * len(chosen) / n for g in chosen) and \
                    all(cluster_p[c] <= level * len(touched) * np.sum(clusters[genes] == c) / n for c in touched):
                union |= set(chosen)
        return union

    def needed(self, p, clusters, starts):
        """The argument needed of p_filter_within, for sorted genes."""
        species = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        return np.array([self.simes(p[clusters == c]) * np.sum(species == species[clusters == c][0]) / np.sum(clusters == c) for c in range(clusters.max() + 1)])

    def test_p_filter_within_reports_the_largest_set_that_satisfies_both_layers(self):
        reported = 0
        for _ in range(40):
            p, species, clusters = self.species(n_species=4, genes=(1, 9))
            clusters = np.unique(species * 100 + clusters % 3, return_inverse=True)[1]
            p, clusters, starts = self.sorted(p, species, clusters)
            level = self.rng.choice([-1, .1, .4, .9], 4)
            found = p_filter_within(p, clusters, starts, self.needed(p, clusters, starts), level)
            expected = set().union(*(self.largest_set(p, clusters, np.arange(starts[i], starts[i + 1]), level[i]) for i in range(4)))
            self.assertEqual(set(np.flatnonzero(found)), expected)
            reported += len(expected)
        self.assertGreater(reported, 100)

    def test_p_filter_within_with_single_gene_clusters_is_bh(self):
        p, species, _ = self.species()
        p, genes, starts = self.sorted(p, species, np.arange(len(p)))
        found = p_filter_within(p, np.arange(len(p)), starts, self.needed(p, np.arange(len(p)), starts), np.full(len(starts) - 1, .1))
        np.testing.assert_array_equal(found, bh_within(p, np.repeat(np.arange(len(starts) - 1), np.diff(starts)), .1))

    def tree(self, p, species, clusters, share, a):
        """Definition of tree_reports at one level a, with the genes in any order."""
        found, m = np.zeros(len(p), dtype=bool), species.max() + 1
        for i in range(m):
            genes = np.flatnonzero(species == i)
            if self.simes(p[genes]) <= a:
                genes = genes[np.argsort(p[genes], kind="stable")]
                local = np.unique(clusters[genes], return_inverse=True)[1]
                starts = np.array([0, len(genes)])
                found[genes] = p_filter_within(p[genes], local, starts, self.needed(p[genes], local, starts), np.array([min(1, a / share[i])]))
        return found, (found.sum(), len(set(clusters[found])), len(set(species[found])))

    def test_tree_reports_match_their_definition(self):
        p, species, clusters = self.species()
        order = np.lexsort((p, species))
        share = self.rng.choice([.2, .6, 1.], species.max() + 1)
        masks, counts = tree_reports(*self.sorted(p, species, clusters), share)
        for k in (0, 10, 20, 25):
            found, expected = self.tree(p, species, clusters, share, TREE_LEVELS[k])
            np.testing.assert_array_equal(masks[k], found[order])
            self.assertEqual(tuple(counts[k]), expected)
        self.assertGreater(counts[25, 1], counts[25, 2])

    def test_two_trees_match_their_definition(self):
        both = bound = 0
        for _ in range(15):
            p, species, clusters = self.species(n_species=12)
            adjusted = np.minimum(1, np.round(self.rng.random(len(p)) ** self.rng.choice([1, 12], len(p), p=[.7, .3]), 5) + 1e-6)
            chance = [self.rng.integers(0, 3, (10, len(TREE_LEVELS), 3)).cumsum(axis=1) * [9, 3, 1] // 24 for _ in range(2)]
            null = [min(1, (1 + np.sum(p[species == i] > .01)) / (np.sum(species == i) * .99)) for i in range(12)]
            np.testing.assert_allclose(null_share(*self.sorted(p, species, clusters)[::2], .01), null)
            union, parts = np.zeros(len(p), dtype=bool), 0
            for tree, (evidence, share) in enumerate(((p, null), (np.where(p <= .01, adjusted, 1.), np.ones(12)))):
                kept, largest = np.zeros(len(p), dtype=bool), -1
                for k, a in enumerate(TREE_LEVELS):
                    found, (genes, units, n_species) = self.tree(evidence, species, clusters, share, a)
                    V = chance[tree][:, k]
                    pairs = zip(V.T, (genes, units, n_species)) if tree == 0 else ((V[:, 0], units), (V[:, 2], n_species))
                    if found.any() and all(np.mean([min(1, v / R) for v in false]) <= .4 / 4 for false, R in pairs):
                        kept, largest = found, k
                bound += 0 <= largest < len(TREE_LEVELS) - 1
                union, parts = union | kept, parts + kept.any()
            np.testing.assert_array_equal(two_trees(p, adjusted, species, clusters, chance, alpha=.4), union)
            both += parts == 2
        self.assertGreater(min(both, bound), 2)  # lists with findings of both trees, and trees that the shuffles stop before the last level


class OverlappingGroupTests(unittest.TestCase):
    """E28: parents (pathways) that share genes, against direct definitions with sets and loops."""

    def example(self, rng, n_genes=40, n_parents=12):
        """Random overlapping parents (every gene in at least one), a cluster per copy, a family per parent, and p-values with signal."""
        member = rng.random((n_genes, n_parents)) < .15
        member[np.arange(n_genes), rng.integers(n_parents, size=n_genes)] = True
        member = member[:, member.any(axis=0)]
        parents, genes = np.nonzero(member.T)
        clusters = np.unique(parents * 100 + rng.integers(4, size=len(genes)), return_inverse=True)[1]
        families = np.unique(rng.integers(6, size=member.shape[1]), return_inverse=True)[1]
        p = rng.uniform(size=n_genes) ** np.where(rng.random(n_genes) < .4, 6, 1)
        return p, genes, parents, clusters, families

    def simes_p(self, values):
        """Simes p-value of a list."""
        return min(1, min(len(values) * value / rank for rank, value in enumerate(sorted(values), 1)))

    def bh_set(self, values, level):
        """Keys rejected by BH among a dict key -> p-value."""
        cuts = [value for value in values.values() if value <= level * sum(v <= value for v in values.values()) / len(values)]
        return {key for key, value in values.items() if cuts and value <= max(cuts)}

    def tree(self, p, genes, parents, clusters, families, q):
        """Definition of tree_bh_overlapping: reported genes and kept parents."""
        copies = lambda parent, cluster=None: [g for g, a, c in zip(genes, parents, clusters) if a == parent and cluster in (None, c)]
        inside = {a: {c: self.simes_p(p[copies(a, c)]) for c in set(clusters[parents == a])} for a in set(parents)}
        Q = {a: self.simes_p(list(values.values())) for a, values in inside.items()}
        m = len(Q)
        if families is None:
            top = self.bh_set(Q, q)
        else:
            # The largest rejection set (threshold at one of the p-values) whose estimated false share m t / families is at most q
            hit = lambda t: {families[a] for a in Q if Q[a] <= t}
            passing = [len(hit(t)) for t in Q.values() if m * t / len(hit(t)) <= q]
            t = q * max(passing) / m if passing else -1
            top = {min((a for a in Q if families[a] == f), key=lambda a: (Q[a], a)) for f in hit(t)}
        found = set()
        for a in top:
            kept = self.bh_set(inside[a], q * len(top) / m)
            for c in kept:
                found |= self.bh_set({g: p[g] for g in copies(a, c)}, q * len(top) / m * len(kept) / len(inside[a]))
        return found, top

    def test_tree_of_copies_matches_its_definition(self):
        rng = np.random.default_rng(281)
        reported = 0
        for _ in range(150):
            p, genes, parents, clusters, families = self.example(rng)
            for q in (.1, .3):
                for family in (None, families):
                    found, kept = tree_bh_overlapping(p, genes, parents, clusters, family, q)
                    expected = self.tree(p, genes, parents, clusters, family, q)
                    self.assertEqual((set(np.flatnonzero(found)), set(np.flatnonzero(kept))), expected)
                    # Without clusters: the same as clusters of one gene each, because Simes of single genes is their p-value
                    single = tree_bh_overlapping(p, genes, parents, np.arange(len(genes)), family, q)
                    direct = tree_bh_overlapping(p, genes, parents, None, family, q)
                    np.testing.assert_array_equal(single[1], direct[1])
                    np.testing.assert_array_equal(single[0], direct[0])
                    reported += len(expected[0])
        self.assertGreater(reported, 500)

    def test_limiting_cases(self):
        rng = np.random.default_rng(282)
        for _ in range(60):
            p, genes, parents, clusters, families = self.example(rng)
            alone = np.arange(len(families))
            # One parent per family: Focused BH is BH
            np.testing.assert_array_equal(np.sort(one_per_group(p, np.arange(len(p)), .2)), np.sort(step_up(p, .2)))
            for groups in (None, clusters):
                for a, b in zip(tree_bh_overlapping(p, genes, parents, groups, alone, .2), tree_bh_overlapping(p, genes, parents, groups, None, .2)):
                    np.testing.assert_array_equal(a, b)
            # One parent per gene: the methods of E27
            species = np.sort(rng.integers(5, size=len(p)))
            species = np.unique(species, return_inverse=True)[1]
            sal = np.unique(species * 100 + rng.integers(3, size=len(p)), return_inverse=True)[1]
            parent = np.empty(sal.max() + 1, dtype=int)
            parent[sal] = species
            identity = np.arange(len(p))
            np.testing.assert_array_equal(tree_bh_overlapping(p, identity, species, None, None, .2)[0],
                                          discoveries(p, species, np.bincount(species), None, .2))
            np.testing.assert_array_equal(tree_bh_overlapping(p, identity, species, sal, None, .2)[0],
                                          discoveries(p, sal, np.bincount(sal), (parent, np.bincount(parent)), .2))
            np.testing.assert_array_equal(bh_min_share_overlapping(p, identity, species, .3, .2)[0], bh_min_share(p, species, .3, .2))

    def test_every_kept_parent_reports_a_gene_and_groups_keep_one_parent(self):
        rng = np.random.default_rng(283)
        for _ in range(60):
            p, genes, parents, clusters, families = self.example(rng)
            found, kept = tree_bh_overlapping(p, genes, parents, clusters, families, .3)
            self.assertTrue(np.all(np.bincount(parents, found[genes])[kept] > 0))
            self.assertLessEqual(np.bincount(families[kept], minlength=1).max(), 1)
            np.testing.assert_array_equal(np.flatnonzero(found), np.unique(genes[found[genes]]))

    def test_dagger_matches_its_definition(self):
        rng = np.random.default_rng(284)
        n_found = 0
        for _ in range(150):
            p, genes, parents, _, _ = self.example(rng)
            L, m = len(p), parents.max() + 1
            children = [set(genes[parents == a]) for a in range(m)]
            above = [{a for a in range(m) if g in children[a]} for g in range(L)]
            leaves = [sum(1 / len(above[g]) for g in children[a]) for a in range(m)]
            nodes = [1 + value for value in leaves]
            Q = [self.simes_p([p[g] for g in children[a]]) for a in range(m)]
            for q in (.1, .3):
                # Equations 5a and 6a of the paper, layer by layer
                level = lambda a, r: q * leaves[a] / L * (nodes[a] + r - 1) / nodes[a]
                first = max([r for r in range(1, m + 1) if sum(Q[a] <= level(a, r) for a in range(m)) >= r], default=0)
                top = {a for a in range(m) if first and Q[a] <= level(a, first)}
                allowed = [g for g in range(L) if above[g] <= top]
                second = max([r for r in range(1, L + 1) if sum(p[g] <= q / L * (r + len(top)) for g in allowed) >= r], default=0)
                expected = {g for g in allowed if second and p[g] <= q / L * (second + len(top))}
                found, rejected = dagger(p, genes, parents, q)
                self.assertEqual((set(np.flatnonzero(found)), set(np.flatnonzero(rejected))), (expected, top))
                n_found += len(expected)
        self.assertGreater(n_found, 200)

    def test_overlapping_filter_matches_its_definition(self):
        rng = np.random.default_rng(285)
        for _ in range(60):
            p, genes, parents, _, _ = self.example(rng)
            found = set(np.flatnonzero(bh(p, alpha=.2)))
            members = [set(genes[parents == a]) for a in range(parents.max() + 1)]
            kept = {a for a, inside in enumerate(members) if len(inside & found) >= .4 * len(inside) and inside & found}
            result = bh_min_share_overlapping(p, genes, parents, .4, .2)
            self.assertEqual((set(np.flatnonzero(result[0])), set(np.flatnonzero(result[1]))),
                             ({g for g in found if any(g in members[a] for a in kept)}, kept))


if __name__ == "__main__":
    unittest.main()
