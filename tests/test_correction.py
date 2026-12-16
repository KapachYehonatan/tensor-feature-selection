"""Stage 4: BH, BY and e-BH discovery sets, with untested hypotheses in the family; grouped testing (Simes, TreeBH,
ARI) and burst size; held-out replication."""
import unittest

import numpy as np
from scipy import sparse, stats

from evaluation.correction import (bh_null_count, burst_size, held_out_p_values, p_value_cdf, replication_fold,
                                   replication_rate)
from experiments.grouped_testing import shuffle_within
from methods.correction import (bh, by, ebh, guaranteed_genes, jer_bound, jer_calibrate, simes, simes_lambda, step_up,
                                tree_bh)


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

    def test_simes_lambda_and_calibration_match_brute_force(self):
        rng = np.random.default_rng(33)
        for _ in range(200):
            p = rng.uniform(size=rng.integers(1, 40)) ** rng.uniform(1, 4)
            brute = min(len(p) * p_k / k for k, p_k in enumerate(np.sort(p), start=1))
            self.assertAlmostEqual(simes_lambda(p, cap=1.), min(1., brute))
            self.assertAlmostEqual(simes_lambda(p, cap=.3), min(.3, brute))
        # Calibration: the largest bank value with at most floor(alpha B) values at or below it
        bank = np.array([.5, .02, .3, .02, .9, .04, .7, .6, .8, .1])
        self.assertEqual(jer_calibrate(bank, .2), .02)  # two values at or below .02
        self.assertEqual(jer_calibrate(bank, .3), .04)
        self.assertEqual(jer_calibrate(bank, .1), 0.)  # .02 is shared by two permutations

    def test_jer_bound_matches_brute_force_and_holds_under_independence(self):
        rng = np.random.default_rng(34)
        for _ in range(200):
            p, lam = rng.uniform(size=rng.integers(0, 15)) ** 3, rng.uniform(0, .5)
            m = len(p) + 20
            brute = min([len(p)] + [np.sum(p > lam * k / m) + k - 1 for k in range(1, m + 1)])
            self.assertEqual(jer_bound(p, m, lam), brute)
        # Independent uniform nulls: calibrate on one bank, then the bound on the BH set must fail (claim a true
        # discovery) in at most about alpha of fresh draws; with alpha = 0.1 and 2000 draws, SE 0.007
        m, alpha = 200, .1
        lam = jer_calibrate([simes_lambda(row) for row in rng.uniform(size=(2000, m))], alpha)
        failures = []
        for row in rng.uniform(size=(2000, m)):
            hits = step_up(row, .5)  # a liberal set, so that most draws have discoveries
            failures.append(jer_bound(row[hits], m, lam) < len(hits))
        self.assertLess(np.mean(failures), alpha + .025)
        self.assertAlmostEqual(lam, alpha, delta=.03)  # Simes: λ_b is uniform under independence

    def test_grouped_procedures_match_brute_force(self):
        rng = np.random.default_rng(32)
        for _ in range(500):
            # Clusters of random sizes (many singletons) and p-values with ties and small values
            groups = np.unique(rng.integers(0, 12, rng.integers(1, 40)), return_inverse=True)[1]
            sizes, d = np.bincount(groups), len(groups)
            p = np.round(rng.uniform(size=d) ** rng.integers(1, 6), 3)
            order, lam, q = np.argsort(p), rng.uniform(.05, .6), .2
            members = [p[groups == group] for group in range(len(sizes))]

            # Simes: min over the sorted members of s p_(r) / r
            P = simes(p, order, groups, sizes)
            np.testing.assert_allclose(P, [min(len(part) * value / rank for rank, value in enumerate(np.sort(part), 1))
                                           for part in members])
            # TreeBH: BH inside each selected cluster, and every selected cluster keeps a gene
            selected = bh(P, alpha=q)
            level = q * selected.sum() / len(sizes)
            kept = tree_bh(p, order, groups, sizes, selected, level)
            expected = [bh(part, alpha=level).sum() if keep else 0 for part, keep in zip(members, selected)]
            np.testing.assert_array_equal(kept, expected)
            np.testing.assert_array_equal(kept > 0, selected)
            # ARI: cluster size minus the JER bound; at least 1 exactly when the Simes p-value is at most λ s / d
            guaranteed = guaranteed_genes(p, order, groups, len(sizes), d, lam)
            np.testing.assert_array_equal(guaranteed, [len(part) - jer_bound(part, d, lam) for part in members])
            np.testing.assert_array_equal(guaranteed > 0, P <= lam * sizes / d)

    def test_tree_bh_on_single_genes_is_bh(self):
        p = np.random.default_rng(37).uniform(size=200) ** 3
        groups, sizes, order = np.arange(200), np.ones(200, dtype=int), np.argsort(p)
        np.testing.assert_array_equal(simes(p, order, groups, sizes), p)
        selected = bh(p, alpha=.1)
        np.testing.assert_array_equal(tree_bh(p, order, groups, sizes, selected, .1 * selected.mean()), selected)

    def test_guaranteed_genes_on_the_template(self):
        # Every p-value exactly on the template, p_(r) = λ r / d: each gene alone is worth 1, not rounded down to 0
        d, lam = 999, .1234
        p = lam * np.arange(1, d + 1) / d
        self.assertEqual(guaranteed_genes(p, np.arange(d), np.zeros(d, dtype=int), 1, d, lam)[0], 1)
        self.assertEqual(jer_bound(p, d, lam), d - 1)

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
