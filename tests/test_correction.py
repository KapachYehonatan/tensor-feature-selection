"""Stage 4: BY and e-BH discovery sets, including untested hypotheses in the family; held-out replication."""
import unittest

import numpy as np
from scipy import sparse, stats

from evaluation.correction import held_out_p_values, replication_fold, replication_rate
from methods.correction import by, ebh


class CorrectionTests(unittest.TestCase):
    def test_by_matches_scipy_and_counts_untested_as_null(self):
        p = np.array([.001, .004, .020, .4, .9])
        np.testing.assert_array_equal(by(p, alpha=.1), stats.false_discovery_control(p, method="by") <= .1)
        np.testing.assert_array_equal(by(p, alpha=.1), [True, True, True, False, False])
        np.testing.assert_array_equal(by(p, n_hypotheses=10, alpha=.1), [True, True, False, False, False])
        self.assertEqual(len(by(np.array([]))), 0)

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
