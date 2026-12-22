"""Stage 3: Mann-Whitney and pooled t equal SciPy; the exact tests equal enumeration; Bins e-values have mean one."""
import itertools
import unittest

import numpy as np
from scipy import sparse, stats

from methods.statistical_tests import (bins_evalue, mann_whitney, mann_whitney_exact, mann_whitney_one_sided,
                                       pooled_t_test, two_part_exact, value_bins)


class MannWhitneyTests(unittest.TestCase):
    def test_matches_scipy_with_ties_and_unequal_groups(self):
        values = np.array([[0, 1, 0, 0], [0, 1, 1, 0], [1, 2, 1, 1], [1, 3, 2, 1], [3, 3, 0, 3], [5, 4, 3, 5.]])
        labels = np.array([np.isin(np.arange(6), group).astype(int)
                           for size in range(1, 6) for group in itertools.combinations(range(6), size)])
        expected = np.array([stats.mannwhitneyu(values[y == 1], values[y == 0], axis=0, alternative="two-sided",
                                                method="asymptotic").pvalue for y in labels])
        for workers in (1, 24):
            p = mann_whitney(sparse.csr_matrix(values), workers=workers)(labels)
            np.testing.assert_array_equal(p, expected)


class PooledTTests(unittest.TestCase):
    def test_matches_scipy_for_many_label_vectors(self):
        rng = np.random.default_rng(30)
        values = np.round(np.maximum(rng.normal(size=(12, 7)), 0), 1)  # zeros and ties
        labels = np.array([np.isin(np.arange(12), group).astype(int)
                           for group in itertools.combinations(range(12), 5)])[::7]
        expected = np.array([stats.ttest_ind(values[y == 1], values[y == 0], equal_var=True).pvalue for y in labels])
        for workers in (1, 4):
            p = pooled_t_test(sparse.csr_matrix(values), workers=workers)(labels)
            np.testing.assert_allclose(p, expected, rtol=1e-9)

    def test_zero_pooled_variance_gives_p_one(self):
        values = np.array([[0, 1], [0, 2], [3, 0], [3, 5.]])  # column 0 is constant within each class
        p = pooled_t_test(sparse.csr_matrix(values), workers=1)(np.array([0, 0, 1, 1]))
        self.assertEqual(p[0, 0], 1.)
        self.assertLess(p[0, 1], 1.)


def tie_broken_ranks(column):
    """Ranks 1..s of a column's non-zero entries, ties broken by sample order; 0 for zeros."""
    nonzero = np.flatnonzero(column)
    ranks = np.zeros(len(column))
    ranks[nonzero[np.lexsort((nonzero, column[nonzero]))]] = np.arange(1, len(nonzero) + 1)
    return ranks


def two_part_parts(column, y):
    """Fisher p1 on presence and exact Wilcoxon p2 among the non-zeros, from SciPy."""
    ranks, present = tie_broken_ranks(column), column > 0
    n, n1, s, j = len(y), y.sum(), present.sum(), (y * present).sum()
    p1 = stats.fisher_exact([[j, n1 - j], [s - j, n - n1 - s + j]]).pvalue
    cases, controls = ranks[present & (y == 1)], ranks[present & (y == 0)]
    if len(cases) == 0 or len(controls) == 0:
        return p1, 1.
    return p1, stats.mannwhitneyu(cases, controls, alternative="two-sided", method="exact").pvalue


class ExactPermutationTests(unittest.TestCase):
    """Exact Mann-Whitney and two-part tests against enumeration of every label vector."""

    @classmethod
    def setUpClass(cls):
        # 11 samples, 4 cases; 1 to 11 non-zero samples per column, with ties among the non-zeros
        values = np.zeros((11, 7))
        values[3, 0] = 2
        values[[2, 6], 1] = 1
        values[[0, 5, 9], 2] = [1, 1, 4]
        values[[1, 2, 4, 7, 8], 3] = [5, 3, 3, 3, 1]
        values[:8, 4] = np.arange(8, 0, -1)
        values[1:, 5] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8]
        values[:, 6] = np.arange(11, 0, -1)
        cls.values = values
        cls.labels = np.array([np.isin(np.arange(11), group).astype(int)
                               for group in itertools.combinations(range(11), 4)])

    def test_mann_whitney_matches_enumeration(self):
        n, n1 = 11, 4
        expected = np.empty((len(self.labels), self.values.shape[1]))
        for k, column in enumerate(self.values.T):
            # Midranks for all ties: the zeros and the tied non-zeros
            distance = np.abs(2 * self.labels @ stats.rankdata(column) - n1 * (n + 1))
            expected[:, k] = (distance[None, :] >= distance[:, None] - 1e-9).mean(axis=1)
        for workers in (1, 4):
            p = mann_whitney_exact(sparse.csr_matrix(self.values), workers=workers)(self.labels)
            np.testing.assert_allclose(p, expected, rtol=1e-10)

    def test_mann_whitney_matches_coin(self):
        # R 4.5.3, coin 1.4.5: pvalue(wilcox_test(z ~ group, distribution = "exact")), 12 cases of 30 samples
        column = np.array([0] * 18 + [1, 1, 2, 3, 3, 3, 4, 5, 6, 6, 6, 7.])
        cases = [[0, 1, 2, *range(20, 29)], [*range(10), 18, 23], [*range(12)]]
        labels = np.array([np.isin(np.arange(30), group).astype(int) for group in cases])
        p = mann_whitney_exact(sparse.csr_matrix(column[:, None]), workers=1)(labels)
        np.testing.assert_allclose(p[:, 0], [0.000815034934817149, 0.0200243776318897, 0.000425281864562224],
                                   rtol=1e-12)

    def test_one_sided_mann_whitney_matches_enumeration(self):
        # 4 cases of 11 and the opposite imbalance, with zeros and tied non-zeros
        for labels in (self.labels, 1 - self.labels):
            expected = np.empty((2, len(labels), self.values.shape[1]))
            for k, column in enumerate(self.values.T):
                rank_sum = labels @ stats.rankdata(column)
                expected[0, :, k] = (rank_sum[None, :] >= rank_sum[:, None] - 1e-9).mean(axis=1)
                expected[1, :, k] = (rank_sum[None, :] <= rank_sum[:, None] + 1e-9).mean(axis=1)
            for workers in (1, 4):
                p = mann_whitney_one_sided(sparse.csr_matrix(self.values), workers=workers)(labels)
                np.testing.assert_allclose(p, expected, rtol=1e-10)

    def test_one_sided_mann_whitney_of_dense_columns_matches_scipy(self):
        p = mann_whitney_one_sided(sparse.csr_matrix(self.values), max_nonzero=0, workers=1)(self.labels[:20])
        for b, y in enumerate(self.labels[:20]):
            for side, alternative in enumerate(("greater", "less")):
                expected = stats.mannwhitneyu(self.values[y == 1], self.values[y == 0], alternative=alternative,
                                              method="asymptotic").pvalue
                np.testing.assert_allclose(p[side, b], expected, rtol=1e-10)

    def test_two_part_matches_enumeration(self):
        expected = np.empty((len(self.labels), self.values.shape[1]))
        for k, column in enumerate(self.values.T):
            parts = np.array([two_part_parts(column, y) for y in self.labels])
            statistic = -2 * np.log(parts).sum(axis=1)
            expected[:, k] = (statistic[None, :] >= statistic[:, None] - 1e-9).mean(axis=1)
        for workers in (1, 4):
            p = two_part_exact(sparse.csr_matrix(self.values), workers=workers)(self.labels)
            np.testing.assert_allclose(p, expected, rtol=1e-10)

    def test_p_values_are_valid_at_every_attained_level(self):
        for test in (mann_whitney_exact, two_part_exact):
            p = test(sparse.csr_matrix(self.values), workers=1)(self.labels)
            for column in p.T:
                levels = np.unique(column)
                share = (column[:, None] <= levels[None, :] + 1e-12).mean(axis=0)
                self.assertTrue(np.all(share <= levels + 1e-12))

    def test_dense_columns_use_the_approximations(self):
        # With S = 3, columns with more non-zeros fall back to the asymptotic tests
        matrix = sparse.csr_matrix(self.values)
        dense = (self.values > 0).sum(axis=0) > 3
        p = mann_whitney_exact(matrix, max_nonzero=3, workers=1)(self.labels)
        np.testing.assert_array_equal(p[:, dense], mann_whitney(matrix[:, dense], workers=1)(self.labels))
        np.testing.assert_allclose(p[:, ~dense], mann_whitney_exact(matrix, workers=1)(self.labels)[:, ~dense])
        p = two_part_exact(matrix, max_nonzero=3, workers=1)(self.labels)
        for k in np.flatnonzero(dense):
            column, present = self.values[:, k], self.values[:, k] > 0
            ranks = tie_broken_ranks(column)
            for b, y in enumerate(self.labels):
                cases, controls = ranks[present & (y == 1)], ranks[present & (y == 0)]
                p2 = 1. if len(cases) == 0 or len(controls) == 0 else stats.mannwhitneyu(
                    cases, controls, alternative="two-sided", method="asymptotic").pvalue
                p1 = two_part_parts(column, y)[0]
                self.assertAlmostEqual(p[b, k], stats.chi2.sf(-2 * np.log(p1 * p2), 4), places=12)


class BinsEValueTests(unittest.TestCase):
    def test_exact_null_expectation_is_one(self):
        x = sparse.csr_matrix([[0, 1], [0, 1], [1, 2], [2, 3], [4, 4], [8, 5.]])
        labels = np.array([np.isin(np.arange(6), group).astype(int) for group in itertools.combinations(range(6), 3)])
        log_e = bins_evalue(x)(labels)
        np.testing.assert_allclose(np.exp(log_e).mean(axis=0), 1, atol=1e-12)
        self.assertEqual(bins_evalue(x[:, :0])(labels).shape, (20, 0))

    def test_high_bin_uses_each_columns_nonzero_median(self):
        rng = np.random.default_rng(0)
        values = rng.integers(0, 4, (30, 50)) * (rng.random((30, 50)) < .5)  # ties, odd and even counts
        values[:, 0] = 0
        _, high, bin_sizes = value_bins(sparse.csr_matrix(values.astype(float)))
        expected = np.zeros(values.shape, dtype=bool)
        for column in range(values.shape[1]):
            nonzero = values[:, column] > 0
            if nonzero.any():
                expected[:, column] = nonzero & (values[:, column] > np.median(values[nonzero, column]))
        np.testing.assert_array_equal(high.toarray(), expected)
        np.testing.assert_array_equal(bin_sizes.sum(axis=1), 30)


if __name__ == "__main__":
    unittest.main()
