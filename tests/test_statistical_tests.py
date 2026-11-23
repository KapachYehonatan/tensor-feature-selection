"""Stage 3: Mann-Whitney equals SciPy; Bins e-values have null expectation one."""
import itertools
import unittest

import numpy as np
from scipy import sparse, stats

from methods.statistical_tests import bins_evalue, mann_whitney, value_bins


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
