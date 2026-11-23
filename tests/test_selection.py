"""Stage 2: ranking, flat selection and the greedy correlation filter with masked-p BY."""
from functools import partial
import unittest

import numpy as np
from scipy import sparse

from methods.correction import by
from methods.selection import correlation_filter, flat, greedy_correlation_filter, rank_features


class SelectionTests(unittest.TestCase):
    def setUp(self):
        a, c = np.array([-1, -1, 1, 1]), np.array([-1, 1, -1, 1])
        self.Z = sparse.csr_matrix(np.column_stack((a + 2, a + 3, c + 2, a + c + 5, a - c + 5)).astype(float))
        self.p = np.array([.001, .004, .020, .4, .9])
        self.correct = partial(by, n_hypotheses=5, alpha=.1)

    def test_ranking_breaks_ties_by_id(self):
        np.testing.assert_array_equal(rank_features(np.array([.2, .1, .2]), np.array([9, 5, 3]), False), [1, 2, 0])
        np.testing.assert_array_equal(rank_features(np.array([1., 3., 3.]), np.array([0, 2, 1]), True), [2, 1, 0])

    def test_flat_and_correlation_filter(self):
        order = rank_features(self.p, np.arange(5), False)
        ranking, discoveries = flat(self.Z, order, self.p, self.correct, 3)
        np.testing.assert_array_equal(ranking, [0, 1, 2])
        np.testing.assert_array_equal(discoveries, [0, 1, 2])
        # Column 1 duplicates column 0 (r = 1); BY on the masked family keeps only column 0
        ranking, discoveries = correlation_filter(self.Z, order, self.p, self.correct, 75, threshold=.8)
        np.testing.assert_array_equal(ranking, [0, 2, 3, 4])
        np.testing.assert_array_equal(discoveries, [0])
        self.assertEqual(len(greedy_correlation_filter(self.Z, [], .8)), 0)


if __name__ == "__main__":
    unittest.main()
