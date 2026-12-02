"""Stage 2: ranking, flat selection, the greedy correlation filter with masked-p BY, and set redundancy."""
from functools import partial
import unittest

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import roc_auc_score

from evaluation.selection import held_out_k_auroc, set_redundancy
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



class RedundancyTests(unittest.TestCase):
    def test_set_redundancy_matches_brute_force(self):
        rng = np.random.default_rng(3)
        values = rng.exponential(size=(40, 30)) * (rng.random((40, 30)) < .5)
        values[:, 1] = values[:, 0]  # a duplicate pair
        values[:, 2] = 0  # constant: left out
        Z = sparse.csr_matrix(values)
        columns = np.arange(30)
        varying = np.delete(columns, 2)
        rho2 = stats.spearmanr(values[:, varying]).statistic ** 2
        np.fill_diagonal(rho2, 0)
        nearest = rho2.max(axis=1)
        redundancy, chance = set_redundancy(Z, columns)
        self.assertAlmostEqual(redundancy, nearest.mean())
        self.assertAlmostEqual(nearest[0], 1)  # the duplicate pair
        # Above max_queries: the seeded random features, each against the whole set
        rng = np.random.default_rng(42)
        queries = np.sort(rng.choice(len(varying), 10, replace=False))
        self.assertAlmostEqual(set_redundancy(Z, columns, max_queries=10)[0], nearest[queries].mean())
        # Chance level: the same statistic on independently shuffled columns, below the real value here
        self.assertLess(chance, redundancy)
        self.assertTrue(np.isnan(set_redundancy(Z, [0])[0]))


class HeldOutKTests(unittest.TestCase):
    def test_held_out_k_auroc_matches_brute_force(self):
        rng = np.random.default_rng(5)
        n_folds, ks, n = 5, (2, 5, 10), 12
        rows = []
        for fold in range(n_folds):
            y = np.arange(n) % 2
            for k in ks:
                rows += [dict(dataset="d", method="m", fold=fold, requested_k=k, y=label, probability=p)
                         for label, p in zip(y, rng.random(n) + .3 * y * (k == 5))]
        predictions = pd.DataFrame(rows + [dict(row, requested_k=50) for row in rows[:n]])  # 50: not a candidate
        # Brute force: for each fold, the K best on the other folds, scored on the fold
        auroc = {(fold, k): roc_auc_score(*predictions.query("fold == @fold and requested_k == @k")[["y", "probability"]]
                                          .to_numpy().T) for fold in range(n_folds) for k in ks}
        scores, chosen = [], []
        for fold in range(n_folds):
            others = {k: np.mean([auroc[other, k] for other in range(n_folds) if other != fold]) for k in ks}
            best = max(ks, key=lambda k: (others[k], -k))
            scores.append(auroc[fold, best])
            chosen.append(best)
        result = held_out_k_auroc(predictions, ks).iloc[0]
        self.assertAlmostEqual(result.auroc_selected_k, np.mean(scores))
        self.assertEqual(result.selected_k, np.median(chosen))


if __name__ == "__main__":
    unittest.main()
