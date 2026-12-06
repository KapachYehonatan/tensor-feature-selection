"""Stage 2: ranking, flat selection, the greedy correlation filter with masked-p BY, set redundancy, and the
marginal effect statistics with their feature-set summaries."""
from functools import partial
import unittest

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import roc_auc_score

from evaluation.selection import (held_out_k_auroc, marginal_statistics, representation_gain, set_redundancy,
                                  set_summaries, storey_pi0)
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


def toy_counts(rng, n=40, n_columns=14):
    """Nonnegative sparse toy matrix with ties, zeros and label dependence, and its labels (16 cases)."""
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, 16, replace=False)] = 1
    detected = rng.random((n, n_columns)) < np.linspace(.15, .95, n_columns) + .1 * y[:, None]
    values = np.round(rng.lognormal(size=(n, n_columns)) + .5 * y[:, None], 1)  # rounding makes ties
    values[:, 0] = np.round(values[:, 0])  # heavy ties
    return sparse.csc_matrix(values * detected), y


def brute_force_marginal(x, y):
    """Every marginal statistic and p-value of one column by a direct per-column computation."""
    cases, controls = x[y == 1], x[y == 0]
    n1, n0 = len(cases), len(controls)
    u, p_auroc = stats.mannwhitneyu(cases, controls, method="asymptotic")
    result = dict(auroc=((u / (n1 * n0) - .5) ** 2, p_auroc))
    for name, indicator in (("presence", x > 0), ("tail", x > np.quantile(x[x > 0], .9))):
        share1, share0, pooled = indicator[y == 1].mean(), indicator[y == 0].mean(), indicator.mean()
        se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
        result[name] = ((share1 - share0) ** 2, 2 * stats.norm.sf(abs(share1 - share0) / se) if se > 0 else 1.)
    detected1, detected0 = cases[cases > 0], controls[controls > 0]
    if min(len(detected1), len(detected0)) >= 2:
        u, p = stats.mannwhitneyu(detected1, detected0, method="asymptotic")
        result["abundance"] = ((u / (len(detected1) * len(detected0)) - .5) ** 2, p)
    else:
        result["abundance"] = (np.nan, np.nan)
    median = np.median(x[x > 0])
    bins = np.where(x == 0, 0, np.where(x <= median, 1, 2))
    freq1 = np.bincount(bins[y == 1], minlength=3) / n1
    freq0 = np.bincount(bins[y == 0], minlength=3) / n0
    mixture = (freq1 + freq0) / 2
    entropy = lambda q: -np.sum(q[q > 0] * np.log(q[q > 0]))
    table = np.array([np.bincount(bins[y == c], minlength=3) for c in (0, 1)])
    table = table[:, table.sum(axis=0) > 0]
    g_test = stats.chi2_contingency(table, correction=False, lambda_="log-likelihood")[0] if table.shape[1] > 1 else 0
    result["information"] = (entropy(mixture) - (entropy(freq1) + entropy(freq0)) / 2,
                             stats.chi2.sf(g_test, table.shape[1] - 1) if table.shape[1] > 1 else 1.)
    ks = stats.ks_2samp(cases, controls).statistic
    result["ks"] = (ks, stats.kstwobign.sf(ks * np.sqrt(n1 * n0 / (n1 + n0))))
    return result


class MarginalStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.Z, self.y = toy_counts(np.random.default_rng(3))
        self.test = marginal_statistics(self.Z, workers=2)

    def test_statistics_match_brute_force(self):
        effects, p = self.test(self.y)
        dense = self.Z.toarray()
        for column in range(dense.shape[1]):
            expected = brute_force_marginal(dense[:, column], self.y)
            for name, (effect, p_value) in expected.items():
                np.testing.assert_allclose(effects[name][0, column], effect, rtol=1e-9, atol=1e-12,
                                           err_msg=f"{name} effect, column {column}")
                np.testing.assert_allclose(p[name][0, column], p_value, rtol=1e-7, atol=1e-12,
                                           err_msg=f"{name} p-value, column {column}")

    def test_batch_equals_single_calls(self):
        rng = np.random.default_rng(4)
        Y = np.array([rng.permutation(self.y) for _ in range(3)])
        batch, _ = self.test(Y, p_values=False)
        for row, labels in enumerate(Y):
            single, _ = self.test(labels, p_values=False)
            for name in batch:
                np.testing.assert_allclose(batch[name][row], single[name][0])


class SetSummaryTests(unittest.TestCase):
    def test_null_rows_give_zero_density(self):
        rng = np.random.default_rng(6)
        shuffled = rng.random((5, 200))
        summary = set_summaries(shuffled.mean(axis=0), shuffled, rng.random(200), qs=(.01, 1.))
        self.assertAlmostEqual(summary["density"], 0)

    def test_concentration_by_hand(self):
        shuffled = np.array([[1., 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])  # top-1 sum 1, total 1 in every row
        observed = np.array([5., 2, 0, np.nan])  # 3 defined columns: top ceil(.34 * 3) = 2 columns
        summary = set_summaries(observed, shuffled, np.array([.01, .2, .9, np.nan]), qs=(.25, .34, 1.))
        self.assertEqual(summary["n_defined"], 3)
        self.assertAlmostEqual(summary["density"], 7 / 3 - 1 / 4)
        self.assertAlmostEqual(summary["concentration_0.25"], (5 - 1) / (7 - 1))
        self.assertAlmostEqual(summary["concentration_0.34"], (7 - 1) / (7 - 1))
        self.assertAlmostEqual(summary["concentration_1"], 1)
        self.assertAlmostEqual(summary["nonnull_share"], 1 - storey_pi0(np.array([.01, .2, .9])))

    def test_storey_pi0(self):
        self.assertAlmostEqual(storey_pi0(np.array([.1, .2, .3, .8, np.nan])), .25 / .5)
        self.assertEqual(storey_pi0(np.array([.9, .95])), 1.)



class RepresentationGainTests(unittest.TestCase):
    def test_matches_feature_loop(self):
        rng = np.random.default_rng(8)
        own, represented = rng.random((6, 10)), rng.random((6, 4))
        column_of = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
        members = column_of != 1  # column 1 stands for a singleton, left out
        result = representation_gain(own, represented, column_of, members)
        # Brute force: each member's own and representative effect, row by row
        own_rows = [np.mean([own[r, j] for j in range(10) if members[j]]) for r in range(6)]
        rep_rows = [np.mean([represented[r, column_of[j]] for j in range(10) if members[j]]) for r in range(6)]
        self.assertAlmostEqual(result["own"], own_rows[0] - np.mean(own_rows[1:]))
        self.assertAlmostEqual(result["represented"], rep_rows[0] - np.mean(rep_rows[1:]))
        self.assertAlmostEqual(result["represented_null_sd"], np.std(rep_rows[1:], ddof=1))
        self.assertEqual(result["n_raw"], 9)

    def test_ks_can_be_skipped(self):
        Z, y = toy_counts(np.random.default_rng(3))
        test = marginal_statistics(Z, workers=1)
        full, _ = test(y)
        short, p = test(y, ks=False)
        self.assertNotIn("ks", short)
        self.assertNotIn("ks", p)
        np.testing.assert_allclose(short["auroc"], full["auroc"])


if __name__ == "__main__":
    unittest.main()
