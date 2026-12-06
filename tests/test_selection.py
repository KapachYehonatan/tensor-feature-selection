"""Stage 2: ranking, flat selection, the greedy correlation filter with masked-p BY, set redundancy, and the
marginal effect statistics with their feature-set summaries."""
from functools import partial
import unittest

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import roc_auc_score

from evaluation.selection import (balanced_pair_information, calibration_slope, chatterjee_xi_chunk,
                                  factor_adjusted_chunk, fligner_chunk, held_out_k_auroc, interaction_information,
                                  marginal_statistics, nonlinear_gcm, pid_synergy, rank_gram, relieff_weights,
                                  representation_gain, set_redundancy, set_summaries, storey_pi0, top_factors,
                                  unique_signal)
from methods.correction import by
from methods.selection import (azadkia_chatterjee, correlation_filter, flat, foci, greedy_correlation_filter,
                               rank_features)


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
        # Cluster weighting: each cluster's column against the mean of its members, averaged over clusters
        result = representation_gain(own, represented, column_of, members, per_cluster=True)
        clusters = [0, 2, 3]
        own_rows = [np.mean([np.mean(own[r, column_of == k]) for k in clusters]) for r in range(6)]
        rep_rows = [np.mean([represented[r, k] for k in clusters]) for r in range(6)]
        self.assertAlmostEqual(result["own"], own_rows[0] - np.mean(own_rows[1:]))
        self.assertAlmostEqual(result["represented"], rep_rows[0] - np.mean(rep_rows[1:]))
        self.assertEqual(result["n_clusters"], 3)

    def test_ks_can_be_skipped(self):
        Z, y = toy_counts(np.random.default_rng(3))
        test = marginal_statistics(Z, workers=1)
        full, _ = test(y)
        short, p = test(y, ks=False)
        self.assertNotIn("ks", short)
        self.assertNotIn("ks", p)
        np.testing.assert_allclose(short["auroc"], full["auroc"])



def brute_information(pairs):
    """Mutual information (nats) of equally weighted (a, b) pairs, by explicit counting."""
    from collections import Counter
    joint, left, right = Counter(pairs), Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    n = len(pairs)
    return sum(c / n * np.log((c / n) / (left[a] / n * right[b] / n)) for (a, b), c in joint.items())


class InteractionInformationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.y = np.repeat([0, 1], [30, 50])
        self.bins = rng.integers(0, 3, (80, 4))
        self.bins[:, 1] = np.where(rng.random(80) < .7, self.bins[:, 0], self.bins[:, 1])  # depends on column 0

    def test_balanced_information_by_counting(self):
        a, b, y = self.bins[:, 0], self.bins[:, 1], self.y
        conditional = np.mean([brute_information(list(zip(a[y == c], b[y == c]))) for c in (0, 1)])
        # Balanced mixture: weight each sample 1 / (2 n_c); with n_0 = 30, n_1 = 50, replicate 5 and 3 times
        pairs = [pair for c, times in ((0, 5), (1, 3)) for pair in zip(a[y == c], b[y == c]) for _ in range(times)]
        marginal, conditional_fast = balanced_pair_information(a, b, y)
        self.assertAlmostEqual(marginal, brute_information(pairs))
        self.assertAlmostEqual(conditional_fast, conditional)

    def test_duplicate_column_gives_minus_the_information(self):
        a, y = self.bins[:, 0], self.y
        weighted = [(value, c) for c, times in ((0, 5), (1, 3)) for value in a[y == c] for _ in range(times)]
        self.assertAlmostEqual(interaction_information(np.column_stack((a, a)), y), -brute_information(weighted))


class ReliefFTests(unittest.TestCase):
    def test_matches_neighbour_loop(self):
        rng = np.random.default_rng(11)
        X = rng.random((14, 5))
        X[:, 0] += .5 * (np.arange(14) < 6)
        y = (np.arange(14) < 6).astype(int)
        weights = relieff_weights(X, np.vstack((y, y[::-1])), k=2, chunk=2)
        ranks = (stats.rankdata(X, axis=0) - 1) / 13
        for row, labels in enumerate((y, y[::-1])):
            expected = np.zeros(5)
            for i in range(14):
                distance = np.round(((ranks - ranks[i]) ** 2).sum(axis=1), 9)  # ties: lower index first
                distance[i] = np.inf
                order = np.argsort(distance, kind="stable")
                hits = [j for j in order if labels[j] == labels[i] and j != i][:2]
                misses = [j for j in order if labels[j] != labels[i]][:2]
                expected += (np.abs(ranks[i] - ranks[misses]).sum(axis=0) - np.abs(ranks[i] - ranks[hits]).sum(axis=0))
            np.testing.assert_allclose(weights[row], expected / (14 * 2), atol=1e-12)


def brute_azadkia_chatterjee(y, z, X=None):
    """T_n by explicit loops over samples (no ties in the predictors)."""
    n = len(y)
    R = np.array([np.sum(y <= value) for value in y])
    L = np.array([np.sum(y >= value) for value in y])
    def neighbour(points, i):
        distance = np.sqrt(((points - points[i]) ** 2).sum(axis=1))
        distance[i] = np.inf
        return int(np.argmin(distance))
    z = z.reshape(n, -1)
    if X is None:
        M = [neighbour(z, i) for i in range(n)]
        return sum(n * min(R[i], R[M[i]]) - L[i] ** 2 for i in range(n)) / sum(L * (n - L))
    both = np.column_stack((X, z))
    N = [neighbour(X, i) for i in range(n)]
    M = [neighbour(both, i) for i in range(n)]
    return (sum(min(R[i], R[M[i]]) - min(R[i], R[N[i]]) for i in range(n))
            / sum(R[i] - min(R[i], R[N[i]]) for i in range(n)))


class FociTests(unittest.TestCase):
    def test_coefficient_matches_loop(self):
        rng = np.random.default_rng(12)
        X, z = rng.random((40, 2)), rng.random(40)
        y = (X[:, 0] + z + .3 * rng.random(40) > 1).astype(int)
        self.assertAlmostEqual(azadkia_chatterjee(y, z), brute_azadkia_chatterjee(y, z))
        self.assertAlmostEqual(azadkia_chatterjee(y, z, X), brute_azadkia_chatterjee(y, z, X))

    def test_picks_signals_and_skips_a_duplicate(self):
        rng = np.random.default_rng(13)
        n = 400
        signal_a, signal_b = rng.normal(size=n), rng.normal(size=n)
        y = (signal_a + signal_b + .3 * rng.normal(size=n) > 0).astype(int)
        Z = np.column_stack((signal_a, signal_a, signal_b, rng.normal(size=(n, 5))))  # column 1 duplicates column 0
        chosen = list(foci(Z, y))
        self.assertTrue({0, 1} & set(chosen[:2]) and 2 in chosen[:2])
        self.assertFalse({0, 1} <= set(chosen))



class EnrichedMetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20)
        self.n = 60
        self.y = np.repeat([0, 1], [25, 35])
        self.X = rng.random((self.n, 6)) + .4 * self.y[:, None] * (np.arange(6) < 2)  # no ties

    def test_xi_matches_chatterjee_formula(self):
        Y = np.vstack((self.y, self.y[::-1]))
        xi = chatterjee_xi_chunk(self.X, Y, np.random.default_rng(0))
        n = self.n
        for row, labels in enumerate(Y):
            for column in range(6):
                y_sorted = labels[np.argsort(self.X[:, column])]
                r = np.array([np.sum(y_sorted <= value) for value in y_sorted])
                l = np.array([np.sum(y_sorted >= value) for value in y_sorted])
                expected = 1 - n * np.abs(np.diff(r)).sum() / (2 * np.sum(l * (n - l)))
                self.assertAlmostEqual(xi[row, column], expected)

    def test_fligner_matches_scipy(self):
        ranks = (stats.rankdata(np.round(self.X, 1), axis=0) - 1) / (self.n - 1)  # with ties
        statistic = fligner_chunk(ranks, self.y)
        for column in range(6):
            expected = stats.fligner(ranks[self.y == 0, column], ranks[self.y == 1, column]).statistic
            self.assertAlmostEqual(statistic[0, column], expected)

    def test_signed_auroc(self):
        effects, _ = marginal_statistics(sparse.csc_matrix(self.X), workers=1)(self.y, ks=False)
        for column in range(6):
            auc = roc_auc_score(self.y, self.X[:, column])
            self.assertAlmostEqual(effects["auroc_signed"][0, column], auc - .5)

    def test_factor_adjustment_matches_residuals(self):
        ranks = (stats.rankdata(self.X, axis=0) - 1) / (self.n - 1)
        factors = top_factors(rank_gram(self.X), 2)
        partial = factor_adjusted_chunk(ranks, factors, self.y)
        design = np.column_stack((np.ones(self.n), factors))
        residual = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
        for column in range(6):
            expected = np.corrcoef(residual(ranks[:, column]), residual(self.y.astype(float)))[0, 1] ** 2
            self.assertAlmostEqual(partial[0, column], expected)

    def test_synergy_xor_and_duplicate(self):
        a = np.tile([0, 0, 1, 1], 25)
        b = np.tile([0, 1, 0, 1], 25)
        self.assertAlmostEqual(pid_synergy(np.column_stack((a, b)), a ^ b), np.log(2))
        informative = np.repeat([0, 1, 2, 2], 25)
        y = (np.arange(100) >= 50).astype(int)
        self.assertAlmostEqual(pid_synergy(np.column_stack((informative, informative)), y), 0)

    def test_unique_signal_matches_residuals(self):
        ranks = stats.rankdata(self.X, axis=0)
        value = unique_signal(ranks, self.y)
        correlation = np.corrcoef(ranks.T)
        np.fill_diagonal(correlation, 0)
        expected = []
        for column in range(6):
            nearest = np.abs(correlation[column]).argmax()
            design = np.column_stack((np.ones(self.n), ranks[:, nearest]))
            residual = lambda v: v - design @ np.linalg.lstsq(design, v, rcond=None)[0]
            expected.append(np.corrcoef(residual(ranks[:, column]), residual(self.y.astype(float)))[0, 1] ** 2)
        self.assertAlmostEqual(value, np.mean(expected))

    def test_gcm_separates_conditional_dependence(self):
        rng = np.random.default_rng(21)
        n = 400
        columns = rng.normal(size=(n, 3))
        columns[:, 1] += columns[:, 0]  # correlated columns
        null = nonlinear_gcm(columns, rng.integers(0, 2, n))  # y independent of every column: T^2 about 1
        y = (columns[:, 2] + .3 * rng.normal(size=n) > 0).astype(int)  # column 2 matters given the others
        dependent = nonlinear_gcm(columns, y)
        self.assertLess(null, 4)
        self.assertGreater(dependent, 10)

    def test_calibration_slope_near_one(self):
        rng = np.random.default_rng(22)
        logit = rng.normal(0, 2, 20000)
        y = (rng.random(20000) < 1 / (1 + np.exp(-logit))).astype(int)
        self.assertAlmostEqual(calibration_slope(y, 1 / (1 + np.exp(-logit))), 1, delta=.05)


if __name__ == "__main__":
    unittest.main()
