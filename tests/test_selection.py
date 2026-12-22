"""Stage 2: ranking, flat selection, the greedy correlation filter with masked-p BY, set redundancy, and the
marginal effect statistics with their feature-set summaries."""
from functools import partial
import itertools
import unittest

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluation.selection import (ORDERINGS, balanced_log_loss, balanced_pair_information, basis_logistic,
                                  best_setting, calibration_slope, column_scale, dual_logistic, dual_predict,
                                  kernel_basis, kernel_probabilities, mann_whitney_order, nested_fold,
                                  nested_pipelines_fold, new_model, scaled_gram, chatterjee_xi_chunk,
                                  factor_adjusted_chunk, fligner_chunk, held_out_k_auroc, interaction_information,
                                  marginal_statistics, nonlinear_gcm, pid_synergy, rank_gram, relieff_weights,
                                  list_correlations, representation_gain, set_redundancy, set_summaries, storey_pi0, top_factors,
                                  top_k_kernels, unique_signal, westfall_young, column_metrics,
                                  expected_bin_information, top_k_means, top_k_order)
from methods.correction import by
from methods.selection import (azadkia_chatterjee, correlation_filter, flat, foci, greedy_correlation_filter,
                               l1_entry_order, mrmr_order, pooled_t, pooled_t_order, rank_features)
from methods.statistical_tests import nonzero_median, pooled_ranks, value_bins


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


class ListCorrelationTests(unittest.TestCase):
    def test_matches_residual_correlations(self):
        rng = np.random.default_rng(6)
        y = np.repeat([0, 1], [25, 15])
        values = rng.exponential(size=(40, 6)) * (rng.random((40, 6)) < .6) + y[:, None] * rng.random(6)
        values[:, 5] = 0  # constant: left out
        ranks = stats.rankdata(values[:, :5], axis=0)
        design = np.column_stack((np.ones(40), y))
        residuals = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
        result = list_correlations(values, y)
        for suffix, columns in (("", ranks), ("_given_y", residuals)):
            rho = np.abs(np.corrcoef(columns.T))
            pairs = [rho[k, l] for k, l in itertools.combinations(range(5), 2)]
            nearest = [max(rho[k, l] for l in range(5) if l != k) for k in range(5)]
            self.assertAlmostEqual(result["mean_abs" + suffix], np.mean(pairs))
            self.assertAlmostEqual(result["nnr_abs" + suffix], np.mean(nearest))
        self.assertTrue(np.isnan(list_correlations(values[:, :1], y)["mean_abs"]))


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


def absolute_spearman(a, b):
    """|Spearman rho| from scipy, 0 if either vector is constant."""
    return 0. if np.ptp(a) == 0 or np.ptp(b) == 0 else abs(stats.spearmanr(a, b).statistic)


def brute_mrmr(Z, y, limit, redundancy):
    """Greedy mRMR that rescores every remaining column at every step."""
    dense = Z.toarray()
    m = dense.shape[1]
    relevance = np.array([absolute_spearman(dense[:, k], y) for k in range(m)])
    by_relevance = np.lexsort((np.arange(m), -relevance))
    picked = []
    for _ in range(limit):
        scores = {}
        for k in by_relevance:
            if k not in picked:
                red = [absolute_spearman(dense[:, k], dense[:, s]) for s in picked]
                scores[k] = relevance[k] - ((max(red) if redundancy == "max" else np.mean(red)) if red else 0)
        best = max(scores.values())
        picked.append(next(k for k in by_relevance if k in scores and scores[k] >= best - 1e-12))
    return picked


def l1_toy(rng, n=60, m=80):
    """Scaled columns with a few signals, and imbalanced labels."""
    y = (np.arange(n) < 22).astype(int)
    X = rng.normal(size=(n, m)) + .9 * y[:, None] * (np.arange(m) < 6)
    return X / X.std(axis=0), y


class OrderingTests(unittest.TestCase):
    def test_pooled_t_matches_scipy(self):
        Z, y = toy_counts(np.random.default_rng(20))
        dense = Z.toarray()
        expected = stats.ttest_ind(dense[y == 1], dense[y == 0], equal_var=True).statistic
        np.testing.assert_allclose(pooled_t(Z, y), expected, rtol=1e-10)

    def test_pooled_t_order_equals_pearson_and_small_c_weight(self):
        Z, y = toy_counts(np.random.default_rng(21), n_columns=20)
        dense = Z.toarray()
        pearson = np.abs([np.corrcoef(dense[:, k], y)[0, 1] for k in range(dense.shape[1])])
        order = pooled_t_order(Z, y, dense.shape[1])
        np.testing.assert_array_equal(order, np.argsort(-pearson))
        model = new_model(1e-6).set_params(logisticregression__tol=1e-14, logisticregression__max_iter=100000)
        weight = np.abs(model.fit(Z, y)[-1].coef_[0])
        np.testing.assert_array_equal(order, np.argsort(-weight))

    def test_mrmr_lazy_search_equals_brute_force(self):
        Z, y = toy_counts(np.random.default_rng(22), n_columns=16)
        dense = Z.toarray()
        Z = sparse.csc_matrix(np.column_stack((dense, dense[:, 3], dense[:, 3] + (dense[:, 3] > 0) * .05)))  # copies
        ranked = pooled_ranks(Z, 1)
        for redundancy in ("max", "mean"):
            expected = brute_mrmr(Z, y, 12, redundancy)
            for batch in (1, 2, 256):  # small batches force many lazy updates
                lazy = mrmr_order(ranked, y, 12, redundancy, block=3, batch=batch)
                np.testing.assert_array_equal(lazy, expected)

    def test_mrmr_max_never_picks_a_duplicate(self):
        Z, y = toy_counts(np.random.default_rng(23), n_columns=12)
        dense = Z.toarray()
        first = mrmr_order(pooled_ranks(Z, 1), y, 1)[0]
        Z = sparse.csc_matrix(np.column_stack((dense, dense[:, first])))
        picked = mrmr_order(pooled_ranks(Z, 1), y, 10, "max")
        self.assertFalse({first, 12} <= set(picked))

    def test_l1_path_equals_direct_fits(self):
        X, y = l1_toy(np.random.default_rng(24), m=200)  # most columns never enter the working set
        order, length = l1_entry_order(X, y, n_c=20, ratio=10, tol=1e-8)
        weights = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        lambda_max = np.abs(X.T @ (weights * (y - .5))).max()
        entry_c, entry_size = np.full(X.shape[1], np.inf), np.zeros(X.shape[1])
        for C in np.logspace(0, 1, 20) / lambda_max:
            coef = LogisticRegression(l1_ratio=1., C=C, solver="liblinear", class_weight="balanced", tol=1e-8,
                                      max_iter=10000, random_state=0).fit(X, y).coef_[0]
            new = (coef != 0) & np.isinf(entry_c)
            entry_c[new], entry_size[new] = C, np.abs(coef[new])
        entered = np.flatnonzero(np.isfinite(entry_c))
        np.testing.assert_array_equal(order, entered[np.lexsort((entered, -entry_size[entered], entry_c[entered]))])
        self.assertEqual(length, len(entered))
        self.assertLess(length, X.shape[1])

    def test_l1_smallest_c_selects_the_first_column(self):
        X, y = l1_toy(np.random.default_rng(25))
        weights = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        lambda_max = np.abs(X.T @ (weights * (y - .5))).max()
        fit = lambda C: LogisticRegression(l1_ratio=1., C=C, solver="liblinear", class_weight="balanced", tol=1e-10,
                                           max_iter=10000, random_state=0).fit(X, y).coef_[0]
        self.assertEqual(np.count_nonzero(fit(.99 / lambda_max)), 0)
        self.assertGreater(np.count_nonzero(fit(1.05 / lambda_max)), 0)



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



class NestedPredictionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(50)
        n, m = 70, 40
        self.y = (np.arange(n) < 25).astype(int)  # imbalanced classes
        X = rng.lognormal(size=(n, m)) * (rng.random((n, m)) < .6) + .8 * self.y[:, None] * (np.arange(m) < 5)
        X[:, 7] = 0  # a constant column
        self.Z = sparse.csr_matrix(X)
        self.train, self.test = np.arange(10, n), np.arange(10)

    def test_dual_equals_liblinear(self):
        gram = scaled_gram(self.Z, self.train)
        for C in (1e-3, .1, 1., 10.):
            fitted = dual_logistic(gram[np.ix_(self.train, self.train)], self.y[self.train], C)
            dual = dual_predict(fitted, gram[np.ix_(self.test, self.train)])
            primal = new_model(C)
            primal.set_params(logisticregression__tol=1e-12, logisticregression__max_iter=100000)
            primal.fit(self.Z[self.train], self.y[self.train])
            np.testing.assert_allclose(dual, primal.predict_proba(self.Z[self.test])[:, 1], atol=1e-5)

    def test_best_setting_prefers_earliest_on_ties(self):
        self.assertEqual(best_setting({.1: .5, 1.: .4, 10.: .4}), 1.)
        self.assertEqual(best_setting({(1e-3, 2): .3, (1e-3, 5): .3}), (1e-3, 2))

    def test_whole_set_choice_by_brute_force(self):
        splits = [(np.arange(0, 60, 2), np.arange(1, 60, 2)), (np.arange(1, 60, 2), np.arange(0, 60, 2))]
        grid = (1e-3, 1.)
        result = nested_fold(self.Z, self.y, self.train, self.test, splits, workers=1, c_grid=grid, k_grid=(2, 5))
        losses = {}
        for C in grid:
            out = np.empty(len(self.train))
            for inner_train, inner_valid in splits:
                rows, valid = self.train[inner_train], self.train[inner_valid]
                model = new_model(C).set_params(logisticregression__tol=1e-12, logisticregression__max_iter=100000)
                model.fit(self.Z[rows], self.y[rows])  # inner model: the outer scaling is reused, so compare loosely
                out[inner_valid] = model.predict_proba(self.Z[valid])[:, 1]
            losses[C] = balanced_log_loss(self.y[self.train], out)
        self.assertEqual(result["whole set"]["C"], best_setting(losses))
        self.assertEqual(len(result["Top-K"]["probability"]), len(self.test))
        self.assertIn(result["Top-K"]["K"], (2, 5))

    def test_block_gram_equals_sparse_product(self):
        scaled = self.Z @ sparse.diags(1 / column_scale(self.Z[self.train]))
        expected = (scaled @ scaled.T).toarray() + 1
        np.testing.assert_allclose(scaled_gram(self.Z, self.train, block=7), expected, rtol=1e-10)

    def test_reused_basis_equals_fresh_fits(self):
        gram = scaled_gram(self.Z, self.train)[np.ix_(self.train, self.train)]
        basis = kernel_basis(gram)
        for C in (1e-3, 1.):
            reused = basis_logistic(basis, self.y[self.train], C)["coef"]
            np.testing.assert_allclose(reused, dual_logistic(gram, self.y[self.train], C)["coef"], rtol=1e-12)

    def test_top_k_kernel_equals_liblinear(self):
        order = np.array([3, 0, 9, 4, 12])
        rows = np.r_[self.train, self.test]
        kernels = top_k_kernels(self.Z[rows], order, column_scale(self.Z[self.train]), (2, 5, 50))
        self.assertEqual(sorted(kernels), [2, 5])  # K = 50 is capped at the ordering's length
        fit, valid = np.arange(len(self.train)), np.arange(len(self.train), len(rows))
        for k in (2, 5):
            dual = kernel_probabilities(kernels[k], self.y[rows], fit, valid, (1.,))[1.]
            primal = new_model(1.).set_params(logisticregression__tol=1e-12, logisticregression__max_iter=100000)
            primal.fit(self.Z[self.train][:, order[:k]], self.y[self.train])
            np.testing.assert_allclose(dual, primal.predict_proba(self.Z[self.test][:, order[:k]])[:, 1], atol=1e-5)

    def test_pipeline_choices_by_brute_force(self):
        splits = [(np.arange(0, 60, 2), np.arange(1, 60, 2)), (np.arange(1, 60, 2), np.arange(0, 60, 2))]
        c_grid, k_grid = (1e-3, 1.), (2, 5, 50)
        results, curve, path_length = nested_pipelines_fold(self.Z, self.y, self.train, self.test, splits, 1,
                                                            c_grid, k_grid)
        self.assertEqual(list(results), ["Whole set", *ORDERINGS])
        self.assertEqual(len(curve), len(ORDERINGS) * len(k_grid))
        self.assertGreater(path_length, 0)
        # Top-K Mann-Whitney: every setting refit from scratch on explicit columns
        scale = column_scale(self.Z[self.train])
        losses = {}
        for C in c_grid:
            for k in k_grid:
                out = np.empty(len(self.train))
                for inner_train, inner_valid in splits:
                    rows, valid = self.train[inner_train], self.train[inner_valid]
                    columns = mann_whitney_order(self.Z[rows], self.y[rows], 1, k)
                    scaled = (self.Z[:, columns] @ sparse.diags(1 / scale[columns])).toarray()
                    gram = scaled @ scaled.T + 1
                    fitted = dual_logistic(gram[np.ix_(rows, rows)], self.y[rows], C)
                    out[inner_valid] = dual_predict(fitted, gram[np.ix_(valid, rows)])
                losses[C, k] = balanced_log_loss(self.y[self.train], out)
        chosen = results["Top-K Mann-Whitney"]
        self.assertEqual((chosen["C"], chosen["K"]), best_setting(losses))
        self.assertAlmostEqual(chosen["inner_loss"], losses[best_setting(losses)], places=8)
        for result in results.values():
            self.assertEqual(len(result["probability"]), len(self.test))


def brute_t_statistic(d):
    """The paired |t| statistic: |mean| / (SD / sqrt(n))."""
    return abs(d.mean()) / (d.std(ddof=1) / np.sqrt(len(d)))


class WestfallYoungTests(unittest.TestCase):
    def test_single_test_equals_permutation_t_test(self):
        d = np.random.default_rng(30).normal(.4, 1, size=(12, 1))
        raw, adjusted = westfall_young(d)
        patterns = np.array(list(itertools.product((1, -1), repeat=12)))
        null = np.array([brute_t_statistic(signs * d[:, 0]) for signs in patterns])
        expected = np.mean(null >= brute_t_statistic(d[:, 0]) - 1e-9)
        self.assertAlmostEqual(raw[0], expected)
        self.assertAlmostEqual(adjusted[0], expected)

    def test_all_zero_differences_have_p_one(self):
        d = np.column_stack([np.zeros(8), np.arange(1., 9)])
        raw, adjusted = westfall_young(d)
        self.assertEqual((raw[0], adjusted[0]), (1, 1))
        self.assertAlmostEqual(raw[1], 2 / 2 ** 8)

    def test_step_down_matches_brute_force(self):
        rng = np.random.default_rng(31)
        shared = rng.normal(size=(10, 1))
        d = shared + rng.normal(size=(10, 3)) + np.array([.8, .3, 0])  # correlated tests
        raw, adjusted = westfall_young(d)
        self.assertTrue(np.all(adjusted >= raw - 1e-12))
        patterns = np.array(list(itertools.product((1, -1), repeat=10)))
        null = np.array([[brute_t_statistic(signs * d[:, j]) for j in range(3)] for signs in patterns])
        observed = np.array([brute_t_statistic(d[:, j]) for j in range(3)])
        order = np.argsort(-observed)
        expected, running = np.empty(3), 0.
        for position, test in enumerate(order):
            exceed = np.mean(null[:, order[position:]].max(axis=1) >= observed[test] - 1e-9)
            running = max(running, exceed)
            expected[test] = running
        np.testing.assert_allclose(adjusted, expected)
        np.testing.assert_allclose(raw, np.mean(null >= observed - 1e-9, axis=0))


def brute_balanced_information(x, y, threshold):
    """Jensen-Shannon divergence of the zero / low / high bin frequencies of cases and controls, from counts."""
    bins = np.where(x == 0, 0, np.where(x <= threshold, 1, 2))
    p = np.bincount(bins[y == 1], minlength=3) / np.sum(y == 1)
    q = np.bincount(bins[y == 0], minlength=3) / np.sum(y == 0)
    m = (p + q) / 2
    kl = lambda a: sum(a_i * np.log(a_i / m_i) for a_i, m_i in zip(a, m) if a_i > 0)
    return (kl(p) + kl(q)) / 2


class HeldOutTopKTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(40)
        values = rng.exponential(size=(9, 5)) * (rng.random((9, 5)) < .6)
        values[:, 3] = np.round(2 * values[:, 3])  # ties among the non-zero values
        values[[0, 4], 2] = 0
        self.values = np.column_stack((values, np.zeros(9)))  # last column constant
        self.Z = sparse.csc_matrix(self.values)
        self.y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0])
        self.thresholds = np.array([.3, .8, 1., 1., .5, .5])  # as if from other (training) rows

    def test_auroc_and_correlation_match_sklearn_and_numpy(self):
        values = column_metrics(self.Z, self.y, self.thresholds, workers=1)
        for k in range(5):
            self.assertAlmostEqual(values["auroc"][0, k], roc_auc_score(self.y, self.values[:, k]) - .5)
            self.assertAlmostEqual(values["correlation"][0, k], np.corrcoef(self.values[:, k], self.y)[0, 1])
        for name in ("auroc", "correlation", "information", "information_plugin"):
            self.assertAlmostEqual(values[name][0, -1], 0.)

    def test_information_matches_counted_bins(self):
        plugin = column_metrics(self.Z, self.y, self.thresholds, workers=1)["information_plugin"][0]
        expected = [brute_balanced_information(self.values[:, k], self.y, self.thresholds[k]) for k in range(6)]
        np.testing.assert_allclose(plugin, expected, atol=1e-12)

    def test_batch_rows_equal_single_rows(self):
        Y = np.vstack((self.y, self.y[::-1]))
        batch = column_metrics(self.Z, Y, self.thresholds, workers=1)
        for row in range(2):
            single = column_metrics(self.Z, Y[row], self.thresholds, workers=1)
            for name in batch:
                np.testing.assert_allclose(batch[name][row], single[name][0])

    def test_null_means_are_exactly_zero(self):
        # Mean over all 126 label vectors with 4 cases: 0 for the two signed metrics and the centred information
        Y = np.array([np.isin(np.arange(9), cases) for cases in itertools.combinations(range(9), 4)], dtype=float)
        values = column_metrics(self.Z, Y, self.thresholds, workers=1)
        for name in ("auroc", "correlation", "information"):
            np.testing.assert_allclose(values[name].mean(axis=0), 0, atol=1e-12)
        self.assertGreater(values["information_plugin"].mean(axis=0)[:5].min(), 0)
        np.testing.assert_allclose(expected_bin_information(9, 4)[[0, 9]], 0, atol=1e-15)

    def test_nonzero_median_and_default_bins(self):
        medians = nonzero_median(self.Z)
        for k in range(5):
            self.assertAlmostEqual(medians[k], np.median(self.values[self.values[:, k] > 0, k]))
        self.assertEqual(medians[-1], 0)
        for default, given in zip(value_bins(self.Z), value_bins(self.Z, medians)):
            np.testing.assert_array_equal(default.toarray() if sparse.issparse(default) else default,
                                          given.toarray() if sparse.issparse(given) else given)

    def test_top_k_by_brute_force(self):
        train = np.array([.2, -.5, .5, 0., -.1, .3, -.3])
        test = np.array([.1, -.2, .4, .3, .2, -.1, .05])
        ks = (1, 2, 3, 5, 100)
        for signed in (True, False):
            strength = np.abs(train) if signed else train
            order = sorted(range(len(train)), key=lambda k: (-strength[k], k))
            np.testing.assert_array_equal(top_k_order(train, 100, signed), order)
            k_used, train_mean, test_mean = top_k_means(train[order], test[order], ks, signed)
            for position, k in enumerate(ks):
                chosen = order[:min(k, len(train))]
                sign = np.sign(train[chosen]) if signed else 1.
                self.assertEqual(k_used[position], min(k, len(train)))
                self.assertAlmostEqual(train_mean[position], np.mean(sign * train[chosen]))
                self.assertAlmostEqual(test_mean[position], np.mean(sign * test[chosen]))


if __name__ == "__main__":
    unittest.main()
