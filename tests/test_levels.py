"""E25: error, redundancy and power at several levels, the estimators of the false units, the reference units, the
planted signal, and the baselines without clustering (p-filter, BH inside groups, BH with a minimum share)."""
from itertools import product
from math import comb
import unittest

import numpy as np
from scipy.stats import spearmanr

from evaluation.levels import (gene_recall, held_out_units_estimate, level_scores, mayu_estimate, mayu_false_units,
                               recall_per_unit, strict_fdp, units_hit)
from experiments import level_errors
from experiments.level_definitions import baseline_lists
from experiments.level_errors import KINDS, implant, planted_genes
from experiments.reference_units import correlation_units
from methods.correction import bh, bh_min_share, bh_within, p_filter


def simes_brute(p):
    """Simes p-value of one group by its definition."""
    return min(1, min(len(p) * value / (rank + 1) for rank, value in enumerate(np.sort(p))))


class LevelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(251)

    def random_list(self, n=30, n_units=7):
        """A random list, truth and partition in which every unit has a gene."""
        units = np.r_[np.arange(n_units), self.rng.integers(0, n_units, n - n_units)]
        return self.rng.random(n) < .4, self.rng.random(n) < .2, units

    def test_level_scores_match_brute_force_and_the_link(self):
        for _ in range(200):
            found, associated, units = self.random_list()
            scores = level_scores(found, associated, units)
            groups = [np.flatnonzero(units == u) for u in range(units.max() + 1)]
            reported = [g for g in groups if found[g].any()]
            false = [g for g in reported if not associated[g].any()]
            self.assertEqual((scores["R"], scores["V"]), (len(reported), len(false)))
            self.assertAlmostEqual(scores["fdp"], len(false) / max(1, len(reported)))
            self.assertEqual(scores["genes_in_false"], sum(found[g].sum() for g in false))
            strict = [g for g in reported if not (found & associated)[g].any()]
            self.assertAlmostEqual(strict_fdp(found, associated, units), len(strict) / max(1, len(reported)))
            self.assertGreaterEqual(strict_fdp(found, associated, units), scores["fdp"])
            if false:  # FDP_s = (V / |R|) x redundancy of the list / redundancy of its false part
                n, V = found.sum(), scores["genes_in_false"]
                self.assertAlmostEqual(scores["fdp"], V / n * scores["redundancy"] / (V / scores["V"]))

    def test_recalls_by_hand(self):
        found = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
        associated = np.array([1, 1, 1, 0, 0, 1], dtype=bool)
        units = np.array([0, 0, 0, 1, 1, 2])
        self.assertAlmostEqual(gene_recall(found, associated), 2 / 4)
        self.assertAlmostEqual(recall_per_unit(found, associated, units), (2 / 3 + 0) / 2)
        self.assertTrue(np.isnan(gene_recall(found, np.zeros(6, dtype=bool))))

    def test_mayu_matches_the_urn_and_the_published_example(self):
        # The urn of Reiter et al. 2009, Fig. 2b: 19 proteins, 11 target and 7 decoy identifications; 5 are drawn as false
        k = range(8)
        weights = [comb(19 - (11 - i), i) * comb(11 - i, 7 - i) / comb(19, 7) for i in k]
        by_hand = sum(i * weight for i, weight in zip(k, weights)) / sum(weights)
        self.assertAlmostEqual(mayu_false_units(11, 7, 19), by_hand)
        self.assertLess(abs(by_hand - 5), 1)
        self.assertEqual(mayu_false_units(10, 0, 50), 0)

    def test_mayu_matches_simulation_of_its_own_model(self):
        # 100 units, 30 true and always reported, chance hits uniform over the units
        errors = []
        for _ in range(400):
            hit = np.zeros(100, dtype=bool)
            hit[self.rng.choice(100, 25, replace=False)] = True
            reported = hit | (np.arange(100) < 30)
            errors.append(mayu_estimate(reported, hit[None], np.ones(100), 1) - hit[30:].sum())
        self.assertLess(abs(np.mean(errors)), .5)

    def test_held_out_units_estimate_is_unbiased_for_null_units_and_high_with_missed_signals(self):
        chance = np.array([.02, .1, .3, .6] * 25)
        n_true = 20  # associated units, reported with probability 1 or 0.5
        for power, low, high in ((1., -.35, .35), (.5, 0, 6)):
            errors = []
            for _ in range(3000):
                probability = np.r_[np.full(n_true, power), chance[n_true:]]
                reported = self.rng.random(100) < probability
                hits = self.rng.random((60, 100)) < chance
                errors.append(held_out_units_estimate(reported, hits) - reported[n_true:].sum())
            self.assertTrue(low <= np.mean(errors) <= high, (power, np.mean(errors)))

    def test_units_hit(self):
        np.testing.assert_array_equal(units_hit(np.array([1, 0, 0, 1], bool), np.array([0, 1, 2, 2])), [1, 0, 1])

    def test_reference_units_are_nested_and_every_pair_reaches_r(self):
        base = self.rng.normal(size=(50, 5))
        values = np.maximum(base[:, self.rng.integers(0, 5, 40)] + self.rng.normal(size=(50, 40))
                            * self.rng.uniform(.1, 1, 40), 0)
        labels, rho = correlation_units(values, (.9, .7, .5), ("complete",))[:, 0], spearmanr(values).statistic
        for column, r in enumerate((.9, .7, .5)):
            same = labels[:, [column]] == labels[:, column]
            self.assertGreaterEqual(rho[same].min(), r - 1e-4)
            if column:
                finer = labels[:, [column - 1]] == labels[:, column - 1]
                self.assertTrue(np.all(same[finer]))


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(253)

    def test_implant_one_gene_follows_the_published_rule(self):
        values = np.where(self.rng.random(60) < .5, 0, self.rng.random(60) + 1)[:, None]
        up = np.arange(60) < 30
        planted = implant(values, up, self.rng, scale=2., shift=.2)
        moved = round(.2 * np.count_nonzero(values[~up]))
        self.assertEqual(np.count_nonzero(planted[up]), np.count_nonzero(values[up]) + moved)
        self.assertEqual(np.count_nonzero(planted[~up]), np.count_nonzero(values[~up]) - moved)
        unscaled = np.where(up[:, None], planted / 2, planted)
        np.testing.assert_allclose(np.sort(unscaled, axis=0), np.sort(values, axis=0))  # the same values, exchanged

    def test_implant_moves_a_block_as_one(self):
        block = np.where(self.rng.random((40, 1)) < .5, 0, self.rng.random((40, 6)) + 1)
        up = np.arange(40) % 2 == 0
        planted = implant(block, up, self.rng, scale=1., shift=.3)
        rows = {tuple(row) for row in block}
        self.assertTrue(all(tuple(row) in rows for row in planted))  # whole samples are exchanged
        np.testing.assert_array_equal(implant(block, up, self.rng, scale=1., shift=0), block)
        self.assertFalse(np.shares_memory(planted, block))

    def test_planted_genes_have_the_right_kind(self):
        species = np.repeat(np.arange(30), 600)
        modules = np.arange(len(species)) // 25
        for kind in KINDS:
            signals = planted_genes(kind, species, modules, self.rng)
            self.assertEqual(len({species[genes[0]] for genes in signals}), 20)
            for genes in signals:
                self.assertEqual(len(np.unique(species[genes])), 1)
                self.assertEqual(len(np.unique(genes)), 600 if kind == "whole species" else 25)
                if kind == "module":
                    self.assertEqual(len(np.unique(modules[genes])), 1)

    def test_single_method_equals_its_baseline_list(self):
        species = np.repeat(np.arange(12), 50)
        sal = np.arange(600) // 5
        levels = {"gene": np.arange(600), "r": np.arange(600) // 10, "species": species}
        for _ in range(20):
            p = self.rng.random(600) ** np.where(species < 4, 4, 1)
            lists = baseline_lists(p, species, sal, self.rng.permutation(5).repeat(1)[np.arange(600) % 5] + 5 * (np.arange(600) // 50), levels)
            level_errors.SHARED["species_sizes"] = np.bincount(species)
            for method in level_errors.ESTIMATED:
                np.testing.assert_array_equal(level_errors.single_method(method, p, species, sal, levels), lists[method])


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(252)

    def test_bh_within_and_min_share_match_brute_force(self):
        for _ in range(100):
            groups = np.r_[np.arange(4), self.rng.integers(0, 4, 26)]
            p = self.rng.random(30) ** self.rng.choice([1, 4], 30)
            expected = np.zeros(30, dtype=bool)
            for g in range(4):
                expected[groups == g] = bh(p[groups == g], alpha=.1)
            np.testing.assert_array_equal(bh_within(p, groups), expected)
            found = bh(p, alpha=.1)
            kept = [found[groups == g].mean() >= .3 for g in range(4)]
            np.testing.assert_array_equal(bh_min_share(p, groups, .3), found & np.array(kept)[groups])

    def test_p_filter_matches_the_largest_feasible_thresholds(self):
        n_found = 0
        for _ in range(150):
            n, alpha = 9, .3
            layers = [np.arange(n), np.repeat(np.arange(4), [3, 3, 2, 1]), np.repeat(np.arange(2), [5, 4])]
            p = self.rng.random(n) ** self.rng.choice([1, 5], n)
            P = [np.array([simes_brute(p[g == u]) for u in range(g.max() + 1)]) for g in layers]
            # Every feasible threshold vector on the grid alpha k / G; the feasible set has a largest element (Theorem 3)
            best = None
            for ks in product(*[range(len(P_m) + 1) for P_m in P]):
                t = [alpha * k / len(P_m) for k, P_m in zip(ks, P)]
                found = np.all([(P_m <= t_m)[g] for P_m, t_m, g in zip(P, t, layers)], axis=0)
                if all(len(P_m) * t_m <= alpha * max(1, len(np.unique(g[found]))) + 1e-12 for P_m, t_m, g in zip(P, t, layers)):
                    best = found if best is None else best | found
            np.testing.assert_array_equal(p_filter(p, layers, alpha), best)
            n_found += best.any()
        self.assertGreater(n_found, 20)

    def test_p_filter_special_cases(self):
        for _ in range(50):
            p = self.rng.random(40) ** 3
            genes = np.arange(40)
            np.testing.assert_array_equal(p_filter(p, [genes]), bh(p, alpha=.1))  # single genes only: BH
            within = p_filter(p, [genes, np.repeat(np.arange(8), 5)])
            self.assertFalse(np.any(within & ~bh(p, alpha=.1)))  # more layers never add genes


if __name__ == "__main__":
    unittest.main()
