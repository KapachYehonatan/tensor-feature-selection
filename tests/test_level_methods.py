"""E26: the planted lists at two strengths, the saved lists, and the decision rule."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy import sparse, stats

from experiments import level_methods, level_summary
from experiments.level_errors import SHARED, design_b, planted_species
from experiments.level_methods import (CANDIDATES, CELLS, CONFIRM_PLANTED, CONFIRM_REAL, CONFIRMATION, DEVELOPMENT, FILTER, NOTHING, PLANTED,
                                       POSITIONS, REAL, SCORE_EDGES, STRENGTHS, TREE, build_task, candidate_lists, cells_of, eligible_species,
                                       load_list, null_distributions, planted_factor_task, species_factor_task)
from methods.correction import two_tree_reports
from methods.statistical_tests import beyond_shift, factor_loadings, mann_whitney_exact, species_shifts


def small_cohort(rng, n=60, n_species=22, genes=30):
    """A small cohort in SHARED: species of 30 genes, each with one module of 10 genes that share their presence."""
    d = n_species * genes
    species = np.repeat(np.arange(n_species), genes)
    present = np.repeat(rng.random((n, n_species)) < .6, genes, axis=1)
    module = np.arange(d) % genes < 10
    values = np.exp(rng.normal(size=(n, d))) * present * (rng.random((n, d)) < np.where(module, 1, .8))
    Y = np.stack([rng.permutation(np.arange(n) < n // 2).astype(int) for _ in range(3)])
    X = sparse.csc_matrix(values)
    modules = np.where(module, species, n_species + np.arange(d))
    levels = {"gene": np.arange(d), "r = 0.7": np.unique(modules, return_inverse=True)[1], "species": species}
    SHARED.clear()
    SHARED.update(dataset="JoS_2022", position=0, X=X, Y=Y, P=mann_whitney_exact(X, workers=1)(np.vstack([Y[0], Y])), species=species,
                  species_sizes=np.bincount(species), levels={"main": levels}, held=np.ones(d, dtype=bool), sal=species.copy(), random=species.copy())
    return values


class PlantedListTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(261)
        # Species of 30 genes and modules of 10 are eligible in the small cohort
        for name, value in (("SPECIES_SIZE", (20, 40)), ("MIN_MODULE", 5)):
            for module in ("experiments.level_errors", "experiments.level_methods"):
                patch = mock.patch(f"{module}.{name}", value)
                patch.start()
                self.addCleanup(patch.stop)
        self.addCleanup(SHARED.clear)

    def test_both_strengths_plant_the_same_genes_and_the_strong_one_is_larger(self):
        small_cohort(self.rng)
        self.assertEqual(eligible_species(), 22)
        for kind in ("whole species", "module", "scattered"):
            weak, strong = [[design_b(kind, k, *level_methods.STRENGTHS[s], refit=False) for k in range(3)] for s in ("moderate", "strong")]
            for a, b in zip(weak, strong):
                np.testing.assert_array_equal(a[1], b[1])
                np.testing.assert_array_equal(a[0][~a[1]], b[0][~b[1]])  # genes without a signal are untouched
            self.assertGreater(np.mean([b[-1]["auroc_deviation"] for b in strong]), np.mean([a[-1]["auroc_deviation"] for a in weak]))

    def test_a_saved_list_equals_the_list_it_was_built_from(self):
        small_cohort(self.rng)
        with TemporaryDirectory() as folder, mock.patch.object(level_methods, "LISTS", Path(folder)):
            (Path(folder) / "JoS_2022").mkdir()
            for cell, (kind, strength) in PLANTED.items():
                build_task((cell, 1))
                p, associated, truth, hit, sal, random_clusters = load_list(cell, 1, clusters=True)
                expected = design_b(kind, 1, *level_methods.STRENGTHS[strength])
                np.testing.assert_array_equal(p, expected[0])
                for mask in (associated, truth, hit):
                    np.testing.assert_array_equal(mask, expected[1])
                for labels, original in ((sal, expected[2]), (random_clusters, expected[3])):  # the same partition
                    pairs = np.unique(np.column_stack([labels, original]), axis=0)
                    self.assertEqual(len(pairs), len(np.unique(labels)))
                    self.assertEqual(len(pairs), len(np.unique(original)))
                    self.assertEqual(labels.max() + 1, len(np.unique(labels)))

    def test_nothing_planted_is_the_shuffle_itself(self):
        small_cohort(self.rng)
        p, associated, *_ = load_list(NOTHING, 2, clusters=False)
        np.testing.assert_array_equal(p, SHARED["P"][3])
        self.assertFalse(associated.any())


class CandidateInputTests(unittest.TestCase):
    """What the new methods get beyond p-values and clusters."""

    def setUp(self):
        self.rng = np.random.default_rng(264)
        for name, value in (("SPECIES_SIZE", (20, 40)), ("MIN_MODULE", 5)):
            patch = mock.patch(f"experiments.level_errors.{name}", value)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(SHARED.clear)
        self.values = small_cohort(self.rng)
        species = SHARED["species"]
        SHARED.update(labels=np.vstack([SHARED["Y"][0], SHARED["Y"]]), by_species=np.argsort(species, kind="stable"),
                      starts=np.r_[0, np.cumsum(np.bincount(species))], loadings=np.empty(len(species), np.float32),
                      signs=np.empty((4, len(species)), np.int8), kept=np.zeros(22, dtype=bool))
        for name in range(22):
            genes, loadings, signs = species_factor_task(name)
            SHARED["loadings"][genes], SHARED["signs"][:, genes] = loadings, signs

    def test_signs_are_the_direction_of_the_mann_whitney_test(self):
        for row, y in enumerate(SHARED["labels"]):
            for gene in range(0, 660, 37):
                cases, controls = self.values[y == 1, gene], self.values[y == 0, gene]
                auroc = np.mean((cases[:, None] > controls) + .5 * (cases[:, None] == controls))
                if abs(auroc - .5) > 1e-9:
                    self.assertEqual(SHARED["signs"][row, gene], np.sign(auroc - .5))
                else:  # no direction: p = 1, so the score is 0 whatever the sign
                    self.assertAlmostEqual(mann_whitney_exact(SHARED["X"][:, [gene]], workers=1)(y[None])[0, 0], 1)

    def test_planted_loadings_and_signs_come_from_the_planted_abundances(self):
        with TemporaryDirectory() as folder, mock.patch.object(level_methods, "FACTORS", Path(folder)):
            (Path(folder) / "JoS_2022").mkdir()
            planted_factor_task(("module, strong", 2))
            with np.load(level_methods.factor_file("JoS_2022", "module, strong", 2)) as saved:
                genes, loadings, signs = saved["genes"], saved["loadings"], saved["signs"]
        y, checked = SHARED["Y"][2], 0
        for members, values, columns, direction in planted_species("module", 2, *STRENGTHS["strong"]):
            where = np.searchsorted(np.sort(genes), members)
            order = np.argsort(genes)[where]
            np.testing.assert_allclose(loadings[order], factor_loadings(values)[0], rtol=1e-6)
            difference = values[y == 1][:, columns].mean(axis=0) - values[y == 0][:, columns].mean(axis=0)
            checked += np.mean(signs[order][columns] == np.sign(difference))
        self.assertGreater(checked / 20, .9)  # a strong signal: the sign of the rank sum is that of the mean difference
        untouched = np.setdiff1d(np.arange(660), genes)
        self.assertEqual(len(untouched), 2 * 30)  # 20 of the 22 species are planted

    def test_scores_and_null_distributions_leave_out_the_shuffle_of_the_list(self):
        with mock.patch.object(level_methods, "N_LISTS", 3), mock.patch.object(level_methods, "in_parallel", lambda task, tasks, *_, **__: [task(k) for k in tasks]):
            null_distributions(1, "")
        k, S = 1, SHARED
        # The scores by hand, one species at a time (scipy's normal quantile)
        z = -S["signs"][1 + k] * stats.norm.ppf(S["P"][1 + k] / 2)
        scores = np.empty(660)
        for i in range(22):
            genes = np.flatnonzero(S["species"] == i)
            b = S["loadings"][genes].astype(float)
            scores[genes] = beyond_shift(z[genes], b, species_shifts(z[genes], b, np.array([0, 30]))[0])
        bins = S["null_bins"][k]
        np.testing.assert_array_equal(bins, np.floor(scores / SCORE_EDGES[1]).astype(int))
        # The null distributions that reach the methods hold the other two shuffles only
        with mock.patch.object(level_methods, "N_LISTS", 3), mock.patch.object(level_methods, "two_question_tree") as tree, \
                mock.patch.object(level_methods, "filter_and_narrow") as narrow, mock.patch.object(level_methods, "two_trees") as trees:
            candidate_lists(NOTHING, k, S["P"][1 + k], S["sal"], CANDIDATES)
        adjusted, (shuffle, chance_p, _), n_shuffles = tree.call_args[0][1], *tree.call_args[0][4:6]
        others = S["null_bins"][[0, 2]]
        np.testing.assert_allclose(adjusted, [(1 + np.sum(others >= b)) / (1 + others.size) for b in bins])
        np.testing.assert_array_equal(adjusted, narrow.call_args[0][1])
        chance = S["chance"]
        np.testing.assert_allclose(np.sort(chance_p), np.sort(chance[chance[:, 0] != k, 1]))
        self.assertEqual(n_shuffles, 2)
        self.assertLessEqual(set(shuffle), {0, 1})
        # Candidate 3: p-values within the species, and what both trees report in the other two shuffles
        adjusted, tree_chance = trees.call_args[0][1], trees.call_args[0][4]
        in_species = [(1 + np.sum(others[:, S["species"] == i] >= b)) / (1 + 2 * np.sum(S["species"] == i)) for i, b in zip(S["species"], bins)]
        np.testing.assert_allclose(adjusted, in_species)
        for row, shuffle in enumerate((0, 2)):
            rest = S["null_bins"][np.arange(3) != shuffle]
            null_p = np.array([(1 + np.sum(rest[:, S["species"] == i] >= b)) / (1 + 2 * np.sum(S["species"] == i)) for i, b in zip(S["species"], S["null_bins"][shuffle])])
            for column, (_, reported) in enumerate(two_tree_reports(S["P"][1 + shuffle], null_p, S["species"], S["sal"])):
                np.testing.assert_array_equal(tree_chance[column][row], reported)


class CohortTests(unittest.TestCase):
    def test_development_and_confirmation_do_not_overlap_and_keep_e25_seeds(self):
        self.assertEqual((len(DEVELOPMENT), len(CONFIRM_PLANTED), len(CONFIRM_REAL)), (5, 11, 2))
        self.assertEqual(len(set(POSITIONS)), 18)
        self.assertEqual(POSITIONS[:5], DEVELOPMENT)
        self.assertNotIn("JieZ_2017", POSITIONS)
        self.assertEqual(cells_of(DEVELOPMENT[0]), CELLS)
        self.assertEqual({len(cells_of(name)) for name in CONFIRM_PLANTED}, {7})
        self.assertEqual({cells_of(name) for name in CONFIRM_REAL}, {(REAL,)})
        self.assertFalse(set(DEVELOPMENT) & set(CONFIRMATION))


class DecisionTests(unittest.TestCase):
    """The rule of docs/goal_signal_level_error.md, on made-up scores."""

    def scores(self, fdp=.05, gain=1.2, cohorts=10, cells=(*PLANTED, NOTHING)):
        """Rows of two lists per cohort, cell and method: the new method finds gain times the recall of both baselines."""
        errors, power = [], []
        for c in range(cohorts):
            for cell in cells:
                for index in range(2):
                    for method, factor in (("new", gain), (TREE, 1.), (FILTER, 1.)):
                        key = dict(dataset=f"cohort {c}", cell=cell, list=index, method=method)
                        # The two lists differ, but their mean is fdp and the wanted recall
                        errors += [dict(key, level=level, fdp=fdp + (.01 if index else -.01)) for level in level_summary.LEVELS]
                        power.append(dict(key, recall=factor * (.2 + .01 * c) + (.02 if index else -.02)))
        return pd.DataFrame(errors), pd.DataFrame(power)

    def verdict(self, errors, power, tested=True):
        recall = level_summary.cohort_values(power[power.cell.ne(NOTHING)], "recall", ["cell", "method"])
        return level_summary.decision(level_summary.error_summary(errors), recall, "new", list(PLANTED), tested)

    def test_a_valid_and_better_method_passes(self):
        result = self.verdict(*self.scores())
        self.assertTrue(result["passes"])
        self.assertAlmostEqual(result["ratio_tree"], 1.2)
        self.assertAlmostEqual(result["lowest_cell_ratio_filter"], 1.2)
        self.assertAlmostEqual(result["p_tree"], 2 / 2 ** 10)  # all ten differences have one sign

    def test_each_condition_alone_makes_it_fail(self):
        errors, power = self.scores()
        one = errors.method.eq("new") & errors.cell.eq(NOTHING) & errors.level.eq("r = 0.7")
        self.assertFalse(self.verdict(errors.assign(fdp=errors.fdp.where(~one, .101)), power)["passes"])  # one level of one cell
        self.assertFalse(self.verdict(*self.scores(gain=1.09))["passes"])  # significant, but the gain is too small
        cell = power.method.eq("new") & power.cell.eq("scattered, strong")
        self.assertFalse(self.verdict(errors, power.assign(recall=power.recall.where(~cell, .7 * power.recall)))["passes"])  # one cell lost
        few = self.scores(cohorts=5)
        self.assertFalse(self.verdict(*few)["passes"])  # five cohorts cannot reach p < 0.05
        self.assertTrue(self.verdict(*few, tested=False)["passes"])

    def test_cohorts_of_one_study_count_once(self):
        rows = pd.DataFrame(dict(dataset=["MetaCardis_2020_a"] * 2 + ["MetaCardis_2020_a_IHD", "QinJ_2012"], method="new", recall=[0., .2, .3, .8]))
        values = level_summary.cohort_values(rows, "recall", ["method"])
        np.testing.assert_allclose(values.to_numpy(), [[.2, .8]])  # (0.1 + 0.3) / 2, and QinJ_2012

    def test_the_repairs_are_compared_with_every_sign_pattern(self):
        rng = np.random.default_rng(3)
        columns = pd.MultiIndex.from_product([list(PLANTED), [TREE, FILTER]], names=["cell", "method"])
        recall = pd.DataFrame(rng.random((len(columns), 6)) + .3 * (columns.get_level_values("method") == TREE)[:, None], index=columns)
        table = level_summary.compare_repairs(recall).set_index("cell")
        per_method = {method: recall.xs(method, level="method") for method in (TREE, FILTER)}
        difference = (per_method[TREE] - per_method[FILTER]).mean().to_numpy()  # in B, one value per cohort
        flipped = [abs(np.dot(signs, difference)) for signs in product((1, -1), repeat=6)]
        self.assertAlmostEqual(table.p["B"], np.mean(np.array(flipped) >= abs(difference.sum()) - 1e-12))
        self.assertAlmostEqual(table.ratio["B"], per_method[TREE].to_numpy().mean() / per_method[FILTER].to_numpy().mean())
        self.assertEqual(table.tree_higher["B"], np.sum(difference > 0))
        cell = "module, strong"
        self.assertAlmostEqual(table.ratio[cell], per_method[TREE].loc[cell].mean() / per_method[FILTER].loc[cell].mean())

    def test_the_reading_rule_of_the_baselines_allows_two_standard_errors(self):
        rows = pd.DataFrame(dict(dataset=[f"c{k}" for k in range(4)], cell=NOTHING, method=TREE, level="gene", fdp=[.08, .10, .12, .14]))
        table = level_summary.error_summary(rows).iloc[0]
        se = np.std([.08, .10, .12, .14], ddof=1) / 2
        self.assertAlmostEqual(table.se, se)
        self.assertEqual((table.valid, table.holds), (False, .11 <= .10 + 2 * se))


if __name__ == "__main__":
    unittest.main()
