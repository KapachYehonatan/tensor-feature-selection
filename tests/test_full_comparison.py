"""E27: genome positions, unit counts of nested lists, planted data sets, saved lists and redundancy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from datasets.annotations import gene_positions
from evaluation.levels import level_scores, nested_counts, rsp, strict_fdp, units_with
from evaluation.selection import list_correlations
from experiments import full_comparison as fc, full_comparison_data as fd, full_comparison_summary as summary, level_methods
from experiments.level_definitions import baseline_lists
from experiments.level_errors import SHARED, design_b
from experiments.level_methods import PLANTED, STRENGTHS
from tests.test_level_methods import small_cohort


def partition(units):
    """A partition in the form of evaluation/levels.py."""
    return np.arange(len(units)), units, units.max() + 1


class PositionTests(unittest.TestCase):
    def test_positions_follow_the_running_numbers_of_each_genome(self):
        headers = ["1__A__AB_00005", "1__B__AB_00010", "1__C__AB_00020", "1__D__XY12_0007", "1__E__XY12_0008", "1__F__dnaA", "1__A__AB_00100"]
        with TemporaryDirectory() as folder:
            with gzip.open(Path(folder) / "g__X.s__X_y.centroids.v201901_v31.ffn.gz", "wt") as handle:
                for header in headers:
                    handle.write(f">{header}|k__Bacteria|UniRef90_{header.split('__')[1]}|UniRef50_Z|99\nACGT\n")
            positions = gene_positions("g__X.s__X_y", folder)
            self.assertEqual(gene_positions("g__no.s__file", folder), {})
        # Steps of 5 (AB) and 1 (XY12); A keeps its first position; F has no locus tag
        self.assertEqual(positions, {"UniRef90_A": ("AB_", 1), "UniRef90_B": ("AB_", 2), "UniRef90_C": ("AB_", 4),
                                     "UniRef90_D": ("XY12_", 7), "UniRef90_E": ("XY12_", 8)})

    def test_a_gene_without_a_unit_gets_its_own(self):
        units = fc.own_units(np.array([0, 3, 0, 0, 3]), np.array([True, True, True, False, False]))
        self.assertEqual(units[0], units[2])
        self.assertEqual(len(np.unique(units)), 4)
        self.assertEqual(units.max(), 3)


class CountTests(unittest.TestCase):
    def test_worked_example_of_the_plan(self):
        genes = lambda numbers: np.isin(np.arange(1, 13), numbers)
        truth, found = genes([1, 2, 3, 4, 8]), genes([1, 2, 3, 5, 6, 9, 11])
        first = np.where(found, 0, fc.NOWHERE).astype(np.uint8)
        expected = {"gene": (7, 4, 3, 5), "block": (4, 2, 1, 2), "species": (2, 1, 1, 1)}
        for name, units in dict(gene=np.arange(12), block=np.repeat([0, 1, 2, 3], [4, 3, 3, 2]), species=np.repeat([0, 1], [10, 2])).items():
            true_units = units_with(truth, partition(units))
            R, V, F = nested_counts(first, truth, true_units, partition(units), 1)
            self.assertEqual((R[0], V[0], F[0], true_units.sum()), expected[name])

    def test_nested_counts_equal_a_loop_over_the_lists(self):
        rng = np.random.default_rng(271)
        for _ in range(20):
            n = 60
            first = rng.choice([0, 1, 2, fc.NOWHERE], n, p=[.1, .1, .2, .6]).astype(np.uint8)
            truth = rng.random(n) < .3
            # Overlapping units: every gene in one to three of 15 units
            pairs = np.unique([(g, u) for g in range(n) for u in rng.choice(15, rng.integers(1, 4), replace=False)], axis=0)
            level = pairs[:, 0], pairs[:, 1], 15
            true_units = units_with(truth, level)
            R, V, F = nested_counts(first, truth, true_units, level, 3)
            of = lambda genes: {u for g, u in pairs if genes[g]}
            self.assertEqual(true_units.sum(), len(of(truth)))
            for q in range(3):
                found = first <= q
                self.assertEqual((R[q], V[q], F[q]), (len(of(found)), len(of(found) - of(truth)), len(of(found & truth))))
            # In a partition: the scores of E25
            units = np.unique(rng.integers(0, 12, n), return_inverse=True)[1]
            R, V, F = nested_counts(first, truth, units_with(truth, partition(units)), partition(units), 3)
            for q in range(3):
                scores = level_scores(first <= q, truth, units)
                self.assertEqual((R[q], V[q]), (scores["R"], scores["V"]))
                self.assertAlmostEqual(1 - F[q] / R[q] if R[q] else 0, strict_fdp(first <= q, truth, units))

    def test_counts_at_k_equal_a_loop_and_end_at_the_whole_list(self):
        rng = np.random.default_rng(273)
        for _ in range(20):
            n = 80
            p, truth, units = rng.random(n), rng.random(n) < .3, np.unique(rng.integers(0, 15, n), return_inverse=True)[1]
            genes = np.flatnonzero(rng.random(n) < rng.choice([0, .1, .6]))
            true_units = units_with(truth, partition(units))
            counts = fc.counts_at_k(genes, p, truth, units, true_units)
            best = list(dict.fromkeys(units[sorted(genes, key=lambda gene: p[gene])]))  # units in the order of their best gene
            found = set(units[[gene for gene in genes if truth[gene]]]) if len(genes) else set()
            for k, K in enumerate(fc.AT_KS):
                top = best[:K]
                self.assertEqual(tuple(counts[:, k]), (len(top), sum(not true_units[u] for u in top), len(found & set(top))))
            first = fc.first_per_gene(n, genes, 0)
            np.testing.assert_array_equal(counts[:, -1], np.array(nested_counts(first, truth, true_units, partition(units), 1)).ravel())

    def test_found_among_best_equals_a_loop(self):
        rng = np.random.default_rng(274)
        p, hit = rng.random(60), rng.random(60) < .3
        genes = np.flatnonzero(rng.random(60) < .5)
        ks = np.arange(1, len(genes) + 1)
        best = sorted(genes, key=lambda gene: p[gene])
        np.testing.assert_array_equal(fc.found_among_best(genes, p, hit, ks), [sum(hit[gene] for gene in best[:k]) for k in ks])

    def test_rsp_is_a_function_of_the_estimated_error(self):
        for real, shuffled in ((100, 3), (40, 40), (5, 0)):
            for beta in (.05, .1, 1):
                error = shuffled / real
                self.assertAlmostEqual(float(rsp(real, shuffled, beta)), (beta - error) / (beta + error))
        self.assertTrue(np.isnan(rsp(0, 0, .1)))
        self.assertEqual(rsp(0, 2, .1), -1)

    def test_random_lists_have_the_length_of_the_real_ones_at_every_q(self):
        first_q = np.array([0, 0, 1, 3, 3], dtype=np.uint8)
        nothing = np.zeros(20, dtype=bool)
        counts = fc.count_list(np.array([1, 4, 7, 9, 12]), first_q, nothing, {"gene": nothing}, {"gene": partition(np.arange(20))}, np.random.default_rng(1))
        for q in range(len(fc.QS)):
            self.assertEqual(counts[0, 0, q], np.sum(first_q <= q))
            self.assertEqual(counts[0, 3, q], np.sum(first_q <= q))


class ListTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(272)
        for name, value in (("SPECIES_SIZE", (20, 40)), ("MIN_MODULE", 5)):
            for module in ("experiments.level_errors", "experiments.level_methods"):
                patch = mock.patch(f"{module}.{name}", value)
                patch.start()
                self.addCleanup(patch.stop)
        self.addCleanup(SHARED.clear)

    def test_the_new_builder_gives_the_data_sets_of_e26(self):
        small_cohort(self.rng)
        with TemporaryDirectory() as folder, mock.patch.object(level_methods, "LISTS", Path(folder)):
            (Path(folder) / "JoS_2022").mkdir()
            for cell, (kind, strength) in PLANTED.items():
                fd.plant_task((cell, 1))
                p, truth, sal = fd.load_set(cell, 1)
                expected = design_b(kind, 1, *STRENGTHS[strength])
                np.testing.assert_array_equal(p, expected[0])
                np.testing.assert_array_equal(truth, expected[1])
                pairs = np.unique(np.column_stack([sal, expected[2]]), axis=0)  # the same partition at r = 0.7
                self.assertTrue(len(pairs) == len(np.unique(sal)) == len(np.unique(expected[2])))
                with np.load(level_methods.list_file("JoS_2022", cell, 1)) as saved:
                    direction = np.sign(saved["auroc_deviation"])
                    self.assertAlmostEqual(np.median(np.abs(saved["auroc_deviation"])), abs(expected[-1]["auroc_deviation"]), delta=.05)
                    self.assertEqual(len(direction), truth.sum())
                    self.assertTrue(np.all(np.diff(saved["signal"]) > 0))

    def lists_example(self):
        """p-values with a signal in some species, species and clusters."""
        species = np.repeat(np.arange(12), 25)
        p = self.rng.random(300) ** np.where(np.isin(species, (1, 4, 5)), 6, 1)
        return p, species, np.arange(300) // 5

    def test_the_first_q_gives_back_every_list(self):
        p, species, sal = self.lists_example()
        first = fc.nested_lists(p, species, sal)
        self.assertTrue(np.any(first == 0) and np.any(first == fc.NOWHERE))
        for k, q in enumerate(fc.QS):
            for m, found in enumerate(baseline_lists(p, species, sal, None, None, q, fc.METHODS).values()):
                np.testing.assert_array_equal(first[m] <= k, found)

    def test_saved_lists_are_read_back_and_other_settings_stop_the_run(self):
        p, species, sal = self.lists_example()
        P = np.vstack([p, self.rng.random((3, 300)) ** 2])
        SHARED.clear()
        SHARED.update(dataset="JoS_2022", P=P, species=species, sal=sal)
        with TemporaryDirectory() as folder, mock.patch.object(fc, "LISTS", Path(folder)):
            cell = fc.NOTHING
            fc.lists_task((cell, 0, 3))
            for index, lists in enumerate(fc.read_lists("JoS_2022", cell, 0)):
                first = fc.nested_lists(P[1 + index], species, sal)
                for m, (genes, first_q) in enumerate(lists):
                    np.testing.assert_array_equal(genes, np.flatnonzero(first[m] != fc.NOWHERE))
                    np.testing.assert_array_equal(first_q, first[m][genes])
            with mock.patch.object(fc, "QS", (.10,)), self.assertRaises(AssertionError):
                fc.is_saved(fc.lists_file("JoS_2022", cell, 0))

    def test_the_tree_reports_a_gene_in_every_cluster_it_selects(self):
        from methods.correction import simes, tree_bh_2_level
        p, species, sal = self.lists_example()
        order, sizes, parents = np.argsort(p), np.bincount(sal), species[::5]
        _, n_species, selected, kept = tree_bh_2_level(p, order, sal, sizes, simes(p, order, sal, sizes), parents, np.bincount(parents))
        self.assertGreater(selected.sum(), 0)
        np.testing.assert_array_equal(selected, kept > 0)
        self.assertEqual(n_species, len(np.unique(parents[selected])))

    def test_top_items_and_redundancy(self):
        p, species, _ = self.lists_example()
        genes = np.flatnonzero(p < .3)
        ordered = genes[np.argsort(p[genes], kind="stable")]
        np.testing.assert_array_equal(fc.top_items(genes, p, np.arange(300), 10), ordered[:10])
        best = {}
        for gene in ordered:
            best.setdefault(species[gene], gene)
        np.testing.assert_array_equal(fc.top_items(genes, p, species, 5), list(best.values())[:5])
        values, y = self.rng.poisson(1., (40, 300)).astype(float), np.arange(40) % 2
        rows, top, correlations = fc.redundancy_rows(lambda items: values[:, items], y, p, [genes, genes[:0]], {"gene": np.arange(300)}, 8)
        k = fc.KS.index(20)
        np.testing.assert_allclose(rows[0, 0, k], list(list_correlations(values[:, ordered[:20]], y).values()), rtol=1e-6)
        self.assertTrue(np.isnan(rows[1]).all() and np.all(top[1] == -1))
        off_diagonal = np.abs(correlations[0, 0][~np.eye(8, dtype=bool)]).mean()
        self.assertAlmostEqual(off_diagonal, list_correlations(values[:, ordered[:8]], y)["mean_abs"], places=3)


class SummaryTests(unittest.TestCase):
    def rows(self, **columns):
        """Rows of scenario B for one level and q, two planted cohorts."""
        base = dict(level="gene", method="BH", q=.10)
        return pd.DataFrame({**{name: [value] * 2 for name, value in base.items()}, "cell": ["module, strong"] * 2, "dataset": ["a", "b"], **columns})

    def test_estimate_check_divides_after_averaging(self):
        rows = self.rows(RP=[10., 30.], SP=[1., 7.], discoveries=[9., 23.], true_discoveries=[8., 32.])
        check = summary.estimate_check(rows).iloc[0]
        self.assertAlmostEqual(check.sp_over_rp, 8 / 40)
        self.assertAlmostEqual(check.true_error, 0)
        self.assertAlmostEqual(check.true_discoveries, 20)
        self.assertAlmostEqual(check.estimated_discoveries, 16)

    def test_a_cohort_counts_only_if_every_method_has_a_value(self):
        rows = pd.DataFrame(dict(dataset=["a", "a", "b", "b"], method=["x", "y"] * 2, level="gene", value=[1., 2., np.nan, 4.]))
        kept = summary.complete_cohorts(rows, "value", ["level"])
        self.assertEqual(list(kept.dataset), ["a", "a"])
        means = summary.over_cohorts(kept, "value", ["level", "method"])
        self.assertEqual((means.loc[("gene", "y"), "mean"], means.loc[("gene", "y"), "n_cohorts"]), (2, 1))

    def test_a_curve_uses_the_same_cohorts_at_every_q(self):
        # Method y reports nothing in cohort b at q = 0.05, so cohort b leaves the whole curve
        rows = pd.DataFrame([dict(dataset=d, method=m, level="gene", q=q, error=np.nan if (d, m, q) == ("b", "y", .05) else 1., power=2. if d == "a" else 9.)
                             for d in "ab" for m in "xy" for q in (.01, .05, .10)])
        points = summary.curve(rows, "error", "power", "mean", (.05, .10))
        self.assertEqual((set(points.q), set(points.power), set(points.n_cohorts)), ({.05, .10}, {2.}, {1}))

    def test_ratio_is_undefined_for_an_empty_denominator(self):
        np.testing.assert_array_equal(summary.ratio([1, 0, 3], [2, 0, 0]), [.5, np.nan, np.nan])


if __name__ == "__main__":
    unittest.main()
