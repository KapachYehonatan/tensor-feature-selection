"""E28: pathway pairs, pathway groups, planted pathways, saved lists and their scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import bz2
import unittest

import numpy as np
from scipy import sparse

from datasets.annotations import PATHWAY_REACTIONS, REACTION_GENES, pathway_pairs
from experiments import pathway_comparison as pc, pathway_comparison_summary as summary
from experiments.full_comparison import REAL, slug
from experiments.level_definitions import same_data_clusters
from experiments.level_methods import NOTHING
from methods.statistical_tests import mann_whitney_exact


def small_cohort(rng, n=80, n_genes=300, n_pathways=30):
    """A small cohort in SHARED: 300 genes of 5 species in 30 overlapping pathways of 20 genes, ten of them copies of one factor."""
    factor = rng.normal(size=(n, n_pathways))
    parents, genes, module = [], [], np.full(n_genes, -1)
    for pathway in range(n_pathways):
        own = np.arange(10 * pathway, 10 * pathway + 10)  # ten genes that rise and fall together, and ten genes of other pathways
        module[own] = pathway
        others = rng.choice(np.setdiff1d(np.arange(n_genes), own), 10, replace=False)
        members = np.sort(np.r_[own, others])
        genes.append(members)
        parents.append(np.full(20, pathway))
    genes, pathways = np.concatenate(genes), np.concatenate(parents)
    values = np.exp(factor[:, module] + .2 * rng.normal(size=(n, n_genes))) * (rng.random((n, n_genes)) < .9)
    X, y = sparse.csc_matrix(values), np.arange(n) % 2
    Y = np.stack([rng.permutation(y) for _ in range(4)])
    pc.SHARED.clear()
    pc.SHARED.update(dataset="small", position=0, X=X, Y=Y, P=mann_whitney_exact(X, workers=1)(np.vstack([y, Y])), tested=np.arange(n_genes),
                     species=np.arange(n_genes) % 5, genes=genes, pathways=pathways, groups=np.arange(n_pathways) // 2, sizes=np.bincount(pathways),
                     bounds=np.arange(0, 20 * n_pathways + 1, 20), column_of=np.full(n_genes, -1), changed=np.empty((n, 0)))
    pc.SHARED["clusters"] = pc.number_clusters([pc.fit_clusters(pathway) for pathway in range(n_pathways)])
    return values


class PathwayMapTests(unittest.TestCase):
    def test_pairs_follow_the_two_files(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / PATHWAY_REACTIONS).write_text("PWY-A\t R1-RXN ( ( R2-RXN , -R3-RXN ) ) \nPWY-B\t R3-RXN + R4-RXN \nPWY-C\t R5-RXN \n")
            with bz2.open(Path(folder) / REACTION_GENES, "wt") as handle:
                handle.write("R1-RXN\t1.1.1.1\tUniRef90_X\tUniRef90_no\nR3-RXN\t1.1.1.2\tUniRef90_Y\nR4-RXN\t\tUniRef90_Y\tUniRef90_Z\nR9-RXN\t2\tUniRef90_W\n")
            genes, pathways, names = pathway_pairs(["UniRef90_X", "UniRef90_Y", "UniRef90_W", "UniRef90_X", "UniRef90_Z"], folder)
        # X occurs in two species; the optional R3 counts; Y is in PWY-B through two reactions but once; W has no pathway; PWY-C has no gene
        self.assertEqual(list(names), ["PWY-A", "PWY-B"])
        self.assertEqual(list(zip(names[pathways], genes)), [("PWY-A", 0), ("PWY-A", 1), ("PWY-A", 3), ("PWY-B", 1), ("PWY-B", 4)])

    def test_pathway_groups_join_pathways_that_share_most_genes(self):
        sets = [range(0, 10), range(0, 9), range(5, 15), range(20, 30), range(20, 31)]  # Jaccard 0.9; 0.33 and 0.27; 0; 0.91
        genes, pathways = np.concatenate([list(s) for s in sets]), np.repeat(np.arange(5), [len(s) for s in sets])
        genes = np.unique(genes, return_inverse=True)[1]
        groups = pc.pathway_groups(genes, pathways)
        self.assertEqual((groups[0], groups[3]), (groups[1], groups[4]))
        self.assertEqual(len(np.unique(groups)), 3)


class PlantingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(286)
        for name, value in (("PATHWAY_SIZE", (10, 40)), ("MIN_CLUSTER", 5), ("N_PLANTED", 4)):
            patch = mock.patch.object(pc, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(pc.SHARED.clear)
        self.values = small_cohort(self.rng)

    def test_signal_sits_in_the_chosen_genes_and_has_the_planned_shape(self):
        for index in range(3):
            whole, cluster, scattered = [pc.plant(kind, "strong", index)[0] for kind in pc.KINDS]
            for signal in (whole, cluster, scattered):
                self.assertEqual(len(np.unique(signal)), len(signal))  # a gene is changed once
            self.assertGreater(len(whole), len(cluster))
            self.assertLessEqual(abs(len(cluster) - len(scattered)), 15)
            # Both strengths change the same genes, in the same samples
            moderate, strong = pc.plant("whole pathway", "moderate", index), pc.plant("whole pathway", "strong", index)
            np.testing.assert_array_equal(moderate[0], strong[0])
        blocks = pc.pathway_signal(3, "whole pathway", True, np.random.default_rng(0))
        np.testing.assert_array_equal(np.sort(np.concatenate([genes for genes, _ in blocks])), pc.SHARED["genes"][60:80])
        self.assertTrue(all(up and len(np.unique(pc.SHARED["species"][genes])) == 1 for genes, up in blocks))
        ups = [up for _, up in pc.pathway_signal(3, "scattered genes", True, np.random.default_rng(0))]
        self.assertEqual(ups, [k % 2 == 0 for k in range(len(ups))])

    def test_saved_data_sets_and_scores_equal_a_direct_computation(self):
        genes, pathways, groups, n_sets = pc.SHARED["genes"], pc.SHARED["pathways"], pc.SHARED["groups"], 3
        with TemporaryDirectory() as folder, mock.patch.object(pc, "PLANTED_SETS", Path(folder) / "sets"), mock.patch.object(pc, "LISTS", Path(folder) / "lists"):
            for cell in ("whole pathway, strong", "one cluster, strong", NOTHING):
                if cell != NOTHING:
                    pc.plant_task((cell, 0, n_sets))
                pc.lists_task((cell, 0, n_sets))
                _, _, counts, T = pc.scores_task((cell, 0, n_sets))
                for k, (p, truth, clusters) in enumerate(pc.data_sets(cell, 0, n_sets)):
                    values, y = self.values.copy(), pc.SHARED["Y"][k]
                    if cell == NOTHING:
                        self.assertFalse(truth.any())
                    else:
                        signal, planted = pc.plant(*pc.PLANTED[cell], k)
                        values[:, signal] = planted
                        np.testing.assert_array_equal(np.flatnonzero(truth), np.sort(signal))
                    # p-values and clusters of the whole changed data set, from scratch
                    np.testing.assert_allclose(p, mann_whitney_exact(sparse.csc_matrix(values), workers=1)(y[None])[0], rtol=1e-9)
                    for pathway in range(len(groups)):
                        copies = pathways == pathway
                        direct = same_data_clusters(values[:, genes[copies]], np.zeros(copies.sum(), dtype=int))
                        self.assertEqual(len(set(zip(direct, clusters[copies]))), len(set(direct)))
                        self.assertEqual(len(set(direct)), len(set(clusters[copies])))
                    # Counts with sets
                    true_genes = set(np.flatnonzero(truth))
                    true_pathways = {a for a, g in zip(pathways, genes) if g in true_genes}
                    in_groups = lambda chosen: {groups[a] for a in chosen}
                    self.assertEqual(list(T[k]), [len(true_genes), *(len(true_pathways), len(in_groups(true_pathways))) * 2])
                    for q_index in (pc.MAIN_Q, len(pc.QS) - 1):
                        for m, (found, kept) in enumerate(pc.method_lists(p, genes, pathways, clusters, groups, pc.QS[q_index]).values()):
                            found, kept = set(np.flatnonzero(found)), set(np.flatnonzero(kept))
                            touched = {a for a, g in zip(pathways, genes) if g in found}
                            expected = [(found, true_genes), (kept, true_pathways), (in_groups(kept), in_groups(true_pathways)),
                                        (touched, true_pathways), (in_groups(touched), in_groups(true_pathways))]
                            np.testing.assert_array_equal(counts[k, m, :, :, q_index], [(len(units), len(units - true)) for units, true in expected])
                if cell == NOTHING:
                    np.testing.assert_array_equal(counts[:, :, :, 0], counts[:, :, :, 1])  # everything reported is false
                else:
                    self.assertGreater(counts[:, :, 0, 0, pc.MAIN_Q].sum(), 0)

    def test_one_pathway_per_group(self):
        first_genes, first_pathways = pc.nested_lists(np.array(pc.SHARED["P"][1]) ** 2, pc.SHARED["clusters"])
        for method in ("Focused BH pathway → gene", "Focused BH, SAL"):
            kept = np.flatnonzero(first_pathways[pc.METHODS.index(method)] <= len(pc.QS) - 1)
            self.assertEqual(len(np.unique(pc.SHARED["groups"][kept])), len(kept))
        self.assertEqual(first_genes.shape, (len(pc.METHODS), 300))


class SummaryTests(unittest.TestCase):
    def test_error_and_power_from_the_saved_counts(self):
        rng, shape = np.random.default_rng(0), (4, len(pc.METHODS), len(pc.LEVELS), len(pc.QS))
        R, T = rng.integers(0, 9, shape), rng.integers(10, 20, (4, len(pc.LEVELS)))
        V, shuffled, real = rng.integers(0, R + 1), rng.integers(0, 3, shape), rng.integers(5, 50, (1, *shape[1:]))
        with TemporaryDirectory() as folder, mock.patch.object(summary, "result_file", lambda dataset, name, n_sets: Path(folder) / f"{name}.npz"):
            for name, counts, true in ((slug("one cluster, strong"), (R, V), T), (slug(NOTHING), (shuffled, shuffled), 0 * T), (REAL, (real, real), 0 * T[:1])):
                np.savez(Path(folder) / f"{name}.npz", counts=np.stack(counts, axis=3), T=true)
            planted, against = summary.planted_rows("x", "one cluster, strong", 4), summary.shuffled_rows("x", 4)
        for m, l, q in ((0, 0, 3), (5, 1, 0), (6, 4, 6)):
            where = lambda rows: rows[(rows.method == pc.METHODS[m]) & (rows.level == pc.LEVELS[l]) & (rows.q == pc.QS[q])].iloc[0]
            fdp = [v / r if r else 0 for r, v in zip(R[:, m, l, q], V[:, m, l, q])]
            self.assertAlmostEqual(where(planted).fdr, np.mean(fdp))
            self.assertAlmostEqual(where(planted).power, np.mean([(r - v) / t for r, v, t in zip(R[:, m, l, q], V[:, m, l, q], T[:, l])]))
            self.assertAlmostEqual(where(against).RP, real[0, m, l, q])
            self.assertAlmostEqual(where(against).discoveries, real[0, m, l, q] - shuffled[:, m, l, q].mean())

    def test_power_at_equal_error_is_read_from_the_curve(self):
        rows = summary.tidy("x", "A", "one cluster, strong", **{name: 0 for name in summary.MEASURES["A"]}).assign(fdr=lambda t: t.q / 2, power=lambda t: t.q)
        table = summary.power_at_error(rows, .05).set_index(["kind", "level", "method"])
        self.assertAlmostEqual(table.power["all", "gene", "BH"], .10)
        self.assertEqual(table.n_cohorts["one cluster", "pathway", "DAGGER"], 1)
        self.assertEqual(summary.power_at_error(rows, .4).n_cohorts.max(), 0)  # beyond the end of the curve: undefined

    def test_curves_end_with_the_list(self):
        found = np.full((len(pc.METHODS), 3), -1)
        found[0], found[6, :1] = [1, 2, 6], [1]
        counts = np.ones((len(pc.METHODS), 2, len(pc.QS)))
        with TemporaryDirectory() as folder, mock.patch.object(summary, "result_file", lambda *_: Path(folder) / "file.npz"):
            np.savez(Path(folder) / "file.npz", counts=counts, k=[1, 4, 10], found=found, T=12)
            rows, curves = summary.replicated_rows("x", 4)
        self.assertEqual(curves[curves.method == "BH"].power.tolist(), [1 / 12, 2 / 12, 6 / 12])
        self.assertEqual(curves[curves.method == "BH"].unconfirmed.tolist(), [0, .5, .4])
        self.assertEqual(curves[curves.method == "DAGGER"].k.tolist(), [1])
        self.assertTrue(np.allclose(rows.power, 1 / 12) and np.allclose(rows.unconfirmed, 0))


if __name__ == "__main__":
    unittest.main()
