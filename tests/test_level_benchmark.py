"""E29: HUMAnN's pathway rules, the refitted SAL clusters, unit p-values, planted units and their scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from itertools import combinations
import bz2
import sys
import unittest

import numpy as np
from scipy import sparse
from scipy.stats import cauchy, chi2, norm

from datasets import annotations
from experiments import level_benchmark as lb
from experiments.level_benchmark_summary import SHARE_BINS, planted_measures, power_by_share, replicated_among_best, replicated_measures
from experiments.level_definitions import same_data_clusters
from methods.clustering.aggregation import standardized_ranks
from methods.clustering.signed_average import centered_ranks, refit_clusters
from methods.correction import step_up, tree_bh_overlapping, unit_p_values
from methods.statistical_tests import mann_whitney_exact
from methods.quantification import pathway_abundance, reactions_of, read_structures

HUMANN = Path("/home/aharonox/.conda/envs/qiime2-2024/lib/python3.12/site-packages")  # HUMAnN 3.9 on this server


class QuantificationTests(unittest.TestCase):
    def abundance(self, text, **scores):
        with TemporaryDirectory() as folder:
            (Path(folder) / "file").write_text(f"PWY\t {text} \n")
            structure, keys = read_structures(Path(folder) / "file", set(scores))["PWY"]
        return pathway_abundance(structure, keys, {name: np.array([value], dtype=float) for name, value in scores.items()}, 1)[0]

    def test_rules_by_hand(self):
        self.assertAlmostEqual(self.abundance("A B C", A=1, B=4, C=4), 4)  # the smallest is raised to the second smallest
        self.assertAlmostEqual(self.abundance("A B C", A=2, B=6), 3 / (1 / 2 + 1 / 6 + 1 / 2))  # one gap: filled with the smallest
        self.assertEqual(self.abundance("A B C", A=2), 0)  # two gaps
        self.assertAlmostEqual(self.abundance("( A , B )", A=2, B=6), 6)
        self.assertAlmostEqual(self.abundance("A B -C", A=2, B=2, C=1), 2)  # an optional reaction below the mean does not count
        self.assertAlmostEqual(self.abundance("A B -C", A=2, B=2, C=4), 3 / (1 / 2 + 1 / 2 + 1 / 4))
        self.assertEqual(self.abundance("A", B=3), 0)

    @unittest.skipUnless((HUMANN / "humann").exists(), "HUMAnN is not installed")
    def test_equals_humann_on_its_own_pathways(self):
        file, write_bytecode = HUMANN / "humann/data/pathways/metacyc_pathways_structured_filtered", sys.dont_write_bytecode
        sys.path.append(str(HUMANN))
        sys.dont_write_bytecode = True
        self.addCleanup(sys.path.remove, str(HUMANN))
        self.addCleanup(setattr, sys, "dont_write_bytecode", write_bytecode)
        from humann import store
        from humann.quantify import modules
        database = store.PathwaysDatabase(str(file))
        structures = read_structures(file, set())
        self.assertEqual(set(structures), set(database.pathway_list()))
        rng, n = np.random.default_rng(29), 12
        for name in rng.choice(sorted(structures), 150, replace=False):
            structure, keys = structures[name]
            self.assertEqual((structure, keys), (database.get_structure_for_pathway(name), database.get_key_reactions_for_pathway(name)))
            reactions = sorted(set(reactions_of(structure)))
            values = rng.integers(1, 9, (len(reactions), n)) * (rng.random((len(reactions), n)) < rng.choice([.6, .9, 1], n))
            ours = pathway_abundance(structure, keys, dict(zip(reactions, values.astype(float))), n)
            for sample in range(n):
                scores = {reaction: float(value) for reaction, value in zip(reactions, values[:, sample]) if value > 0}
                if len(keys) == 1 and keys[0] not in scores:
                    continue  # HUMAnN never gets here: the pathway has no reaction
                theirs = modules.compute_structured_pathway_abundance_or_coverage(structure, keys, modules.gap_fill(keys, scores), False, 0)
                self.assertAlmostEqual(ours[sample], theirs, places=9, msg=name)


def same_partition(a, b):
    """Whether two label arrays describe the same partition."""
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


class ClusterTests(unittest.TestCase):
    def test_refit_equals_a_full_fit(self):
        rng = np.random.default_rng(290)
        for trial in range(30):
            n, m = int(rng.integers(20, 60)), int(rng.integers(2, 120))
            factor = rng.normal(size=(n, 6))
            values = np.exp(factor[:, rng.integers(0, 6, m)] * rng.choice([-1, 1], m, p=[.2, .8]) + rng.uniform(.1, 1.2, m) * rng.normal(size=(n, m)))
            values = (values * (rng.random((n, m)) < .8)).astype(np.float32)  # single precision, as the data
            direct = lambda: same_data_clusters(values, np.zeros(m, dtype=int))
            ranks = centered_ranks(np.ascontiguousarray(values.T))
            np.testing.assert_allclose((ranks / np.linalg.norm(ranks.astype(float), axis=1)[:, None]).T, standardized_ranks(values) / np.sqrt(n), atol=1e-6)
            groups, clusters = refit_clusters(ranks)
            self.assertTrue(same_partition(clusters, direct()))
            for _ in range(3):  # one change after the other
                changed = rng.random(m) < rng.choice([.05, .3, 1])
                values[:, changed] = values[rng.permutation(n)][:, changed] * rng.uniform(.5, 2, n)[:, None]
                ranks = centered_ranks(np.ascontiguousarray(values.T))
                groups, clusters = refit_clusters(ranks, changed, groups, clusters)
                self.assertTrue(same_partition(clusters, direct()))
                self.assertTrue(same_partition(groups, refit_clusters(ranks)[0]))


    def test_ties_fall_as_in_a_full_fit(self):
        rng = np.random.default_rng(294)
        for trial in range(30):  # sparse genes in few samples: many pairs have exactly the same correlation
            values = (rng.random((16, 6)) < .5)[:, rng.integers(0, 6, 90)] * (rng.random((16, 90)) < .9) * rng.integers(1, 3, (16, 90)).astype(np.float32)
            values = values[:, (values != values[0]).any(axis=0)]
            clusters = refit_clusters(centered_ranks(np.ascontiguousarray(values.T)))[1]
            self.assertTrue(same_partition(clusters, same_data_clusters(values, np.zeros(values.shape[1], dtype=int))))


class UnitPValueTests(unittest.TestCase):
    def test_a_unit_is_reported_by_tree_bh_if_bh_selects_its_p_value(self):
        rng = np.random.default_rng(291)
        for trial in range(40):
            n_genes, m = 300, 25
            p = np.where(rng.random(n_genes) < .15, rng.uniform(0, .01, n_genes), rng.uniform(0, 1, n_genes))
            member = np.unique(np.column_stack([np.r_[np.arange(m), rng.integers(0, m, 500)], rng.integers(0, n_genes, 500 + m)]), axis=0)
            units, copies = member.T
            clusters = np.unique(units * 100 + rng.integers(0, 6, len(units)), return_inverse=True)[1]
            genes = np.unique(copies, return_inverse=True)[1]
            values = p[np.unique(copies)]
            for part in (None, clusters):
                for q in (.05, .1, .5):
                    hits = np.zeros(m, dtype=bool)
                    hits[step_up(unit_p_values(values[genes], units, part), q)] = True
                    np.testing.assert_array_equal(hits, tree_bh_overlapping(values, genes, units, part, None, q)[1])

    def test_adjusted_p_values_by_hand(self):
        p, units, clusters = np.array([.01, .04, .5, .02, .9]), np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 2, 3])
        np.testing.assert_allclose(unit_p_values(p, units), [.03, .04])
        np.testing.assert_allclose(unit_p_values(p, units, adjusted=True), [.03 * 11 / 6, .06])
        np.testing.assert_allclose(unit_p_values(p, units, clusters), [min(2 * .02, .5), .04])
        np.testing.assert_allclose(unit_p_values(p, units, clusters, adjusted=True), [min(2 * .02 * 1.5 * 1.5, .5 * 1.5), .06])
        # With BY: reported exactly if BY at the same level rejects a gene
        rng = np.random.default_rng(292)
        for _ in range(200):
            p = rng.uniform(0, 1, 12) ** 3
            self.assertEqual(unit_p_values(p, np.zeros(12, dtype=int), adjusted=True)[0] <= .1, len(step_up(p, .1, "by")) > 0)

    def test_partial_conjunction_and_cauchy_combination_against_their_definitions(self):
        rng = np.random.default_rng(297)
        def pc(values):
            """Largest Simes p-value over all subsets of n - r + 1 p-values."""
            n = len(values)
            r = next(r for r in range(1, n + 1) if 10 * r >= n)
            return max(min(1, min((n - r + 1) * p / (k + 1) for k, p in enumerate(sorted(part)))) for part in combinations(values, n - r + 1))
        def cct(values):
            """Mean of the Cauchy scores with p-values cut at 1 - min(0.01, 1/n)."""
            n = len(values)
            return values[0] if n == 1 else cauchy.sf(np.mean([cauchy.isf(min(p, 1 - min(.01, 1 / n))) for p in values]))
        def simes_(values):
            return min(1, min(len(values) * p / (k + 1) for k, p in enumerate(sorted(values))))
        for trial in range(60):
            sizes = np.r_[1, 10, 11, 20, 21, rng.integers(1, 23, 4)]
            units = rng.permutation(np.repeat(np.arange(9), sizes))
            clusters = np.unique(units * 100 + rng.integers(0, 14, len(units)), return_inverse=True)[1]
            p = np.where(rng.random(len(units)) < .2, 1, rng.uniform(0, 1, len(units)) ** 4)
            for name, last, inside in (("pc", pc, simes_), ("cct", cct, cct)):
                np.testing.assert_allclose(unit_p_values(p, units, combination=name), [last(p[units == u]) for u in range(9)], rtol=1e-9)
                np.testing.assert_allclose(unit_p_values(p, units, clusters, combination=name),
                                           [last(np.array([inside(p[clusters == c]) for c in np.unique(clusters[units == u])])) for u in range(9)], rtol=1e-9)
        # One tiny p-value: CCT stays finite and close to Bonferroni, and a second one is needed for r = 2
        p, units = np.r_[1e-200, np.full(11, .5)], np.zeros(12, dtype=int)
        np.testing.assert_allclose(unit_p_values(p, units, combination="cct"), 12e-200)
        self.assertEqual(unit_p_values(p, units, combination="pc")[0], .5)

    def test_null_error_of_the_combinations(self):
        P = np.random.default_rng(298).uniform(size=(4000, 200))
        for name in ("simes", "cct", "pc"):
            combined = unit_p_values(P.ravel(), np.repeat(np.arange(4000), 200), combination=name)
            self.assertLess((combined <= .05).mean(), .05 * 1.15 + 2 * np.sqrt(.05 * .95 / 4000))


def small_cohort(rng, folder, n=60, n_known=600, n_unknown=60):
    """A small cohort as prepare_planting leaves it: 10 species of 60 genes, 24 pathways of 4 reactions, 40 Pfams, and genes of unknown species."""
    n_genes = n_known + n_unknown
    species = np.r_[np.arange(n_known) // 60, np.full(n_unknown, -1)]
    factor = rng.normal(size=(n, 11))
    values = np.exp(factor[:, species] + rng.uniform(.2, 1, n_genes) * rng.normal(size=(n, n_genes))) * (rng.random((n, n_genes)) < .85)
    carried = rng.random((n, 11)) < np.r_[np.full(3, .2), np.full(7, .8), 1]  # three rare species
    X = sparse.csc_matrix(values * carried[:, species])
    reaction = rng.integers(0, 60, n_genes)
    names = [f"R{k}" for k in range(60)]
    structures = {f"P{k}": ([" ", *(f"R{r}" for r in own)], [f"R{r}" for r in own]) for k, own in enumerate(rng.integers(0, 60, (24, 4)))}
    pathway = np.array([[name in reactions_of(structures[f"P{k}"][0]) for k in range(24)] for name in names])[reaction]
    member = {"species": species[:, None] == np.arange(10), "pathway": pathway, "pfam": rng.random((n_genes, 40)) < .06}
    labels = np.stack([rng.permutation(np.arange(n) % 2) for _ in range(6)]).astype(np.int8)
    reactions = np.asarray(X @ sparse.csr_matrix((np.ones(n_genes), (np.arange(n_genes), reaction)), (n_genes, 60)).todense())
    lb.SHARED.clear()
    lb.SHARED.update(dataset="WirbelJ_2018", X=X, labels=labels, known=np.arange(n_known), gene_species=species, gene_genome=np.where(species >= 0, 2 * species + np.arange(n_genes) % 60 // 55, -1),
                     gene_position=np.arange(n_genes), reaction_names=np.array(names), gene_reaction=np.column_stack([np.arange(n_genes), reaction]), reaction_total=reactions)
    p, saved = mann_whitney_exact(X, workers=1)(labels), {}
    for level, mask in member.items():
        mask = mask[:, mask.any(axis=0)] if level != "pathway" else mask
        units, genes = np.nonzero(mask.T)
        part = dict(units=units, genes=genes, bounds=np.r_[0, np.cumsum(np.bincount(units))], names=np.array([f"P{k}" for k in range(mask.shape[1])]), allowed=species[genes] >= 0)
        part["rebuilt"] = lb.pathway_table(structures, part["names"], reactions, {name: k for k, name in enumerate(names)}) if level == "pathway" else np.asarray(X @ mask.astype(float))
        part["published"] = part["rebuilt"]
        lb.SHARED[level] = part
    lb.SHARED["ranks"] = lb.base_ranks(X, 1)
    for level in member:
        part = lb.SHARED[level]
        fits = [lb.first_fit((level, unit)) for unit in range(len(part["names"]))]
        part["groups"], part["clusters"] = (lb.number_clusters([fit[k] for fit in fits]) for k in range(2))
        trees = np.stack([lb.tree_p_values(row[part["genes"]], part["units"], part["clusters"]) for row in p])
        saved.update({f"{level}_{name}": trees[:, k] for k, name in enumerate(lb.TREE_P)}, **{f"{level}_flat rebuilt": lb.test_table(part["rebuilt"], labels)})
    (Path(folder) / "WirbelJ_2018").mkdir()
    np.savez(Path(folder) / "WirbelJ_2018/labels.npz", **saved)
    np.save(Path(folder) / "WirbelJ_2018/unknown_p.npy", p[:, n_known:])
    np.save(Path(folder) / "WirbelJ_2018.npy", p[:, :n_known])
    return dict(lb.SHARED), structures


class PlantingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(lb.SHARED.clear)
        cohort, structures = small_cohort(np.random.default_rng(293), folder.name)
        for name, value in (("FILES", Path(folder.name)), ("LABEL_P", Path(folder.name)), ("N_SETS", 5), ("SETS_PER_FILE", 5), ("prepare", lambda dataset: lb.SHARED.update(cohort)),
                            ("read_structures", lambda *_: structures), ("TARGET_SHARE", dict(species=.2, pathway=.2, pfam=.2)), ("BLOCK_GENES", 20)):
            patch = mock.patch.object(lb, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.structures = structures
        lb.prepare_planting("WirbelJ_2018", 1)

    def test_only_genes_of_the_targets_change_and_the_scenario_has_its_shape(self):
        X, species = lb.SHARED["X"].toarray(), lb.SHARED["gene_species"]
        for level, scenario, strength in lb.CELLS:
            part = lb.SHARED[level]
            for index in range(3):
                y, blocks = lb.SHARED["labels"][1 + index], list(lb.planted_blocks((level, scenario, strength), index))
                units = list(dict.fromkeys(unit for unit, _, _ in blocks))
                self.assertEqual(len(units), round(.2 * len(part["names"])))
                genes = np.concatenate([block for _, block, _ in blocks])
                self.assertEqual(len(set(genes)), len(genes))
                for k, unit in enumerate(units):
                    own = part["genes"][part["units"] == unit]
                    parts = [(block, values) for name, block, values in blocks if name == unit]
                    self.assertTrue(set(np.concatenate([block for block, _ in parts])) <= set(own))
                    ups = []
                    for block, values in parts:
                        self.assertEqual(len(set(species[block])), 1)
                        self.assertGreaterEqual(species[block[0]], 0)
                        # The same abundances, in other samples and multiplied in one group only
                        scale = lb.STRENGTHS[strength][0]
                        in_cases = np.allclose(np.sort(np.where(y[:, None] == 1, values / scale, values), axis=0), np.sort(X[:, block], axis=0))
                        in_controls = np.allclose(np.sort(np.where(y[:, None] == 0, values / scale, values), axis=0), np.sort(X[:, block], axis=0))
                        self.assertTrue(in_cases != in_controls)
                        ups.append(in_cases)
                    along = [up == (k % 2 == 0) for up in ups]
                    if scenario == "mixed copies":
                        self.assertTrue(len(own) and 0 < len(along))
                    else:
                        self.assertTrue(all(along))
                    if scenario == "one copy":
                        self.assertEqual(len(parts), 1)
                    if scenario == "strain change":
                        self.assertEqual(len(parts[0][0]), 20)
                        self.assertTrue((np.diff(parts[0][0]) == 1).all())
                        absent = ~(X[:, own] > 0).any(axis=1)
                        self.assertFalse(parts[0][1][absent].any())  # samples without the species do not get the block
                    if scenario == "low-abundance species":
                        self.assertLess((part["published"][:, unit] > 0).mean(), .25)
        # Both strengths change the same genes in the same samples
        moderate, weak = [list(lb.planted_blocks(("species", "whole species", strength), 0)) for strength in ("moderate", "weak")]
        for (_, a, _), (_, b, _) in zip(moderate, weak):
            np.testing.assert_array_equal(a, b)
        blocks = lb.signal_blocks("pathway", "mixed copies", int(np.flatnonzero(lb.SHARED["pathway"]["eligible"]["mixed copies"])[0]), np.random.default_rng(0))
        self.assertEqual(sum(not along for _, along in blocks), max(1, round(.25 * len(blocks))))

    def test_saved_p_values_equal_a_direct_computation(self):
        for cell in lb.CELLS:
            lb.plant_task((cell, 0))
            with np.load(lb.planted_file("WirbelJ_2018", cell, 0)) as saved:
                saved = dict(saved)
            for index in range(2):
                y, values, planted = lb.SHARED["labels"][1 + index], lb.SHARED["X"].toarray(), {}
                for unit, genes, new in lb.planted_blocks(cell, index):
                    planted[unit], values[:, genes] = True, new
                p = mann_whitney_exact(sparse.csc_matrix(values), workers=1)(y[None])[0]
                moved = (values != lb.SHARED["X"].toarray()).any(axis=0)
                for level in lb.scored_levels(cell):
                    part, evidence = lb.SHARED[level], saved[f"{level}_evidence"][index]
                    clusters = lb.number_clusters([np.unique(same_data_clusters(values[:, part["genes"][part["units"] == unit]], np.zeros((part["units"] == unit).sum(), dtype=int)),
                                                             return_inverse=True)[1] for unit in range(len(part["names"]))])
                    np.testing.assert_allclose(evidence[1:], lb.tree_p_values(p[part["genes"]], part["units"], clusters), rtol=1e-9)
                    if level == "pathway":
                        reaction = lb.SHARED["gene_reaction"][:, 1]
                        sums = np.stack([values[:, reaction == r].sum(axis=1) for r in range(60)], axis=1)
                        table = np.stack([pathway_abundance(*self.structures[name], {f"R{r}": sums[:, r] for r in range(60)}, len(y)) for name in part["names"]], axis=1)
                    else:
                        table = np.stack([values[:, part["genes"][part["units"] == unit]].sum(axis=1) for unit in range(len(part["names"]))], axis=1)
                    np.testing.assert_allclose(evidence[0], lb.test_table(table, y[None])[0], rtol=1e-9)
                    # Kinds: targets, then units that hold a changed gene
                    kinds, shares = saved[f"{level}_kinds"][index], saved[f"{level}_shares"][index]
                    for unit in range(len(part["names"])):
                        own = part["genes"][part["units"] == unit]
                        expected = lb.TARGET if level == cell[0] and unit in planted else lb.LINKED if moved[own].any() else lb.UNTOUCHED
                        self.assertEqual(kinds[unit], expected)
                        self.assertAlmostEqual(shares[unit], moved[own].mean())
                    # Counts with sets
                    scores = lb.planted_scores(*(saved[f"{level}_{name}"] for name in ("evidence", "kinds", "shares")), np.diff(part["bounds"]))
                    for m, (name, procedure) in enumerate(lb.METHODS.values()):
                        found = set(step_up(evidence[lb.EVIDENCE.index(name)], .1, procedure))
                        self.assertEqual(list(scores["counts"][index, m, lb.QS.index(.1)]), [len(found & set(np.flatnonzero(kinds == kind))) for kind in range(3)])


class ScoreTests(unittest.TestCase):
    def test_planted_measures_by_counting(self):
        rng = np.random.default_rng(295)
        evidence, kinds, shares = rng.uniform(0, 1, (6, len(lb.EVIDENCE), 40)) ** 4, rng.choice(3, (6, 40), p=[.5, .3, .2]), rng.random((6, 40)) ** 3
        sizes = rng.integers(1, 30, 40)
        kinds[0] = np.where(kinds[0] == lb.TARGET, lb.UNTOUCHED, kinds[0])  # a data set without targets has no power
        scores = lb.planted_scores(evidence, kinds, shares, sizes)
        measures, by_share = planted_measures(scores["counts"], scores["below"], scores["units"]), power_by_share(scores["target_shares"], scores["target_sizes"], scores["target_found"])
        for m, (method, (name, procedure)) in enumerate(lb.METHODS.items()):
            for k, q in enumerate(lb.QS):
                values, in_bins = {name: [] for name in ("power", "fdr_all", "fdr", "strict_fdr", "share_fdr", "linked", "untouched")}, {}
                for p, kind, share in zip(evidence, kinds, shares):
                    found = set(step_up(p[lb.EVIDENCE.index(name)], q, procedure).tolist())
                    of = {value: set(np.flatnonzero(kind == value).tolist()) for value in range(3)}
                    false, linked, true = (len(found & of[value]) for value in range(3))
                    values["fdr_all"].append(false / len(found) if found else 0)
                    values["fdr"].append(false / (false + true) if false + true else 0)
                    values["strict_fdr"].append((false + linked) / len(found) if found else 0)
                    values["share_fdr"].append(sum(share[unit] < .1 for unit in found) / len(found) if found else 0)
                    for measure, value, hits in (("power", lb.TARGET, true), ("linked", lb.LINKED, linked), ("untouched", lb.UNTOUCHED, false)):
                        if of[value]:
                            values[measure].append(hits / len(of[value]))
                    for unit in of[lb.TARGET]:
                        in_bins.setdefault((next(high for high in SHARE_BINS[1:] if share[unit] <= high), bool(sizes[unit] <= 10)), []).append(unit in found)
                for measure, one in values.items():
                    self.assertAlmostEqual(measures[measure][m, k], np.mean(one))
                if q == .1:
                    rows = by_share[by_share.method == method].set_index(["high", "small"]).power
                    self.assertEqual(sorted(rows.index), sorted(in_bins))
                    for high, one in in_bins.items():
                        self.assertAlmostEqual(rows[high], np.mean(one))

    def test_replicated_among_best_by_counting(self):
        rng = np.random.default_rng(298)
        p, reported, replicated = rng.integers(0, 12, 60) / 12, rng.random(60) < .6, rng.random(60) < .3  # many ties
        k, found = replicated_among_best(p, reported, replicated)
        expected = [(int((reported & (p <= value)).sum()), int((reported & replicated & (p <= value)).sum())) for value in np.unique(p[reported])]
        self.assertEqual(list(zip(k.tolist(), found.tolist())), expected)
        self.assertEqual(len(replicated_among_best(p, np.zeros(60, dtype=bool), replicated)[0]), 0)

    def test_replicated_units_and_their_measures(self):
        rng, names = np.random.default_rng(296), ("a", "b", "c", "d")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(lb.SHARED.clear)
        data = {}
        for name in names:  # every cohort has its own units and genes
            units, genes = np.sort(rng.choice(30, 24, replace=False)), np.sort(rng.choice(200, 150, replace=False))
            pairs = np.array([(u, g) for u in range(24) for g in range(150) if (genes[g] * 7 + units[u]) % 11 == 0])
            effect = lambda ids: np.where(ids % 3 == 0, -3.5, np.where(ids % 3 == 1, 3.5, 0)) + rng.normal(size=len(ids))
            up = {key: norm.sf(effect(ids)) for key, ids in (("units", units), ("genes", genes))}
            data[name] = units, genes, pairs, {key: np.stack([p, 1 - p]) for key, p in up.items()}
            (Path(folder.name) / name).mkdir()
            np.savez(Path(folder.name) / name / "one_sided.npz", gene_ids=genes, genes=data[name][3]["genes"], pathway=data[name][3]["units"])
            np.savez(Path(folder.name) / name / "maps.npz", pathway_names=units.astype(str), pathway_genes=pairs[:, 1], pathway_units=pairs[:, 0])
        units, genes, pairs, _ = data["a"]
        lb.SHARED.clear()
        lb.SHARED["pathway"] = dict(names=units.astype(str), genes=pairs[:, 1], units=pairs[:, 0])
        with mock.patch.object(lb, "FILES", Path(folder.name)), mock.patch.object(lb, "REPLICATION_COHORTS", names):
            result = lb.replicated_units("a", "pathway")
        def listed(ids, own_ids, key, allowed=None):
            """The list by hand: Fisher partial conjunction (drop the smallest p-value) in both directions, BY over all of them."""
            p_values, owner, checkable = [], [], set()
            for item in ids:
                p = np.array([data[name][3][key][:, np.flatnonzero(own_ids(name) == item)[0]] for name in names[1:]
                              if item in own_ids(name) and (allowed is None or np.flatnonzero(own_ids(name) == item)[0] in allowed(name))])
                if len(p) >= 2:
                    checkable.add(item)
                    for side in range(2):
                        kept = np.sort(p[:, side])[1:]
                        p_values.append(chi2.sf(-2 * np.log(kept).sum(), 2 * len(kept)))
                        owner.append((item, side))
            order, m = np.argsort(p_values), len(p_values)
            passed = [k for k, i in enumerate(order) if p_values[i] <= .1 * (k + 1) / (m * sum(1 / j for j in range(1, m + 1)))]
            hits = [owner[i] for i in order[:max(passed, default=-1) + 1]]
            return checkable, {item for item, side in hits if (item, 1 - side) not in hits}
        checkable, replicated = listed(units, lambda name: data[name][0], "units")
        self.assertTrue(0 < len(replicated) < len(checkable))
        np.testing.assert_array_equal(result["flat"][0], [unit in checkable for unit in units])
        np.testing.assert_array_equal(result["flat"][1], [unit in replicated for unit in units])
        used = np.unique(pairs[:, 1])
        checkable, replicated = listed(genes[used], lambda name: data[name][1], "genes", lambda name: set(data[name][2][:, 1]))
        self.assertTrue(replicated)
        for k, part in enumerate((checkable, replicated)):
            np.testing.assert_array_equal(result["genes"][k], [any(genes[g] in part for u, g in pairs if u == unit) for unit in range(24)])
        reported = rng.random((2, 3, 24)) < .4
        measures = replicated_measures(reported, *result["flat"])
        for m, k in np.ndindex(2, 3):
            found = [unit for unit in range(24) if reported[m, k, unit] and result["flat"][0][unit]]
            hits = sum(result["flat"][1][unit] for unit in found)
            self.assertAlmostEqual(measures["found"][m, k], hits / result["flat"][1].sum())
            self.assertAlmostEqual(measures["unconfirmed"][m, k], 1 - hits / len(found))


class MappingTests(unittest.TestCase):
    def test_reactions_and_pfams_of_the_families(self):
        with TemporaryDirectory() as folder:
            with bz2.open(Path(folder) / annotations.REACTION_GENES, "wt") as handle:
                handle.write("R1\t1.1\tUniRef90_A\tUniRef50_A\tUniRef90_C\nR2\t\tUniRef90_X\nR3\t2\tUniRef90_A\tUniRef90_A\n")
            families, reactions, names = annotations.reaction_pairs(["UniRef90_A", "UniRef90_B", "UniRef90_C"], folder)
            self.assertEqual({(int(f), str(names[r])) for f, r in zip(families, reactions)}, {(0, "R1"), (2, "R1"), (0, "R3")})
            self.assertEqual(len(families), 3)
        with mock.patch.object(annotations, "read_mapping", lambda file, wanted: [("PF1", ["A", "C"]), ("PF2", ["C"])]):
            families, pfams, names = annotations.pfam_pairs(["A", "B", "C"])
            self.assertEqual({(int(f), str(names[k])) for f, k in zip(families, pfams)}, {(0, "PF1"), (2, "PF1"), (2, "PF2")})


if __name__ == "__main__":
    unittest.main()
