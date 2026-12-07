"""Input export and loading: orientation, independent participants, unchanged values."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from datasets.acquisition import acquire
from datasets.acquisition.prepare import prepare, prepare_matrix
from datasets.annotations import propagate, read_ontology
from datasets.loading import load
from methods.preprocessing import prevalence_filter


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_export_orientation_and_independent_participants(self):
        source = self.root / "source"
        source.mkdir()
        (source / "study_genes.txt").write_text("g0|b0\ng1|b1\ng2|unclassified\n")
        (source / "study_samples.txt").write_text("a\nb\nc\nd\n")
        pd.DataFrame(dict(sample_id=list("abcd"), subject_id=["p0", "p0", "p1", "p2"], body_site=["stool"] * 4,
                          days_from_first_collection=[0, 0, 0, 1], number_reads=[10, 20, 10, 10],
                          target=["no", "no", "yes", "yes"])).to_csv(source / "study_metadata.tsv", sep="\t", index=False)
        values = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]])
        mmwrite(source / "study_gene_families.mtx", sparse.coo_matrix(values))
        prepare("exported", source, "study", target_column="target", negative_label="no", positive_label="yes",
                independent_day_zero=True, destination=self.root / "exported")
        data = load("exported", root=self.root)
        np.testing.assert_array_equal(data.X.toarray(), values[:2, [1, 2]].T)
        self.assertEqual(data.sample_ids.tolist(), ["b", "c"])
        np.testing.assert_array_equal(data.feature_axes, [[0, 0], [1, 1]])

    def test_export_rejects_ambiguous_axes_and_missing_participants(self):
        metadata = pd.DataFrame(dict(sample_id=["a", "b", "c"], subject_id=["p0", None, "p2"], target=["no", "yes", "no"]))
        arguments = dict(source_study="fixture", target_column="target", negative_label="no", positive_label="yes",
                         destination=self.root / "invalid")
        with self.assertRaisesRegex(ValueError, "orientation ambiguous"):
            prepare_matrix("square", sparse.csr_matrix(np.ones((3, 3))), ["g0|b0", "g1|b1", "g2|b2"],
                           ["a", "b", "c"], metadata, **arguments)
        with self.assertRaisesRegex(ValueError, "independent participants"):
            prepare_matrix("missing", sparse.csr_matrix(np.ones((2, 3))), ["g0|b0", "g1|b1"],
                           ["a", "b", "c"], metadata, **arguments)
        self.assertFalse((self.root / "invalid").exists())

    def test_metacardis_excludes_samples_without_classified_abundance(self):
        name = "MetaCardis_2020_a"
        folder = self.root / name
        folder.mkdir()
        ids = [f"s{i}" for i in range(18)]
        (folder / f"{name}_samples.txt").write_text("\n".join(ids) + "\n")
        (folder / f"{name}_genes.txt").write_text("g0|b0\ng1|unclassified\n")
        pd.DataFrame(dict(sample_id=ids, disease=["T2D"] * 12 + ["healthy"] * 4 + ["T2D", "healthy"])).to_csv(
            folder / f"{name}_metadata.tsv", sep="\t", index=False)
        values = np.vstack([np.r_[np.zeros(16), [2.5, 7]], np.ones(18)])
        mmwrite(folder / f"{name}_gene_families.mtx", sparse.coo_matrix(values))
        matrix, _, samples, _, omitted = acquire.metacardis_source(
            folder, {"healthy": "healthy", "T2D": "T2D"}, {"T2D": 12, "healthy": 4})
        np.testing.assert_array_equal(matrix.toarray(), values[:, -2:])
        self.assertEqual(samples, ids[-2:])
        self.assertEqual(omitted.disease.value_counts().to_dict(), {"T2D": 12, "healthy": 4})

    def test_metacardis_merges_diseases_into_one_label(self):
        # CAD and HF;CAD become IHD, MS stays, CAD;T2D and healthy are left out; s5 has no classified abundance
        name = "MetaCardis_2020_a"
        folder = self.root / name
        folder.mkdir()
        ids = [f"s{i}" for i in range(6)]
        diseases = ["CAD", "HF;CAD", "MS", "CAD;T2D", "healthy", "MS"]
        (folder / f"{name}_samples.txt").write_text("\n".join(ids) + "\n")
        (folder / f"{name}_genes.txt").write_text("g0|b0\ng1|unclassified\n")
        pd.DataFrame(dict(sample_id=ids, disease=diseases)).to_csv(folder / f"{name}_metadata.tsv", sep="\t", index=False)
        values = np.vstack([np.r_[np.arange(1, 6), 0], np.ones(6)])
        mmwrite(folder / f"{name}_gene_families.mtx", sparse.coo_matrix(values))
        labels = {"MS": "MS", "CAD": "IHD", "HF;CAD": "IHD"}
        with self.assertRaisesRegex(ValueError, "counts changed"):
            acquire.metacardis_source(folder, labels, {})
        matrix, _, samples, metadata, omitted = acquire.metacardis_source(folder, labels, {"MS": 1})
        self.assertEqual(samples, ["s0", "s1", "s2"])
        self.assertEqual(metadata.disease.tolist(), ["IHD", "IHD", "MS"])
        np.testing.assert_array_equal(matrix.toarray(), values[:, :3])
        self.assertEqual(omitted.sample_id.tolist(), ["s5"])

    def test_prevalence_filter_uses_training_rows_only(self):
        # Column 1 is detected 6 times, but only twice in the first 36 (training) rows
        X = sparse.csr_matrix(np.column_stack((np.ones(40), np.r_[np.zeros(34), np.ones(6)], np.r_[np.ones(5), np.zeros(35)])))
        np.testing.assert_array_equal(prevalence_filter(X[:36]), [0, 2])
        np.testing.assert_array_equal(prevalence_filter(X), [0, 1, 2])




class OntologyTests(unittest.TestCase):
    def test_read_ontology_and_propagate(self):
        # B is_a A (root); C is_a B and part_of D; D is_a A; E is obsolete; F is a molecular function (kept);
        # G is a cellular component (dropped)
        obo = """format-version: 1.2

[Term]
id: GO:A
namespace: biological_process

[Term]
id: GO:B
namespace: biological_process
alt_id: GO:B2
is_a: GO:A ! a

[Term]
id: GO:C
namespace: biological_process
is_a: GO:B ! b
relationship: part_of GO:D ! d

[Term]
id: GO:D
namespace: biological_process
is_a: GO:A ! a

[Term]
id: GO:E
namespace: biological_process
is_obsolete: true

[Term]
id: GO:F
namespace: molecular_function

[Term]
id: GO:G
namespace: cellular_component

[Typedef]
id: part_of
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "go.obo"
            path.write_text(obo)
            parents, alias = read_ontology(path)
        self.assertEqual(parents, {"GO:A": [], "GO:B": ["GO:A"], "GO:C": ["GO:B", "GO:D"], "GO:D": ["GO:A"],
                                   "GO:F": []})
        self.assertEqual(alias, {"GO:B2": "GO:B"})
        terms = sorted(parents)
        # Gene 0: C directly -> A, B, C, D; gene 1: D -> A, D; gene 2: F only
        direct = sparse.csr_matrix(np.array([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], dtype=float))
        np.testing.assert_array_equal(propagate(direct, terms, parents).toarray(),
                                      [[1, 1, 1, 1, 0], [1, 0, 0, 1, 0], [0, 0, 0, 0, 1]])


if __name__ == "__main__":
    unittest.main()
