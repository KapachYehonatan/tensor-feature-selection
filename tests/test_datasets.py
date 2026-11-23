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
        matrix, _, samples, _, omitted = acquire.metacardis_source(folder)
        np.testing.assert_array_equal(matrix.toarray(), values[:, -2:])
        self.assertEqual(samples, ids[-2:])
        self.assertEqual(omitted.disease.value_counts().to_dict(), {"T2D": 12, "healthy": 4})

    def test_prevalence_filter_uses_training_rows_only(self):
        # Column 1 is detected 6 times, but only twice in the first 36 (training) rows
        X = sparse.csr_matrix(np.column_stack((np.ones(40), np.r_[np.zeros(34), np.ones(6)], np.r_[np.ones(5), np.zeros(35)])))
        np.testing.assert_array_equal(prevalence_filter(X[:36]), [0, 2])
        np.testing.assert_array_equal(prevalence_filter(X), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
