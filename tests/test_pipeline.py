"""End to end on a toy cohort: all stages, all tables, cache reuse and figures."""
from functools import partial
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from datasets.annotations import Annotations
from datasets.loading import load
from experiments import cache, runner
from methods.clustering import AxisCollapse, BernoulliJoin, Identity
from methods.correction import by, ebh
from methods.method import Method
from methods.selection import correlation_filter
from methods.statistical_tests import bins_evalue, mann_whitney
from reporting.plots import plot_clustering, plot_comparison, plot_join_filter

METHODS = (
    Method("Bacteria-collapsed", AxisCollapse("bacteria"), mann_whitney, partial(by, alpha=.10)),
    Method("Bernoulli-join", BernoulliJoin(workers=1), mann_whitney, partial(by, alpha=.10)),
    Method("Join + filter 0.8", BernoulliJoin(workers=1), mann_whitney, partial(by, alpha=.10),
           selection=partial(correlation_filter, threshold=.8)),
    Method("Bins e-value", Identity(), bins_evalue, partial(ebh, alpha=.10), count_filtered=True),
)


def write_toy_cohort(directory, rng):
    """60 samples, 10 bacteria × 4 genes; the first bacterium's genes depend on the label."""
    n = 60
    y = np.arange(n) % 2
    bacteria, genes = np.divmod(np.arange(40), 4)
    detected = rng.random((n, 40)) < .4
    detected[:, :4] |= (y[:, None] == 1) & (rng.random((n, 4)) < .8)
    values = detected * rng.uniform(.1, 2, (n, 40))
    values[:, 4] = values[:, 5]  # a duplicated feature for the join graph
    values[:, -1] = 0
    values[0, -1] = 1  # a rare feature removed by the prevalence filter
    directory.mkdir(parents=True)
    sparse.save_npz(directory / "X_valid.npz", sparse.csr_matrix(values))
    np.savez(directory / "edges.npz", pair_bacteria=bacteria, pair_gene=genes)
    pd.DataFrame(dict(sample_id=[f"s{i}" for i in range(n)], y=y)).to_csv(directory / "samples.csv", index=False)


class PipelineTests(unittest.TestCase):
    def test_end_to_end_tables_cache_and_figures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_toy_cohort(root / "inputs/toy", np.random.default_rng(0))
            experiment = runner.Experiment("toy", ("toy",), METHODS, n_shuffles=20, coarse_k=(10, 20))
            with patch.object(runner, "OUTPUTS", root / "outputs"), patch.object(cache, "CACHE", root / "cache"), \
                    patch.object(runner, "load", partial(load, root=root / "inputs")):
                runner.run(experiment)
                tables = {name: pd.read_csv(experiment.tables / f"{name}.csv")
                          for name in ("clustering", "discoveries", "topk_redundancy", "prediction_summary")}
                predictions = pd.read_csv(experiment.tables / "predictions.csv.gz")

                # Every validation sample is predicted once per method and K
                self.assertEqual(len(predictions), 60 * len(METHODS) * len(experiment.ks))
                self.assertTrue((predictions.groupby(["method", "requested_k"]).sample_index.nunique() == 60).all())
                discoveries = tables["discoveries"].set_index("method")
                self.assertEqual(discoveries.loc["Bins e-value", "tested_features"], 40)
                self.assertGreater(discoveries.loc["Bacteria-collapsed", "real_discoveries"], 0)
                self.assertLess(discoveries.loc["Bacteria-collapsed", "shuffle_p_value"], .1)
                self.assertLessEqual(discoveries.loc["Join + filter 0.8", "real_discoveries"],
                                     discoveries.loc["Bernoulli-join", "real_discoveries"])
                self.assertEqual(len(tables["clustering"]), 6 * len(METHODS))

                # A second run reuses cached clusterings and shuffle counts
                with patch.object(BernoulliJoin, "fit", side_effect=AssertionError("refitted")), \
                        patch.object(runner, "label_permutations", side_effect=AssertionError("reshuffled")):
                    runner.run(experiment)
                pd.testing.assert_frame_equal(pd.read_csv(experiment.tables / "discoveries.csv"), tables["discoveries"])

                plot_comparison(experiment)
                plot_join_filter(experiment)
                self.assertEqual(len(list(experiment.figures.glob("*.png"))), 9)


    def test_clustering_exploration_end_to_end(self):
        from experiments.clustering_exploration import PROCEDURES
        from methods.clustering import AGGREGATIONS
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(1)
            write_toy_cohort(root / "inputs/toy", rng)
            annotations = Annotations(taxonomy=np.column_stack([np.arange(10), np.arange(10) // 2, np.zeros((10, 4), int)]),
                                      go=sparse.csr_matrix(rng.random((4, 6)) < .4))
            experiment = runner.Experiment("toy_clustering", ("toy",), ())
            with patch.object(runner, "OUTPUTS", root / "outputs"), patch.object(cache, "CACHE", root / "cache"), \
                    patch.object(runner, "load", partial(load, root=root / "inputs")), \
                    patch.object(runner, "load_annotations", return_value=annotations):
                runner.run_clustering_evaluation(experiment, PROCEDURES, AGGREGATIONS)
                metrics = pd.read_csv(experiment.tables / "clustering_metrics_toy.csv")
                self.assertEqual(set(metrics.procedure), set(PROCEDURES))
                self.assertEqual(list(metrics.columns), ["dataset", "procedure", "level", "n_features", "n_clusters",
                                                         "compression", "genus_purity", "go_lift", "go_coverage",
                                                         "aggregation", "redundancy_lambda", "redundancy_reduction",
                                                         "fidelity", "fidelity_q10"])
                identity = metrics[metrics.procedure.eq("Identity")]
                self.assertEqual(list(identity.aggregation), ["mean"])
                self.assertAlmostEqual(identity.fidelity.iloc[0], 1)
                self.assertAlmostEqual(identity.redundancy_reduction.iloc[0], 0)
                self.assertEqual(set(metrics[metrics.procedure.eq("Bernoulli-join")].aggregation), set(AGGREGATIONS))
                # The random control keeps the Bernoulli-join cluster sizes
                joins = metrics[metrics.procedure.isin(["Bernoulli-join", "Random control"])]
                self.assertEqual(joins.n_clusters.nunique(), 1)
                plot_clustering(experiment)
                self.assertEqual(len(list(experiment.figures.glob("clustering_*.png"))), 4)


if __name__ == "__main__":
    unittest.main()
