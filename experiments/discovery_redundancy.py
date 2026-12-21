"""E22 (descriptive): are the discoveries of a method redundant?

All samples, no tests between methods. One main figure, discovery_redundancy: the Top-20 lead genes (one per discovered
cluster, real labels). Mean pairwise and nearest-neighbour |rho|, plain and given y, minus the cohort's null mean: the
Top-20 genes by p-value under each label shuffle.

Spec: docs/research_log.md, E22; definitions: docs/stages/3_test.md.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import resource
import time

import numpy as np
import pandas as pd

from datasets.catalog import COHORTS
from evaluation.selection import list_correlations
from experiments import grouped_testing
from experiments.focused_bh import tree_clusters
from experiments.global_null import BATCH, N_SHUFFLES
from experiments.grouped_testing import LINKAGE, RANDOM, TESTS, TWO_LEVEL, prepare_cohort
from experiments.nested_prediction import CORES
from reporting.plots import plot_discovery_redundancy

SBJ = "Signed Bernoulli-join - bacteria"
LABELS = {"Identity": "Identity", "Bacteria collapse": "Bacteria\ncollapse", "Gene collapse": "Gene\ncollapse",
          RANDOM: "Random\nclusters", LINKAGE: "SAL", SBJ: "SBJ"}  # display order
TOP_K = (20, 50)  # 20 is drawn
REDUNDANCY = {"mean_abs": "Mean pairwise |ρ|", "nnr_abs": "Nearest-neighbour |ρ|",
              "mean_abs_given_y": "Mean pairwise |ρ| given y", "nnr_abs_given_y": "Nearest-neighbour |ρ| given y"}
EXPERIMENT = replace(grouped_testing.EXPERIMENT, name="discovery_redundancy")


def top_k_rows(X, genes, y, key):
    """The four |rho| metrics of the Top-K genes of an ordered list, for each K with at least K genes.

    Args:
        X: Samples × genes csc matrix.
        genes: Genes in increasing order of p.
        y: The labels the p-values were computed with.
        key: Dict of columns that identify the list.

    Returns:
        List of dicts.
    """
    values = X[:, genes[:max(TOP_K)]].toarray()
    return [dict(**key, K=k, **list_correlations(values[:, :k], y)) for k in TOP_K if len(genes) >= k]


def redundancy_rows(dataset, X, Y, groupings, parents, experiment):
    """Redundancy of the lead genes of every method on the real labels, and of the Top-K genes under every shuffle.

    Args:
        dataset: Dataset name.
        X: Samples × genes matrix.
        Y: Label rows × samples: the shuffles, then the real labels.
        groupings, parents: Output of prepare_cohort.
        experiment: The Experiment (threads).

    Returns:
        DataFrame on the real labels (per method, test and K), DataFrame under the null (per test, shuffle and K).
    """
    by_gene = X.tocsc()
    real, null = [], []
    for test_name, prepare in TESTS.items():
        test = prepare(X, workers=experiment.workers)
        for first in range(0, N_SHUFFLES, BATCH):
            rows = np.arange(first, min(first + BATCH, N_SHUFFLES))
            for row, p in zip(rows, test(Y[rows])):
                top = np.argpartition(p, max(TOP_K) - 1)[:max(TOP_K)]
                null += top_k_rows(by_gene, top[np.lexsort((top, p[top]))], Y[row],
                                   dict(dataset=dataset, test=test_name, shuffle=row))

        p = next(iter(test(Y[-1:])))
        order = np.argsort(p, kind="stable")
        for name, (groups, _) in groupings.items():
            procedure = "TreeBH 2-level" if name in TWO_LEVEL else "TreeBH"
            selected, _ = tree_clusters(p, name, groupings, parents)[procedure]
            # Lead gene of each discovered cluster, in order of p
            leads = order[np.unique(groups[order], return_index=True)[1]][selected]
            real += top_k_rows(by_gene, leads[np.argsort(p[leads], kind="stable")], Y[-1],
                               dict(dataset=dataset, method=name, test=test_name, procedure=procedure))
    return pd.DataFrame(real), pd.DataFrame(null)


def cohort_task(dataset, experiment):
    """All tables of one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        Dict: table name -> DataFrame.
    """
    start = time.time()
    X, Y, groupings, parents = prepare_cohort(dataset, experiment)
    redundancy, null = redundancy_rows(dataset, X, Y, groupings, parents, experiment)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{dataset}: {time.time() - start:.0f} s, peak {peak:.1f} GB", flush=True)
    return dict(redundancy_null=null, redundancy=redundancy)


def against_null(redundancy, null):
    """Redundancy of every list minus its cohort's null mean, in long form.

    Args:
        redundancy: Metrics on the real labels, per method, test and K.
        null: Metrics per shuffle.

    Returns:
        DataFrame with dataset, test, K, method, procedure, metric, real, null_mean, difference.
    """
    keys = ["dataset", "test", "K"]
    null_mean = null.groupby(keys)[list(REDUNDANCY)].mean().reset_index()
    table = (redundancy.melt([*keys, "method", "procedure"], list(REDUNDANCY), "metric", "real")
             .merge(null_mean.melt(keys, var_name="metric", value_name="null_mean"), on=[*keys, "metric"]))
    return table.assign(difference=table.real - table.null_mean)


def main():
    """Command line: run the missing cohorts (unless --plot-only; finished ones are kept in tables/parts), then summarise
    and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--processes", type=int, default=4, help="Cohorts run at once (each up to about 31 GB).")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, name=EXPERIMENT.name + "_pilot" * args.pilot, datasets=tuple(args.datasets),
                         workers=max(1, CORES // args.processes))
    parts = experiment.tables / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    part_name = lambda dataset, kind: parts / f"{dataset}_{kind}.csv.gz"
    finished = lambda dataset: part_name(dataset, "redundancy").exists()  # written last
    if not args.plot_only:
        pending = [dataset for dataset in args.datasets if not finished(dataset)]
        print(f"{len(pending)} cohorts to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = {pool.submit(cohort_task, dataset, experiment): dataset for dataset in pending}
            for future in as_completed(futures):
                for kind, table in future.result().items():
                    table.to_csv(part_name(futures[future], kind), index=False)

    # Gather the finished cohorts
    done = [dataset for dataset in args.datasets if finished(dataset)]
    gather = lambda kind: pd.concat([pd.read_csv(part_name(dataset, kind)) for dataset in done], ignore_index=True)
    redundancy = against_null(gather("redundancy"), gather("redundancy_null"))
    redundancy.to_csv(experiment.tables / "redundancy.csv", index=False)

    # Medians over cohorts
    pd.set_option("display.width", 250)
    print(f"{len(done)} cohorts")
    print(redundancy.pivot_table(index=["K", "test", "metric"], columns="method", values="difference",
                                 aggfunc="median")[list(LABELS)].round(3).to_string())

    plot_discovery_redundancy(experiment, redundancy[redundancy.K.eq(TOP_K[0])], REDUNDANCY, LABELS, TOP_K[0])


if __name__ == "__main__":
    main()
