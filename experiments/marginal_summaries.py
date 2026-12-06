"""E13: marginal effect statistics of every column and their feature-set summaries (signal density, concentration,
non-null share), for the six shortlisted methods on the full data of 16 cohorts. Partitions come from the cache.

Each statistic is centred on 20 label permutations (seed 42), the same for every method; one more permutation is
scored as if it were the real labels (null check). Spec: docs/research_log.md, E13; definitions:
docs/stages/2_selection.md.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from datasets.catalog import REAL_DATASETS
from evaluation.selection import MARGINAL_STATISTICS, marginal_statistics, set_summaries
from experiments.method_shortlist import EXPERIMENT as SHORTLIST
from experiments.parallel import scope_data
from experiments.runner import fit_methods
from reporting.plots import plot_marginal_summaries

N_PERMUTATIONS = 20
PERMUTATION_BATCH = 7  # permutations scored together (memory: 6 statistics × batch × columns)
CORES = 90
EXPERIMENT = replace(SHORTLIST, name="marginal_summaries", workers=12)
# Histogram bins of the per-feature effects: [0, 1e-9), then 40 log-spaced bins per decade up to 1
HISTOGRAM_EDGES = np.concatenate(([0.], np.logspace(-9, 0, 361)))


def effect_histogram(effects):
    """Counts of the defined per-feature effects in HISTOGRAM_EDGES (all statistics lie in [0, 1]).

    Args:
        effects: Effects, any shape (NaN = undefined).

    Returns:
        Counts per bin.
    """
    values = np.clip(effects[~np.isnan(effects)], 0, 1)  # rounding can leave -1e-17 for the information
    return np.histogram(values, HISTOGRAM_EDGES)[0]


def cohort_tables(dataset, experiment):
    """Summaries of every statistic and method on one cohort's full data, the agreement between statistics, and
    histograms of the per-feature effects on the real labels and on the permutations.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (methods, seed, threads).

    Returns:
        Summary rows, agreement rows, histogram rows.
    """
    data, scope, train, _, _ = scope_data(dataset, -1, experiment)
    rng = np.random.default_rng(experiment.seed)
    permutations = np.array([rng.permutation(data.y) for _ in range(N_PERMUTATIONS + 1)])
    null_check, shuffles = permutations[0], permutations[1:]
    summaries, agreement, histograms = [], [], []
    for method in experiment.methods:
        start = time.time()
        # Full-data feature set of the method (partition from the cache)
        Z = fit_methods(data, scope, train, replace(experiment, methods=(method,)))[method]["Z"]
        test = marginal_statistics(Z, experiment.workers)
        effects, p = test(np.vstack((data.y, null_check)))
        batches = [test(batch, p_values=False)[0]
                   for batch in np.array_split(shuffles, -(-N_PERMUTATIONS // PERMUTATION_BATCH))]
        for name in MARGINAL_STATISTICS:
            shuffled = np.vstack([batch[name] for batch in batches])
            real = set_summaries(effects[name][0], shuffled, p[name][0])
            check = set_summaries(effects[name][1], shuffled, p[name][1])
            summaries.append(dict(dataset=dataset, method=method.name, statistic=name, n_samples=len(data.y),
                                  n_cases=int(data.y.sum()), n_columns=Z.shape[1], **real,
                                  null_check_z=check["density"] / real["density_null_sd"],
                                  null_check_nonnull_share=check["nonnull_share"]))
            # Distribution of the effects; the permuted-label histogram is the mean over the permutations
            for labels, counts in (("real", effect_histogram(effects[name][0])),
                                   ("permuted", effect_histogram(shuffled) / N_PERMUTATIONS)):
                histograms += [dict(dataset=dataset, method=method.name, statistic=name, labels=labels, bin=b,
                                    bin_low=HISTOGRAM_EDGES[b], count=count)
                               for b, count in enumerate(counts) if count > 0]
        # Agreement of the per-feature effects on the real labels, over columns where both are defined
        for first, second in combinations(MARGINAL_STATISTICS, 2):
            a, b = effects[first][0], effects[second][0]
            both = ~np.isnan(a) & ~np.isnan(b)
            agreement.append(dict(dataset=dataset, method=method.name, first=first, second=second,
                                  spearman=spearmanr(a[both], b[both]).statistic))
        print(f"{dataset} {method.name}: {Z.shape[1]} columns, {time.time() - start:.0f} s", flush=True)
    return summaries, agreement, histograms


def run(experiment, datasets, processes):
    """Score every cohort (one process each) and write the summary, null-check and agreement tables.

    Args:
        experiment: The Experiment.
        datasets: Cohorts to run.
        processes: Cohorts scored at once.
    """
    worker = replace(experiment, workers=max(1, CORES // processes))
    with ProcessPoolExecutor(processes) as pool:
        results = list(pool.map(cohort_tables, datasets, [worker] * len(datasets)))
    summaries = pd.DataFrame([row for rows, _, _ in results for row in rows])
    experiment.tables.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(experiment.tables / "set_summaries.csv", index=False)
    summaries[["dataset", "method", "statistic", "density_null_sd", "null_check_z", "null_check_nonnull_share"]].to_csv(
        experiment.tables / "null_check.csv", index=False)
    pd.DataFrame([row for _, rows, _ in results for row in rows]).to_csv(
        experiment.tables / "statistic_agreement.csv", index=False)
    pd.DataFrame([row for _, _, rows in results for row in rows]).to_csv(
        experiment.tables / "effect_histograms.csv.gz", index=False)


def main():
    """Command line: score the cohorts (unless --plot-only), then draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(REAL_DATASETS), help="Cohorts (default: all 16).")
    parser.add_argument("--processes", type=int, default=6, help="Cohorts scored at once.")
    parser.add_argument("--plot-only", action="store_true", help="Redraw figures from saved tables.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, datasets=tuple(args.datasets))
    if not args.plot_only:
        run(experiment, args.datasets, min(args.processes, len(args.datasets)))
    plot_marginal_summaries(experiment, pd.read_csv(experiment.tables / "set_summaries.csv"),
                            pd.read_csv(experiment.tables / "statistic_agreement.csv"),
                            pd.read_csv(experiment.tables / "effect_histograms.csv.gz"))


if __name__ == "__main__":
    main()
