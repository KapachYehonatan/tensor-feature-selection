"""E20a: FDR of 56 pipelines under the global null (permuted labels on the real X).

Pipelines: feature set (Identity, Bacteria collapse, Gene collapse, signed average linkage r = 0.7, signed
Bernoulli-join - bacteria; mean aggregation, partitions fitted on all samples) × test (Mann-Whitney, pooled t, and
the exact Mann-Whitney and two-part tests of the 2026-12-14 method proposal) × correction at q = 0.10 (BH and BY on all columns; hierarchical BH on four trees). With permuted labels every column is
null, so a pipeline's FDR is P(R >= 1) over the 999 permutations. Secondary: the tail calibration of the p-values by
column prevalence; the size of the false rejections per hypothesis (V / m in columns, V_raw / p in raw features); the
JER bound (Blanchard, Neuvial & Roquain 2020, Simes template, calibrated on the permutation bank) on every discovery
set; and the claim test (each feature set against Identity on V_raw / p).

Spec: docs/research_log.md, E20a; definitions: docs/stages/3_test.md, "Global null (E20a)".
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import json
import resource
import time

import numpy as np
import pandas as pd
from scipy import sparse

from datasets.catalog import COHORTS
from datasets.loading import load
from evaluation.correction import label_permutations, p_value_cdf
from experiments import nested_pipelines
from experiments.cache import CACHE
from experiments.nested_pipelines import METHODS
from experiments.nested_prediction import CORES
from experiments.runner import fit_clusters
from methods.clustering import FeatureContext, represent
from methods.clustering.aggregation import mean
from evaluation.selection import westfall_young
from methods.correction import hierarchical_bh, jer_bound, jer_calibrate, simes_lambda, step_up
from methods.preprocessing import prevalence_filter
from methods.statistical_tests import (EXACT_MAX_NONZERO, mann_whitney, mann_whitney_exact, pooled_t_test,
                                       two_part_exact)
from reporting.plots import plot_false_rejection_tail, plot_global_null, plot_p_density, plot_qq

N_SHUFFLES, SEED, ALPHA = 999, 42, .10  # the cached shuffle protocol, so Identity MW + BY can be reproduced
BATCH = 100  # label rows per batch
COHORT_LIMIT = ALPHA + 2 * np.sqrt(ALPHA * (1 - ALPHA) / N_SHUFFLES)  # 0.119: a cohort above it counts against
THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-5)  # tail calibration
STRATA = ("< 10%", "10-50%", ">= 50%")  # share of samples in which a column is non-zero
STRATUM_EDGES = (.1, .5)
TESTS = {"Mann-Whitney": mann_whitney, "pooled t": pooled_t_test, "Mann-Whitney exact": mann_whitney_exact,
         "two-part exact": two_part_exact}
REGIONS = ("<= 200", "> 200")  # non-zero samples of a column: exact p-values up to EXACT_MAX_NONZERO
FLAT = {"BH": "bh", "BY": "by"}
CLUMP = 10  # P(V >= CLUMP): a clump of false rejections
QQ_EDGES = 10 ** np.linspace(-12, 0, 241)  # 20 per decade: the empirical CDF of the null p-values for the QQ-plot
# Hierarchical BH: tree (reported under this feature set) -> (root set, middle set or None); leaves are Identity's
TREES = {"Identity": ("Bacteria collapse", None),
         "Signed average ρ² r = 0.7": ("Bacteria collapse", "Signed average ρ² r = 0.7"),
         "Signed Bernoulli-join - bacteria": ("Bacteria collapse", "Signed Bernoulli-join - bacteria"),
         "Gene collapse": ("Gene collapse", None)}
EXPERIMENT = replace(nested_pipelines.EXPERIMENT, name="global_null")  # E18's prevalence settings: cached partitions


def positions(ids, values):
    """Column position of each value among a set's sorted column IDs.

    Args:
        ids: Sorted column IDs of a feature set.
        values: IDs to look up; every one must be a column.

    Returns:
        Positions.
    """
    found = np.searchsorted(ids, values)
    assert np.all(ids[np.minimum(found, len(ids) - 1)] == values), "a parent column is missing"
    return found


def build_tree(sets, axes, root_set, middle_set):
    """Parent array and node p-value blocks of one tree.

    The blocks list the nodes as roots, middle nodes, leaves; order puts them in breadth-first order (level by level,
    each level sorted by parent), where parents never decrease, so hierarchical_bh's sort of the parents is cheap.

    Args:
        sets: Feature set name -> (Z, ids, labels of the kept features).
        axes: Kept features × (bacterium, gene) indices.
        root_set: Set whose columns are the roots (Bacteria or Gene collapse).
        middle_set: Clustering whose multi-member clusters are the middle nodes, or None.

    Returns:
        parent (-1 for a root; in sorted node order), blocks: list of (set name, column positions), order: node
        permutation applied to the concatenated block p-values.
    """
    root_ids, leaf_ids = sets[root_set][1], sets["Identity"][1]
    axis = 0 if root_set == "Bacteria collapse" else 1
    n_roots = len(root_ids)
    leaf_parent = positions(root_ids, axes[leaf_ids, axis])
    blocks, parents = [(root_set, np.arange(n_roots))], [np.full(n_roots, -1)]
    if middle_set is not None:
        _, cluster_ids, labels = sets[middle_set]
        # Every cluster lies within one bacterium (both clusterings only join genes of one bacterium)
        bacteria = pd.Series(axes[:, 0]).groupby(labels).agg(["min", "max"])
        assert (bacteria["min"] == bacteria["max"]).all(), "a cluster spans two bacteria"
        sizes = pd.Series(labels).value_counts()
        middle = np.flatnonzero(sizes.reindex(cluster_ids).to_numpy() >= 2)  # sorted, as cluster_ids
        blocks.append((middle_set, middle))
        parents.append(positions(root_ids, bacteria["min"].reindex(cluster_ids[middle]).to_numpy()))
        # A leaf in a multi-member cluster hangs under that cluster, a singleton under its bacterium
        leaf_cluster = labels[leaf_ids]
        in_middle = sizes.reindex(leaf_cluster).to_numpy() >= 2
        leaf_parent[in_middle] = n_roots + positions(cluster_ids[middle], leaf_cluster[in_middle])
    blocks.append(("Identity", np.arange(len(leaf_ids))))
    parents.append(leaf_parent)
    parent = np.concatenate(parents)
    # Depth of every node (0 for a root), from at most two steps up the tree
    depth, ancestor = np.zeros(len(parent), dtype=int), parent.copy()
    while (ancestor >= 0).any():
        step = ancestor >= 0
        depth[step] += 1
        ancestor[step] = parent[ancestor[step]]
    # Breadth-first numbering: each level sorted by its parents' new positions
    new_position, levels = np.empty(len(parent), dtype=int), []
    for level in range(depth.max() + 1):
        nodes = np.flatnonzero(depth == level)
        key = np.where(parent[nodes] >= 0, new_position[np.maximum(parent[nodes], 0)], -1)
        nodes = nodes[np.argsort(key, kind="stable")]
        new_position[nodes] = sum(map(len, levels)) + np.arange(len(nodes))
        levels.append(nodes)
    order = np.concatenate(levels)
    return np.where(parent[order] >= 0, new_position[np.maximum(parent[order], 0)], -1), blocks, order


def calibration_strata(Z):
    """Calibration cell of each column: its prevalence stratum (share of samples in which it is non-zero) and whether
    the exact tests give it an exact p-value (at most EXACT_MAX_NONZERO non-zero samples).

    Args:
        Z: Samples × columns matrix.

    Returns:
        Cell index per column: stratum (into STRATA) + len(STRATA) × region (into REGIONS).
    """
    n_nonzero = np.asarray(Z.getnnz(axis=0))
    stratum = np.digitize(n_nonzero / Z.shape[0], STRATUM_EDGES)
    return stratum + len(STRATA) * (n_nonzero > EXACT_MAX_NONZERO)


def cohort_task(dataset, experiment):
    """Every pipeline on every label permutation of one cohort.

    Args:
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        counts (one row per pipeline and shuffle: R, V_raw, the JER bound; n_columns is m, the family size: columns, or
        nodes of a tree), calibration (one row per set, test, calibration cell and threshold: p-values at or below the
        threshold, summed over shuffles, and the number of columns), qq (per set and test: p-values at or below each QQ
        edge, over all shuffles), real (per pipeline: the discovery set on the real labels and its JER bound), tails
        (one row per set, test, cell, threshold and shuffle: the number of p-values at or below the threshold).
    """
    start = time.time()
    data = load(dataset)
    rows = np.arange(len(data.y))
    kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
    context = FeatureContext(axes=data.feature_axes[kept])
    X = data.X[:, kept].tocsr()
    Y = label_permutations(data.y, dataset + "/full_data", N_SHUFFLES, SEED)
    # The real labels as one more row (last): they join the JER calibration bank (Hemerik & Goeman 2018) and give the
    # real discovery sets; they are left out of every null summary
    Y = np.vstack([Y, np.asarray(data.y, dtype=Y.dtype)[None, :]])
    n_rows = N_SHUFFLES + 1

    # Feature sets on all samples (label-free, so fixed under every permutation) and the trees built from them
    sets = {}
    for name, (clustering, column) in METHODS.items():
        labels = fit_clusters(data, "full", rows, kept, clustering, context, experiment)[0][:, column]
        sets[name] = (*represent(X, labels, rows, mean), labels)
    trees = {name: build_tree(sets, context.axes, *levels) for name, levels in TREES.items()}
    strata = {name: calibration_strata(Z) for name, (Z, _, _) in sets.items()}
    cells = len(STRATA) * len(REGIONS)
    membership = {name: sparse.csr_matrix((np.ones(len(cell)), (np.arange(len(cell)), cell)), shape=(len(cell), cells))
                  for name, cell in strata.items()}  # columns × calibration cells

    # Raw features per column (trees: per node), for V_raw
    sizes = {name: pd.Series(labels).value_counts().reindex(ids).to_numpy() for name, (_, ids, labels) in sets.items()}
    node_sizes = {name: np.concatenate([sizes[block][columns] for block, columns in blocks])[order]
                  for name, (_, blocks, order) in trees.items()}
    n_raw = X.shape[1]

    counts, calibration, qq, real, tails = [], [], [], [], []
    for test_name, prepare in TESTS.items():
        test_start = time.time()
        tests = {name: prepare(Z, workers=experiment.workers) for name, (Z, _, _) in sets.items()}
        keys = [(name, correction) for name in sets for correction in FLAT] + [(name, "H-FDR") for name in TREES]
        R = {key: np.empty(n_rows, dtype=int) for key in keys}
        raw = {key: np.empty(n_rows, dtype=int) for key in keys}
        found = {key: [None] * n_rows for key in keys}  # p-values of each discovery set, for the JER bound
        statistics = {key: np.empty(n_rows) for key in list(sets) + [(name, "H-FDR") for name in TREES]}
        tail = {name: np.zeros((N_SHUFFLES, len(THRESHOLDS), cells), dtype=np.int64) for name in sets}
        below = {name: np.zeros(len(QQ_EDGES), dtype=np.int64) for name in sets}
        for first in range(0, n_rows, BATCH):
            P = {name: test(Y[first:first + BATCH]) for name, test in tests.items()}
            for name, p in P.items():
                # Flat corrections, the JER statistic, and the tail counts per prevalence stratum
                for row, p_row in enumerate(p):
                    shuffle = first + row
                    statistics[name][shuffle] = simes_lambda(p_row)
                    for correction, method in FLAT.items():
                        rejected = step_up(p_row, ALPHA, method)
                        R[name, correction][shuffle] = len(rejected)
                        raw[name, correction][shuffle] = sizes[name][rejected].sum()
                        found[name, correction][shuffle] = p_row[rejected]
                null = p[:max(0, N_SHUFFLES - first)]  # the permuted rows of this batch
                below[name] += p_value_cdf(null, QQ_EDGES)
                # Per permutation: null p-values at or below each threshold, per calibration cell
                for index, threshold in enumerate(THRESHOLDS):
                    tail[name][first:first + len(null), index] = np.rint((null <= threshold) @ membership[name])
            for name, (parent, blocks, order) in trees.items():
                key = (name, "H-FDR")
                nodes = np.concatenate([P[block][:, columns] for block, columns in blocks], axis=1)[:, order]
                for row, p_row in enumerate(nodes):
                    shuffle = first + row
                    statistics[key][shuffle] = simes_lambda(p_row)
                    rejected = hierarchical_bh(p_row, parent, ALPHA)
                    # Raw features of the finest discoveries: rejected nodes with no rejected child
                    finest = rejected.copy()
                    finest[parent[rejected & (parent >= 0)]] = False
                    R[key][shuffle] = rejected.sum()
                    raw[key][shuffle] = node_sizes[name][finest].sum()
                    found[key][shuffle] = p_row[rejected]

        # JER: calibrate λ on the bank (999 permutations and the real labels), then bound each discovery set
        for name, correction in keys:
            tree = correction == "H-FDR"
            m = len(trees[name][0]) if tree else sets[name][0].shape[1]
            lam = jer_calibrate(statistics[(name, "H-FDR") if tree else name], ALPHA)
            bound = [jer_bound(p_found, m, lam) for p_found in found[name, correction]]
            counts.append(pd.DataFrame(dict(dataset=dataset, method=name, test=test_name, correction=correction,
                                            n_columns=m, n_raw=n_raw, jer_lambda=lam,
                                            shuffle=np.arange(N_SHUFFLES), R=R[name, correction][:N_SHUFFLES],
                                            V_raw=raw[name, correction][:N_SHUFFLES], jer_bound=bound[:N_SHUFFLES])))
            # The real discovery set: R, its JER bound V̄, the FDP bound V̄ / R and the certified discoveries R - V̄
            R_real, bound_real = R[name, correction][-1], bound[-1]
            real.append(dict(dataset=dataset, method=name, test=test_name, correction=correction, n_columns=m,
                             n_raw=n_raw, jer_lambda=lam, R=R_real, V_raw=raw[name, correction][-1],
                             jer_bound=bound_real, jer_fdp_bound=bound_real / R_real if R_real else np.nan,
                             certified=R_real - bound_real))
        calibration += [dict(dataset=dataset, method=name, test=test_name, stratum=STRATA[cell % len(STRATA)],
                             nonzero_samples=REGIONS[cell // len(STRATA)], threshold=threshold,
                             hits=tail[name][:, index, cell].sum(), n_columns=int(np.sum(strata[name] == cell)),
                             n_shuffles=N_SHUFFLES)
                        for name in sets for index, threshold in enumerate(THRESHOLDS) for cell in range(cells)]
        tails += [pd.DataFrame(dict(dataset=dataset, method=name, test=test_name, stratum=STRATA[cell % len(STRATA)],
                                    nonzero_samples=REGIONS[cell // len(STRATA)], threshold=threshold,
                                    shuffle=np.arange(N_SHUFFLES), count=tail[name][:, index, cell]))
                  for name in sets for index, threshold in enumerate(THRESHOLDS) for cell in range(cells)
                  if np.any(strata[name] == cell)]
        qq += [pd.DataFrame(dict(dataset=dataset, method=name, test=test_name, edge=QQ_EDGES, at_or_below=below[name],
                                 total=N_SHUFFLES * sets[name][0].shape[1])) for name in sets]
        print(f"{dataset} {test_name}: {time.time() - test_start:.0f} s", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"{dataset}: {time.time() - start:.0f} s, peak {peak:.1f} GB", flush=True)
    return (pd.concat(counts, ignore_index=True), pd.DataFrame(calibration), pd.concat(qq, ignore_index=True),
            pd.DataFrame(real), pd.concat(tails, ignore_index=True))


def cached_identity_counts(dataset):
    """Identity MW + BY discovery counts of the earlier pipeline on the same 999 shuffles, if cached.

    Args:
        dataset: Dataset name.

    Returns:
        Counts per shuffle, or None.
    """
    for folder in sorted((CACHE / "shuffles" / dataset / "full").glob("Identity-*")):
        settings = json.loads((folder / "settings.json").read_text())
        method = settings["method"]
        if (method["test"] == "mann_whitney" and method["correction"] == dict(alpha=ALPHA, function="by")
                and method["selection"] == "flat" and not method["count_filtered"]
                and settings["n_shuffles"] == N_SHUFFLES and settings["seed"] == SEED
                and settings["prevalence"] == EXPERIMENT.prevalence_settings):
            return np.load(folder / "counts.npy")
    return None


def null_rates(counts):
    """Per cohort and pipeline: the share of shuffles with at least one discovery and the size of R when R >= 1.

    Args:
        counts: One row per pipeline and shuffle.

    Returns:
        DataFrame, one row per cohort and pipeline.
    """
    rates = (counts.assign(any=counts.R > 0, R_given_any=counts.R.where(counts.R > 0))
             .groupby(["dataset", "method", "test", "correction"])
             .agg(rate=("any", "mean"), median_R_given_any=("R_given_any", "median"),
                  max_R=("R", "max"), n_columns=("n_columns", "first"))
             .reset_index())
    return rates.assign(binomial_se=np.sqrt(rates.rate * (1 - rates.rate) / N_SHUFFLES))


def false_rejections(counts):
    """Per cohort and pipeline: the size of the false rejections per hypothesis and the JER bound's behaviour.

    Under the global null V = R. V / m counts columns (trees: nodes); V_raw / p counts the raw features inside them,
    over the cohort's raw features, the same denominator for every set. The JER bound fails when it claims a true
    discovery (V̄ < R); its FDP bound V̄ / R should be 1.

    Args:
        counts: One row per pipeline and shuffle.

    Returns:
        DataFrame, one row per cohort and pipeline.
    """
    table = counts.assign(share=counts.R / counts.n_columns, raw_share=counts.V_raw / counts.n_raw,
                          clump=counts.R >= CLUMP, jer_fails=counts.jer_bound < counts.R,
                          jer_fdp=(counts.jer_bound / counts.R).where(counts.R > 0))
    return (table.groupby(["dataset", "method", "test", "correction"])
            .agg(mean_V_over_m=("share", "mean"), mean_V_raw_over_p=("raw_share", "mean"),
                 p_clump=("clump", "mean"), jer_failure=("jer_fails", "mean"),
                 mean_jer_fdp_given_any=("jer_fdp", "mean"), jer_lambda=("jer_lambda", "first"))
            .reset_index().assign(jer_lambda_over_alpha=lambda table: table.jer_lambda / ALPHA))


def how_often_how_large(counts):
    """Split the mean false-rejection share into how often and how large, per cohort and pipeline:
    mean V_raw / p = P(R >= 1) × mean of V_raw / p given R >= 1 (exact, since V_raw = 0 when R = 0), with each part's
    ratio to Identity under the same test and correction.

    Args:
        counts: One row per pipeline and shuffle.

    Returns:
        DataFrame, one row per cohort and pipeline.
    """
    keys = ["dataset", "test", "correction"]
    raw_share = counts.V_raw / counts.n_raw
    table = (counts.assign(any=counts.R > 0, raw_share=raw_share, size_given_any=raw_share.where(counts.R > 0))
             .groupby(keys + ["method"])
             .agg(how_often=("any", "mean"), how_large=("size_given_any", "mean"), mean=("raw_share", "mean"))
             .reset_index())
    # Ratios to Identity under the same test and correction
    identity = table[table.method.eq("Identity")].set_index(keys)[["how_often", "how_large", "mean"]]
    joined = table.join(identity, on=keys, rsuffix="_identity")
    for part in ("how_often", "how_large", "mean"):
        table[f"{part}_ratio"] = joined[part] / joined[f"{part}_identity"]
    return table


def claim_test(rejections):
    """Each feature set against Identity on mean V_raw / p per test and correction: paired sign-flip tests over the
    cohorts with Westfall-Young adjustment (fewer false rejections = adjusted p < 0.05 and a lower mean).

    Args:
        rejections: Output of false_rejections.

    Returns:
        DataFrame, one row per test, correction and feature set.
    """
    rows = []
    for (test, correction), part in rejections.groupby(["test", "correction"]):
        wide = part.pivot(index="dataset", columns="method", values="mean_V_raw_over_p")
        others = [method for method in METHODS if method in wide and method != "Identity"]
        differences = wide[others].sub(wide["Identity"], axis=0)
        raw_p, adjusted = westfall_young(differences.to_numpy())
        for method, difference, p, p_adjusted in zip(others, differences.mean(), raw_p, adjusted):
            rows.append(dict(test=test, correction=correction, method=method, n_cohorts=len(differences),
                             mean_difference=difference, cohorts_lower=int((differences[method] < 0).sum()),
                             raw_p=p, adjusted_p=p_adjusted,
                             fewer=bool(p_adjusted < .05 and difference < 0)))
    return pd.DataFrame(rows)


def verdict(rates, column):
    """The decision rule on one per-cohort rate: mean over cohorts at most q + 2 SE, and at most one cohort above
    0.119.

    Args:
        rates: One row per cohort and pipeline.
        column: The rate (share of shuffles with a discovery, or the JER bound's failure rate).

    Returns:
        DataFrame, one row per pipeline: mean, SE, cohorts above 0.119, maximum, verdict.
    """
    table = (rates.groupby(["method", "test", "correction"])[column]
             .agg(mean="mean", sd="std", n_cohorts="size", cohorts_above=lambda rate: int(np.sum(rate > COHORT_LIMIT)),
                  max="max")
             .reset_index())
    table["se"] = table.sd / np.sqrt(table.n_cohorts)
    holds = (table["mean"] <= ALPHA + 2 * table.se) & (table.cohorts_above <= 1)
    return table.assign(verdict=np.where(holds, "holds", "fails")).drop(columns="sd")


def validity(rates, rejections):
    """The decision rule per pipeline for its FDR, P(R >= 1), and for the JER bound's failure rate.

    Args:
        rates: Output of null_rates.
        rejections: Output of false_rejections.

    Returns:
        DataFrame, one row per pipeline.
    """
    keys = ["method", "test", "correction"]
    fdr = verdict(rates, "rate").rename(columns=lambda name: name if name in keys + ["n_cohorts"] else f"fdr_{name}")
    jer = verdict(rejections, "jer_failure").drop(columns="n_cohorts")
    return fdr.merge(jer.rename(columns=lambda name: name if name in keys else f"jer_{name}"), on=keys)


def checks(counts):
    """Reproduction of the cached Identity MW + BY counts, and the root identity of hierarchical BH (a tree rejects
    something iff BH rejects something among its roots).

    Args:
        counts: One row per pipeline and shuffle.

    Returns:
        DataFrame, one row per cohort and check.
    """
    rows = []
    for dataset, part in counts.groupby("dataset"):
        def R(method, test, correction):
            """R per shuffle of one pipeline."""
            return part.loc[part.method.eq(method) & part.test.eq(test) & part.correction.eq(correction)
                            ].sort_values("shuffle").R.to_numpy()

        cached = cached_identity_counts(dataset)
        if cached is not None:
            rows.append(dict(dataset=dataset, check="Identity MW + BY equals the cache",
                             mismatches=int(np.sum(cached != R("Identity", "Mann-Whitney", "BY")))))
        for test in TESTS:
            for tree, (root_set, _) in TREES.items():
                mismatches = np.sum((R(tree, test, "H-FDR") > 0) != (R(root_set, test, "BH") > 0))
                rows.append(dict(dataset=dataset, check=f"H-FDR root identity, {tree}, {test}",
                                 mismatches=int(mismatches)))
    return pd.DataFrame(rows)


def tail_calibration(calibration):
    """κ(t): p-values at or below t over the number expected for uniform p-values, per cohort and pooled.

    Args:
        calibration: Rows of cohort_task.

    Returns:
        per_cohort, pooled (summed over cohorts) tables with a kappa column.
    """
    expected = calibration.n_shuffles * calibration.n_columns * calibration.threshold
    per_cohort = calibration.assign(kappa=calibration.hits / expected.where(expected > 0))
    pooled = (calibration.assign(expected=expected)
              .groupby(["method", "test", "stratum", "threshold"])[["hits", "expected", "n_columns"]].sum()
              .reset_index())
    return per_cohort, pooled.assign(kappa=pooled.hits / pooled.expected.where(pooled.expected > 0))


def tail_dispersion(tails, calibration):
    """Per cohort, set, test and threshold (all columns and per exact region): the mean and variance over permutations
    of N_b(t), the null p-values at or below t; κ(t) with its SE.

    Args:
        tails: Per-permutation counts per calibration cell (rows of cohort_task).
        calibration: Rows of cohort_task (for the number of columns per cell).

    Returns:
        DataFrame, one row per cohort, set, test, threshold and region ("all", "<= 200", "> 200").
    """
    keys = ["dataset", "method", "test", "threshold"]
    per_region = tails.groupby(keys + ["nonzero_samples", "shuffle"])["count"].sum().reset_index()
    per_all = per_region.groupby(keys + ["shuffle"])["count"].sum().reset_index().assign(nonzero_samples="all")
    counts = pd.concat([per_region, per_all], ignore_index=True)
    summary = counts.groupby(keys + ["nonzero_samples"])["count"].agg(["mean", "var", "size"]).reset_index()
    columns = calibration.groupby(keys + ["nonzero_samples"]).n_columns.sum().reset_index()
    columns = pd.concat([columns, columns.groupby(keys).n_columns.sum().reset_index().assign(nonzero_samples="all")])
    summary = summary.merge(columns, on=keys + ["nonzero_samples"])
    expected = summary.n_columns * summary.threshold
    return summary.assign(expected=expected, kappa=summary["mean"] / expected,
                          kappa_se=np.sqrt(summary["var"] / summary["size"]) / expected)


def tail_validity(dispersion):
    """Pre-specified tail rule: per set, test and threshold, the cohorts with κ(t) > 1 + 2 SE (all columns), counted
    where the expected total count over permutations, B m t, is at least 100. The p-values pass if at most one cohort
    exceeds at every threshold.

    Args:
        dispersion: Output of tail_dispersion.

    Returns:
        DataFrame, one row per set, test and threshold, with the verdict of the set and test.
    """
    part = dispersion[dispersion.nonzero_samples.eq("all") & (dispersion["size"] * dispersion.expected >= 100)]
    part = part.assign(exceeds=part.kappa > 1 + 2 * part.kappa_se)
    table = part.groupby(["method", "test", "threshold"]).agg(cohorts=("exceeds", "size"),
                                                               exceeding=("exceeds", "sum")).reset_index()
    passes = table.groupby(["method", "test"]).exceeding.max().le(1).rename("valid_tails").reset_index()
    return table.merge(passes, on=["method", "test"])


def main():
    """Command line: run the missing cohorts (unless --plot-only; finished ones are kept in tables/parts), then
    summarise, check and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), help="Cohorts (default: the 15).")
    parser.add_argument("--processes", type=int, default=12, help="Cohorts run at once.")
    parser.add_argument("--workers", type=int, default=None, help="Threads per process (default: CORES // processes).")
    parser.add_argument("--plot-only", action="store_true", help="Summarise and redraw from saved tables.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, name="global_null_pilot" if args.pilot else EXPERIMENT.name,
                         datasets=tuple(args.datasets))
    parts = experiment.tables / "parts"
    part_name = lambda dataset, kind: parts / f"{dataset}_{kind}.csv.gz"
    if not args.plot_only:
        parts.mkdir(parents=True, exist_ok=True)
        worker = replace(experiment, workers=args.workers or max(1, CORES // args.processes))
        pending = [dataset for dataset in args.datasets if not part_name(dataset, "qq").exists()]
        print(f"{len(pending)} cohorts to run", flush=True)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = {pool.submit(cohort_task, dataset, worker): dataset for dataset in pending}
            for future in as_completed(futures):
                counts, calibration, qq, real, tails = future.result()
                real.to_csv(part_name(futures[future], "real"), index=False)
                tails.to_csv(part_name(futures[future], "tails"), index=False)
                calibration.to_csv(part_name(futures[future], "calibration"), index=False)
                counts.to_csv(part_name(futures[future], "counts"), index=False)
                qq.to_csv(part_name(futures[future], "qq"), index=False)  # last: marks the cohort as done

    # Gather the finished cohorts, then summarise
    done = [dataset for dataset in args.datasets if part_name(dataset, "qq").exists()]
    counts = pd.concat([pd.read_csv(part_name(dataset, "counts")) for dataset in done], ignore_index=True)
    calibration = pd.concat([pd.read_csv(part_name(dataset, "calibration")) for dataset in done], ignore_index=True)
    qq = pd.concat([pd.read_csv(part_name(dataset, "qq")) for dataset in done], ignore_index=True)
    qq.to_csv(experiment.tables / "qq.csv.gz", index=False)
    real = pd.concat([pd.read_csv(part_name(dataset, "real")) for dataset in done], ignore_index=True)
    real.to_csv(experiment.tables / "real_data_jer.csv", index=False)
    counts.to_csv(experiment.tables / "null_counts.csv.gz", index=False)
    rates, (per_cohort, pooled) = null_rates(counts), tail_calibration(calibration)
    rates.to_csv(experiment.tables / "null_rates.csv", index=False)
    per_cohort.to_csv(experiment.tables / "tail_calibration.csv", index=False)
    pooled.to_csv(experiment.tables / "tail_calibration_pooled.csv", index=False)
    tails = pd.concat([pd.read_csv(part_name(dataset, "tails")) for dataset in done], ignore_index=True)
    dispersion = tail_dispersion(tails, calibration)
    dispersion.to_csv(experiment.tables / "tail_dispersion.csv", index=False)
    tail_verdicts = tail_validity(dispersion)
    tail_verdicts.to_csv(experiment.tables / "tail_validity.csv", index=False)
    rejections = false_rejections(counts)
    verdicts, checked, claims = validity(rates, rejections), checks(counts), claim_test(rejections)
    verdicts.to_csv(experiment.tables / "validity.csv", index=False)
    checked.to_csv(experiment.tables / "checks.csv", index=False)
    rejections.to_csv(experiment.tables / "false_rejections.csv", index=False)
    claims.to_csv(experiment.tables / "claim_test.csv", index=False)
    how_often_how_large(counts).to_csv(experiment.tables / "how_often_how_large.csv", index=False)
    pd.set_option("display.width", 250)
    for table in (verdicts, claims, tail_verdicts,
                  checked[checked.mismatches > 0] if (checked.mismatches > 0).any() else checked.head(0)):
        print(table.round(4).to_string(index=False), flush=True)
    print(f"checks: {len(checked)} rows, {int((checked.mismatches > 0).sum())} with mismatches", flush=True)
    plot_global_null(experiment, rates, real, pooled, list(METHODS), ALPHA, COHORT_LIMIT)
    plot_false_rejection_tail(experiment, counts[counts.correction.eq("BH")], list(METHODS), ALPHA)
    plot_qq(experiment, qq, list(METHODS))
    plot_p_density(experiment, qq, list(METHODS))


if __name__ == "__main__":
    main()
