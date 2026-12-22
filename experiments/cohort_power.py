"""E24: power of the baselines and of TreeBH 2-level against genes that replicate in other cohorts of the same disease.

A discovery is one gene. One cohort is left out; a gene is true if at least two of the other cohorts show it in the
same direction (BY at FDR 10% on Fisher's partial conjunction of their exact one-sided Mann-Whitney p-values, no
clusters involved). Every method runs on the left-out cohort, and its discoveries are scored by recall and FDP against
that list. E23 is the same experiment with AdaFilter's list, which is kept as the comparison.

Two steps: cohort_task tests one cohort and saves its p-values and discoveries (E23's tables/parts); score_task scores one
left-out cohort against the others.

Spec: docs/research_log.md, E23 and E24; definitions: docs/stages/3_test.md, "Power across cohorts (E23, E24)".
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import argparse
import gzip
import time

import numpy as np
import pandas as pd

from datasets.catalog import POWER_COHORTS
from datasets.loading import INPUTS, load
from evaluation.correction import (fisher_replicated_direction, label_permutations, non_repeatable_share,
                                   recall_and_fdp, replicated_direction)
from experiments import grouped_testing
from experiments.discovery_redundancy import LABELS, SBJ
from experiments.global_null import ALPHA, N_SHUFFLES, SEED
from experiments.grouped_testing import LINKAGE, RANDOM, TESTS, TWO_LEVEL, compare, prepare_cohort
from experiments.nested_prediction import CORES
from methods.correction import kept_gene_mask, simes, step_up, tree_bh, tree_bh_2_level
from methods.preprocessing import prevalence_filter
from methods.statistical_tests import (EXACT_MAX_NONZERO, mann_whitney_exact, mann_whitney_one_sided, pooled_ranks,
                                       two_part_exact)
from reporting.plots import plot_power, plot_power_against_burst, plot_power_error_curve

METHODS = tuple(LABELS)  # TWO_LEVEL ones with TreeBH 2-level, the others with TreeBH (Identity: BH)
LEVELS = (.01, .05, ALPHA, .20)
MW = "Mann-Whitney"
MIN_SAMPLES, MIN_CLASS, MIN_DISCOVERIES = 100, 40, 1000  # entry rule of a cohort (BH, Mann-Whitney, q = 0.10)
MIN_TRUE = 100  # fewest genes of a usable true list
N_CHECK = 100  # label shuffles of the null checks
MARGIN = (.90, 1.10)  # recall ratios that count as similar power
MAIN, E23_LIST = "Fisher BY 10%", "AdaFilter 10%"
EXPERIMENT = replace(grouped_testing.EXPERIMENT, name="cohort_power_fisher")
PARTS = replace(EXPERIMENT, name="cohort_power").tables / "parts"  # step 1 is shared with E23


def discoveries(p, groups, sizes, parents, q):
    """Genes found by TreeBH, or by TreeBH 2-level if the clusters have parents.

    Args:
        p: P-value per gene.
        groups, sizes: Cluster per gene, genes per cluster.
        parents: (bacterium per cluster, clusters per bacterium), or None for one level.
        q: Target level.

    Returns:
        Boolean mask over the genes.
    """
    order = np.flatnonzero(p <= q)  # genes above q can neither be kept nor give a cluster a Simes p-value of at most q
    order = order[np.argsort(p[order])]
    P = simes(p, order, groups, sizes)
    if parents is None:
        hits = step_up(P, q)
        selected = np.zeros(len(sizes), dtype=bool)
        selected[hits] = True
        kept = tree_bh(p, order, groups, sizes, selected, np.full(len(sizes), q * len(hits) / len(sizes)))
    else:
        kept = tree_bh_2_level(p, order, groups, sizes, P, *parents, q)[-1]
    return kept_gene_mask(order, groups, sizes, kept)


def cohort_task(disease, dataset, experiment):
    """Step 1: test one cohort and save what the scoring needs. A cohort that fails the entry rule stops before any
    clustering is fitted.

    Args:
        disease: Disease name.
        dataset: Dataset name.
        experiment: The Experiment (prevalence settings, threads).

    Returns:
        Dict describing the cohort: samples, cases, genes, share of genes without an exact p-value, BH discoveries,
        and whether it enters.
    """
    start = time.time()
    data = load(dataset)
    y = np.asarray(data.y)
    kept = prevalence_filter(data.X, experiment.prevalence, experiment.min_samples)
    X, axes = data.X[:, kept].tocsr(), data.feature_axes[kept]
    n_nonzero = np.bincount(X.indices, minlength=X.shape[1])
    # Label rows: the real labels, then the first shuffles of E20b; the exact tests take them in one pass
    Y = np.vstack([y, label_permutations(data.y, dataset + "/full_data", N_SHUFFLES, SEED)[:N_CHECK]])
    p, *p_shuffled = mann_whitney_exact(X, workers=experiment.workers)(Y)
    n_found = len(step_up(p, ALPHA))
    enters = len(y) >= MIN_SAMPLES and min(y.sum(), (1 - y).sum()) >= MIN_CLASS and n_found >= MIN_DISCOVERIES
    cohort = dict(disease=disease, dataset=dataset, samples=len(y), cases=int(y.sum()), genes=X.shape[1],
                  share_not_exact=np.mean(n_nonzero > EXACT_MAX_NONZERO), bh_discoveries=n_found, enters=enters)
    if enters:
        _, _, groupings, parents = prepare_cohort(dataset, experiment)
        find = lambda values, q: [discoveries(values, *groupings[name], parents.get(name), q) for name in METHODS]
        p_two_part = two_part_exact(X, workers=experiment.workers)(y)[0]
        found = np.stack([[find(values, q) for q in LEVELS] for values in (p, p_two_part)])  # in the order of TESTS
        found_shuffled = np.stack([find(values, ALPHA) for values in p_shuffled])
        # Direction: the sign of the cases' rank sum minus its null mean
        direction, *direction_shuffled = np.sign(pooled_ranks(X, experiment.workers)[0].T
                                                 @ (Y - y.mean()).T).T.astype(np.int8)
        one_sided = mann_whitney_one_sided(X, workers=experiment.workers)(Y)
        # Genes are matched across cohorts by the hash of "bacterium|gene"
        bacteria, genes = [np.array(gzip.open(INPUTS / dataset / f"{axis}.txt.gz", "rt").read().split(), dtype=object)
                           for axis in ("bacteria", "genes")]
        gene_ids = pd.util.hash_array(bacteria[axes[:, 0]] + "|" + genes[axes[:, 1]])
        assert len(np.unique(gene_ids)) == len(gene_ids), f"{dataset}: two genes share one id"
        np.save(PARTS / f"{dataset}_shuffled.npy", one_sided[:, 1:].astype(np.float32))
        np.savez(PARTS / f"{dataset}.npz", gene_ids=gene_ids, bacteria=np.unique(axes[:, 0], return_inverse=True)[1],
                 samples=len(y), dense=n_nonzero > EXACT_MAX_NONZERO, one_sided=one_sided[:, 0],
                 p=p, direction=direction, direction_shuffled=np.stack(direction_shuffled),
                 found=np.packbits(found, axis=-1), found_shuffled=np.packbits(found_shuffled, axis=-1))
    pd.DataFrame([cohort]).to_csv(PARTS / f"{dataset}.csv", index=False)  # last: marks the cohort as done
    print(f"{dataset}: {n_found:,} BH discoveries, {'enters' if enters else 'LEFT OUT'}, {time.time() - start:.0f} s",
          flush=True)
    return cohort


def load_cohort(dataset):
    """The saved arrays of one cohort (step 1), with the discovery masks unpacked.

    Args:
        dataset: Dataset name.

    Returns:
        Dict of arrays; found is tests × LEVELS × METHODS × genes, found_shuffled shuffles × METHODS × genes.
    """
    with np.load(PARTS / f"{dataset}.npz") as saved:
        cohort = dict(saved)
    for key in ("found", "found_shuffled"):
        cohort[key] = np.unpackbits(cohort[key], axis=-1, count=len(cohort["gene_ids"])).astype(bool)
    return cohort


def true_lists(upper, lower, votes):
    """Every definition of the true genes: the main one, its sensitivities, the list of E23, and the rule "discovered in
    at least two other cohorts" with each method making the discoveries.

    Args:
        upper, lower: One-sided p-values of the other cohorts, genes × cohorts, NaN where not tested.
        votes: Direction of the genes each method finds in the other cohorts (0 = not found), METHODS × genes × cohorts.

    Returns:
        Dict name -> +1, -1 or 0 per gene.
    """
    lists = {f"Fisher BY {alpha:.0%}": fisher_replicated_direction(upper, lower, alpha) for alpha in (ALPHA, .05, .20)}
    lists[E23_LIST] = replicated_direction(upper, lower, ALPHA)
    for name, vote in zip(METHODS, votes):
        lists[f"At least 2 cohorts, {name}"] = (np.sum(vote > 0, axis=1) >= 2).astype(int) - (np.sum(vote < 0, axis=1) >= 2)
    return lists


def left_out_evidence(dataset, others):
    """One left-out cohort, the evidence of the other cohorts on its genes, and every list of true genes.

    Args:
        dataset: The left-out cohort.
        others: The other cohorts of the disease.

    Returns:
        cohort (its saved arrays), aligned (puts one array per other cohort in the gene order of the left-out one),
        upper and lower (one-sided p-values of the others, genes × cohorts), checkable (genes at least two others test),
        weights (one per other cohort), lists (name -> true direction per gene), exact (genes with exact p-values).
    """
    cohort, references = load_cohort(dataset), [load_cohort(other) for other in others]
    positions = [pd.Index(reference["gene_ids"]).get_indexer(cohort["gene_ids"]) for reference in references]
    aligned = lambda values, missing: np.stack([np.where(position >= 0, value[..., position], missing)
                                                for value, position in zip(values, positions)], axis=-1)
    upper, lower = aligned([reference["one_sided"] for reference in references], np.nan)
    checkable = np.sum(~np.isnan(upper), axis=1) >= 2
    weights = np.sqrt([reference["samples"] for reference in references])
    votes = aligned([reference["found"][0, LEVELS.index(ALPHA)] * reference["direction"] for reference in references], 0)
    lists = true_lists(upper, lower, votes)
    # Without the genes that have no exact p-value in some cohort of the disease
    exact = ~(cohort["dense"] | aligned([reference["dense"] for reference in references], False).any(axis=1))
    lists[f"{MAIN}, exact genes only"] = np.zeros(len(exact), dtype=int)
    lists[f"{MAIN}, exact genes only"][exact] = fisher_replicated_direction(upper[exact], lower[exact], ALPHA)
    return cohort, aligned, upper, lower, checkable, weights, lists, exact


def score_task(disease, dataset, others):
    """Step 2: score every method on one left-out cohort.

    Args:
        disease: Disease name.
        dataset: The left-out cohort.
        others: The other cohorts of the disease.

    Returns:
        scores (one row per true list, test, q and method), null (one row per check and shuffle).
    """
    start = time.time()
    cohort, aligned, upper, lower, checkable, weights, lists, exact = left_out_evidence(dataset, others)
    n_genes, direction, blocks = len(cohort["gene_ids"]), cohort["direction"], cohort["bacteria"]
    p_same = np.where((direction > 0)[:, None], upper, lower)
    by_p = np.lexsort((np.random.default_rng(SEED).random(n_genes), cohort["p"]))  # random order within ties
    rows = []
    for list_name, true_direction in lists.items():
        genes = exact if list_name.endswith("only") else np.ones(n_genes, dtype=bool)
        n_true = np.count_nonzero(true_direction)
        for t, test in enumerate(TESTS):
            for level, q in enumerate(LEVELS):
                if list_name != MAIN and (test != MW or q != ALPHA):
                    continue
                for name, mask in zip(METHODS, cohort["found"][t, level] & genes):
                    recall, fdp = recall_and_fdp(mask, direction, true_direction, checkable)
                    recall_block, fdp_block = recall_and_fdp(mask, direction, true_direction, checkable, blocks)
                    row = dict(disease=disease, dataset=dataset, true_list=list_name, n_true=n_true, test=test, q=q,
                               method=name, discoveries=mask.sum(), checkable=np.sum(mask & checkable), recall=recall,
                               fdp=fdp, recall_per_bacterium=recall_block, fdp_per_bacterium=fdp_block,
                               non_repeatable=np.minimum(1, non_repeatable_share(p_same[mask], weights)),
                               # A random list of the same length, each gene with its own direction
                               chance_recall=mask.mean() * np.sum(direction[true_direction != 0]
                                                                  == true_direction[true_direction != 0]) / max(1, n_true))
                    if test == MW and list_name == MAIN:  # the BH ranking cut at the same length
                        same_length = np.zeros(n_genes, dtype=bool)
                        same_length[by_p[:mask.sum()]] = True
                        row["recall_same_length"], row["fdp_same_length"] = recall_and_fdp(same_length, direction,
                                                                                           true_direction, checkable)
                    rows.append(row)

    # Null checks: every other cohort but one shuffled (list size), all shuffled (direction), left-out one shuffled
    memory_maps = [np.load(PARTS / f"{other}_shuffled.npy", mmap_mode="r") for other in others]
    found = cohort["found"][0, LEVELS.index(ALPHA)]
    null = []
    for shuffle in range(N_CHECK):
        upper_null, lower_null = aligned([saved[:, shuffle] for saved in memory_maps], np.nan).astype(float)
        for real, other in enumerate(others):
            U, L = upper_null.copy(), lower_null.copy()
            U[:, real], L[:, real] = upper[:, real], lower[:, real]
            null.append(dict(check="true genes, one cohort real", unit=other, shuffle=shuffle,
                             value=np.count_nonzero(fisher_replicated_direction(U, L, ALPHA))))
        p_null = np.where((direction > 0)[:, None], upper_null, lower_null)
        for m, name in enumerate(METHODS):
            null.append(dict(check="non-repeatable share, others shuffled", unit=name, shuffle=shuffle,
                             value=non_repeatable_share(p_null[found[m]], weights)))
            recall = recall_and_fdp(cohort["found_shuffled"][shuffle, m], cohort["direction_shuffled"][shuffle],
                                    lists[MAIN], checkable)[0]
            null.append(dict(check="recall, left-out cohort shuffled", unit=name, shuffle=shuffle, value=recall))
    print(f"{dataset}: scored, {np.count_nonzero(lists[MAIN]):,} true genes, {time.time() - start:.0f} s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(null).assign(disease=disease, dataset=dataset)


def ratio_interval(values, baseline, n_boot=10000):
    """Ratio of two means over the cohorts with its 90% bootstrap interval (cohorts resampled).

    Args:
        values, baseline: One value per cohort, paired.
        n_boot: Bootstrap samples.

    Returns:
        ratio, lower bound, upper bound.
    """
    draws = np.random.default_rng(SEED).integers(0, len(values), (n_boot, len(values)))
    with np.errstate(invalid="ignore", divide="ignore"):  # undefined if the baseline finds no true gene
        ratios = values[draws].mean(axis=1) / baseline[draws].mean(axis=1)
        return values.mean() / baseline.mean(), *np.quantile(ratios, [.05, .95])


def decide(view, scores, baseline, methods, recall="recall", fdp="fdp"):
    """Power and error of the methods relative to one baseline (the pre-specified decision rule).

    Args:
        view: Name of the analysis (main, or a sensitivity).
        scores: Rows of one true list, test and q.
        baseline: Method name.
        methods: The methods compared with it.
        recall, fdp: Columns to use.

    Returns:
        DataFrame, one row per method: recall ratio with its interval, adjusted p-values, the two results.
    """
    recalls, fdps, shares = [scores.pivot(index="dataset", columns="method", values=value)
                             for value in (recall, fdp, "non_repeatable")]
    difference = lambda wide: wide[list(methods)].sub(wide[baseline], axis=0)
    tested = compare([(kind, view, baseline, difference(wide)) for kind, wide in (("recall", recalls), ("fdp", fdps))])
    rows = []
    for method in methods:
        power, error = [tested[tested.rule.eq(kind) & tested.method.eq(method)].iloc[0] for kind in ("recall", "fdp")]
        ratio, low, high = ratio_interval(recalls[method].to_numpy(), recalls[baseline].to_numpy())
        significant = power.adjusted_p < .05 and not MARGIN[0] <= ratio <= MARGIN[1]
        similar = MARGIN[0] <= low and high <= MARGIN[1]
        share_difference = (shares[method] - shares[baseline]).mean()
        agrees = share_difference * error.mean_difference > 0
        rows.append(dict(
            view=view, method=method, baseline=baseline, n_cohorts=len(recalls), mean_recall=recalls[method].mean(),
            recall_ratio=ratio, low=low, high=high, median_cohort_ratio=(recalls[method] / recalls[baseline]).median(),
            cohorts_lower=power.cohorts_lower, recall_p=power.adjusted_p,
            power=("less" if ratio < 1 else "more") if significant else "similar" if similar else "undecided",
            mean_fdp=fdps[method].mean(), fdp_difference=error.mean_difference, fdp_p=error.adjusted_p,
            share_difference=share_difference,
            error=error.result if error.result != "no difference" and agrees else "undecided"))
    return pd.DataFrame(rows)


def all_decisions(scores):
    """The main analysis, the comparison with random clusters, the two-part test, the other levels and every
    sensitivity.

    Args:
        scores: Output of score_task for all left-out cohorts, true lists with fewer than MIN_TRUE genes removed.

    Returns:
        DataFrame, the rows of decide for every view.
    """
    others, ours = [name for name in METHODS if name != "Identity"], (LINKAGE, SBJ)
    at = lambda true_list=MAIN, test=MW, q=ALPHA: scores[scores.true_list.eq(true_list) & scores.test.eq(test)
                                                         & scores.q.eq(q)]
    views = [("main", at(), {}), ("two-part test", at(test="two-part"), {}),
             *([("each bacterium once", at(), dict(recall="recall_per_bacterium", fdp="fdp_per_bacterium"))]
               if "recall_per_bacterium" in scores else []),  # no meaning for larger units than genes
             *[(f"q = {q}", at(q=q), {}) for q in LEVELS if q != ALPHA],
             *[(disease, at()[at().disease.eq(disease)], {}) for disease in at().disease.unique()],
             *[(true_list, at(true_list), {}) for true_list in scores.true_list.unique() if true_list != MAIN]]
    tables = [decide(view, part, baseline, methods, **columns) for view, part, columns in views if part.dataset.nunique() > 1
              for baseline, methods in (("Identity", others), (RANDOM, ours))]
    return pd.concat(tables, ignore_index=True)


def final_results(decisions):
    """The main results after the sensitivity checks (other true lists, each disease, each bacterium once): a result
    that flips in any of them becomes undecided. Less or more power flips if a recall ratio is on the other side of 1,
    similar power if a ratio leaves MARGIN, lower or higher error if the FDP difference changes sign. The list of E23 is
    a comparison, not a check.

    Args:
        decisions: Output of all_decisions.

    Returns:
        The main rows, with the range of the recall ratio over the checks and the final results.
    """
    checks = decisions[~decisions["view"].isin(["main", "two-part test", E23_LIST]) & ~decisions["view"].str.startswith("q =")]
    rows = []
    for _, row in decisions[decisions["view"].eq("main")].iterrows():
        part = checks[checks.method.eq(row.method) & checks.baseline.eq(row.baseline)].dropna(subset="recall_ratio")
        ratio, fdp = part.recall_ratio, part.fdp_difference
        power_flips = dict(less=ratio > 1, more=ratio < 1, similar=~ratio.between(*MARGIN)).get(row.power, ratio.isna())
        error_flips = dict(lower=fdp > 0, higher=fdp < 0).get(row.error, fdp.isna() & False)
        rows.append(dict(**row, n_checks=len(part), lowest_ratio=ratio.min(), highest_ratio=ratio.max(),
                         power_flips="; ".join(part["view"][power_flips]), error_flips="; ".join(part["view"][error_flips]),
                         final_power="undecided" if power_flips.any() else row.power,
                         final_error="undecided" if error_flips.any() else row.error))
    return pd.DataFrame(rows)


def equal_length(scores):
    """Every method against the BH ranking cut at the method's own number of discoveries (main analysis).

    Args:
        scores: As in all_decisions.

    Returns:
        DataFrame, the rows of compare for recall and FDP.
    """
    main = scores[scores.true_list.eq(MAIN) & scores.test.eq(MW) & scores.q.eq(ALPHA) & scores.method.ne("Identity")]
    return compare([(kind, MW, "BH, same length",
                     main.assign(d=main[kind] - main[f"{kind}_same_length"]).pivot(index="dataset", columns="method", values="d"))
                    for kind in ("recall", "fdp")])


def null_summary(null, scores):
    """The three null checks per left-out cohort.

    Args:
        null: Rows of the null checks.
        scores: Rows of the scores (for the size of the true list).

    Returns:
        DataFrame, one row per cohort, check and unit (other cohort or method): mean, 95% quantile and, for the list
        size, the real size.
    """
    summary = null.groupby(["disease", "dataset", "check", "unit"], sort=False).value.agg(
        mean="mean", sd="std", q95=lambda v: v.quantile(.95)).reset_index()
    sizes = scores[scores.true_list.eq(MAIN)].drop_duplicates("dataset").set_index("dataset").n_true
    summary["n_true"] = summary.dataset.map(sizes).where(summary.check.str.startswith("true genes"))
    return summary


def main():
    """Command line: step 1 for the missing cohorts, step 2 for every left-out cohort, then the decisions and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=[c for cohorts in POWER_COHORTS.values() for c in cohorts])
    parser.add_argument("--processes", type=int, default=6, help="Cohorts tested at once.")
    parser.add_argument("--plot-only", action="store_true", help="Decide and redraw from the saved scores.")
    parser.add_argument("--pilot", action="store_true", help="Write to the pilot folder.")
    args = parser.parse_args()
    experiment = replace(EXPERIMENT, name=f"{EXPERIMENT.name}_pilot" if args.pilot else EXPERIMENT.name)
    for folder in (PARTS, experiment.tables):
        folder.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        worker = replace(experiment, workers=CORES // args.processes)
        with ProcessPoolExecutor(args.processes, max_tasks_per_child=1) as pool:
            futures = [pool.submit(cohort_task, disease, dataset, worker) for disease, cohorts in POWER_COHORTS.items()
                       for dataset in cohorts if dataset in args.datasets and not (PARTS / f"{dataset}.csv").exists()]
            for future in as_completed(futures):
                future.result()
        cohorts = pd.concat([pd.read_csv(PARTS / f"{dataset}.csv") for dataset in args.datasets], ignore_index=True)
        cohorts.to_csv(experiment.tables / "cohorts.csv", index=False)
        entered = cohorts[cohorts.enters].groupby("disease", sort=False).dataset.agg(list)
        with ProcessPoolExecutor(CORES // 4, max_tasks_per_child=1) as pool:
            futures = [pool.submit(score_task, disease, dataset, [other for other in names if other != dataset])
                       for disease, names in entered.items() if len(names) >= 3 for dataset in names]
            scores, null = [pd.concat(tables, ignore_index=True) for tables in zip(*[f.result() for f in futures])]
        scores.to_csv(experiment.tables / "scores.csv", index=False)
        null.to_csv(experiment.tables / "null_checks.csv.gz", index=False)

    scores, null = pd.read_csv(experiment.tables / "scores.csv"), pd.read_csv(experiment.tables / "null_checks.csv.gz")
    checked = null_summary(null, scores)
    # A left-out cohort needs a true list of at least MIN_TRUE genes that is longer than chance makes it
    sizes = checked[checked.n_true.notna()].groupby("dataset").agg(n_true=("n_true", "first"), chance=("q95", "max"))
    usable = sizes.index[(sizes.n_true >= MIN_TRUE) & (sizes.n_true > sizes.chance)]
    print(sizes.assign(usable=sizes.index.isin(usable)).to_string(), flush=True)
    kept = scores[scores.dataset.isin(usable) & (scores.n_true >= MIN_TRUE)]
    decisions, same_length = all_decisions(kept), equal_length(kept)
    final = final_results(decisions)
    for name, table in {"null_summary": checked, "decisions": decisions, "final_results": final,
                        "equal_length": same_length}.items():
        table.to_csv(experiment.tables / f"{name}.csv", index=False)
    pd.set_option("display.width", 280, "display.max_columns", 40)
    print(final.round(3).to_string(index=False), flush=True)
    print(same_length.round(3).to_string(index=False), flush=True)

    main_scores = kept[kept.true_list.eq(MAIN)]
    burst = pd.read_csv(grouped_testing.EXPERIMENT.tables / "null_counts.csv.gz").query("level == 'genes' and V > 0")
    burst = burst[burst.procedure.eq(np.where(burst.method.isin(TWO_LEVEL), "TreeBH 2-level", "TreeBH"))]
    plot_power(experiment, main_scores[main_scores.q.eq(ALPHA)], LABELS)
    plot_power_error_curve(experiment, main_scores, LABELS)
    plot_power_against_burst(experiment, main_scores[main_scores.q.eq(ALPHA)],
                             burst.groupby(["test", "method"]).V.mean(), LABELS)


if __name__ == "__main__":
    main()
