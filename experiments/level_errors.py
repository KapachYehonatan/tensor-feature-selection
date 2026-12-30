"""E25, stage 5: error at five levels and power of the existing methods, on two designs with known truth, and the
estimators of the error compared with the counted one.

Design A: species with a true gene of E24 keep their real p-values, all other species get one joint label shuffle.
Design B: all labels shuffled, then a signal planted in 20 species (Wirbel et al. 2024): whole species, one module, or
scattered genes. Every method runs at nominal q = 0.10.

One cohort per process: python -m experiments.level_errors --datasets JoS_2022; then --summarize.
Spec: docs/research_log.md, E25, stage 4 (freeze); definitions: docs/problem_definition.md.
"""
from functools import partial
from multiprocessing import get_context
import argparse
import time

import numpy as np
import pandas as pd
from scipy import sparse

from datasets.catalog import POWER_COHORTS
from datasets.loading import load
from evaluation.correction import label_permutations
from evaluation.levels import (gene_recall, held_out_units_estimate, level_scores, mayu_estimate, recall_per_unit,
                               strict_fdp, units_hit)
from experiments import cohort_power
from experiments.global_null import ALPHA, N_SHUFFLES, SEED
from experiments.grouped_testing import LINKAGE, RANDOM, prepare_cohort, shuffle_within
from experiments.level_definitions import baseline_lists, same_data_clusters
from experiments.reference_units import EXPERIMENT, FIVE, discovery_levels, tested_genes
from methods.correction import bh_min_share, p_filter, step_up
from methods.statistical_tests import mann_whitney_exact, pooled_ranks
from reporting.plots import plot_error_by_level

N_LISTS = 48  # lists per cohort and setting, built from the first shuffles
N_ESTIMATE = 48  # further shuffles, used only by the estimators
N_ESTIMATED_LISTS = 12  # lists per setting on which the estimators are compared with the count
N_RERUNS = 24  # shuffles of the held-out units estimate, which reruns the method
ESTIMATED = ("BH", "BH, species with 10% of genes", "TreeBH species → gene", "TreeBH, SAL", "p-filter, all levels")
KINDS = ("whole species", "module", "scattered")
N_PLANTED, SCALE, PREVALENCE_SHIFT = 20, 2., .2  # Wirbel et al. 2024, their single moderate setting
SPECIES_SIZE, MIN_MODULE = (500, 5000), 20
TAILS = (1e-4, 1e-3, 1e-2, .05, .10)
FAMILIES = {"main": ("JieZ_2017", "complete"), "average linkage": ("JieZ_2017", "average"), "QinJ_2012": ("QinJ_2012", "complete")}
SETTINGS = {"A": "A: real signal,\nother species shuffled", "whole species": "B: 20 whole species planted",
            "module": "B: 20 modules planted", "scattered": "B: scattered genes\nin 20 species planted"}
LEVEL_LABELS = {"gene": "gene", "r = 0.9": "unit\nr = 0.9", "r = 0.7": "unit\nr = 0.7", "r = 0.5": "unit\nr = 0.5", "species": "species"}
DRAWN = {"BH": "o", "BH, species with 10% of genes": "s", "TreeBH species → gene": "^", "TreeBH, SAL": "D", "p-filter, all levels": "v"}
PARTS = EXPERIMENT.tables / "parts"
SHARED = {}  # the cohort's arrays, read by the forked workers


def implant(block, up, rng, scale=SCALE, shift=PREVALENCE_SHIFT, present=None):
    """Plant one signal in the genes of one block (signal implantation, Wirbel et al. 2024).

    The block is present in a sample if at least half of its genes are non-zero. A share of the samples of the other
    group that have it is exchanged with samples of the signal group that lack it, all genes together; then the values
    of the signal group are multiplied. For one gene this is the published rule.

    Args:
        block: Samples × genes, dense.
        up: Boolean mask of the samples of the group that gets the signal.
        rng: Random generator.
        scale: Abundance scaling factor.
        shift: Share of the present samples of the other group that is exchanged (prevalence shift).
        present: Boolean mask of the samples that have the block, if given (E29: a species is present if any of its genes is).

    Returns:
        The changed block (a copy).
    """
    if present is None:
        present = (block > 0).mean(axis=1) >= .5
    donors = rng.permutation(np.flatnonzero(present & ~up))
    receivers = rng.permutation(np.flatnonzero(~present & up))
    n = min(round(shift * len(donors)), len(receivers))
    order = np.arange(len(block))
    order[donors[:n]], order[receivers[:n]] = receivers[:n], donors[:n]
    planted = block[order]
    planted[up] *= scale
    return planted


def planted_genes(kind, species, modules, rng):
    """Choose the genes that carry the signal.

    Args:
        kind: One of KINDS.
        species: Species per gene.
        modules: Unit at r = 0.7 per gene.
        rng: Random generator.

    Returns:
        List of N_PLANTED gene index arrays, one per species.
    """
    sizes, module_sizes = np.bincount(species), np.bincount(modules)
    large = module_sizes[modules] >= MIN_MODULE
    eligible = np.flatnonzero((sizes >= SPECIES_SIZE[0]) & (sizes <= SPECIES_SIZE[1]) & (np.bincount(species, large) > 0))
    signals = []
    for name in rng.choice(eligible, N_PLANTED, replace=False):
        genes = np.flatnonzero(species == name)
        module = genes[modules[genes] == rng.choice(np.unique(modules[genes[large[genes]]]))]
        signals.append({"whole species": genes, "module": module,
                        "scattered": np.sort(rng.choice(genes, len(module), replace=False))}[kind])
    return signals


def planted_species(kind, index, scale=SCALE, shift=PREVALENCE_SHIFT):
    """Plant the signal of one list of design B, species by species.

    Args:
        kind: One of KINDS.
        index: Position of the label shuffle (0..N_LISTS-1).
        scale, shift: Strength of the signal (implant). The same genes and samples are drawn at every strength.

    Yields:
        Per planted species: its genes, their abundances with the signal (samples × genes), the columns that carry it, and the
        planted direction of each of these columns (1: higher in cases, -1: lower).
    """
    X, y, species = SHARED["X"], SHARED["Y"][index], SHARED["species"]
    rng = np.random.default_rng([SEED, SHARED["position"], KINDS.index(kind), index])
    for k, signal in enumerate(planted_genes(kind, species, SHARED["levels"]["main"]["r = 0.7"], rng)):
        genes = np.flatnonzero(species == species[signal[0]])
        values = X[:, genes].toarray()
        columns = np.searchsorted(genes, signal)
        groups = [columns] if kind != "scattered" else columns[:, None]
        direction = np.empty(len(columns))
        for g, group in enumerate(groups):
            cases_up = (k + g) % 2 == 0
            values[:, group] = implant(values[:, group], y == cases_up, rng, scale, shift)
            direction[np.isin(columns, group)] = 1 if cases_up else -1
        yield genes, values, columns, direction


def design_b(kind, index, scale=SCALE, shift=PREVALENCE_SHIFT, refit=True):
    """One list of design B: shuffled labels with a planted signal (planted_species).

    Args:
        kind, index, scale, shift: As in planted_species.
        refit: Refit the SAL and Random clusters of the planted species. If False, the clusters returned are those of
            the unplanted data (for runs that score no method with clusters).

    Returns:
        p-value per gene, mask of the associated genes, SAL and Random clusters refitted in the planted species, checks.
    """
    y = SHARED["Y"][index]
    p, sal, random_clusters = SHARED["P"][1 + index].copy(), SHARED["sal"].copy(), SHARED["random"].copy()
    associated, offset, effects = np.zeros(len(p), dtype=bool), len(p), []
    for genes, values, columns, direction in planted_species(kind, index, scale, shift):
        signal = genes[columns]
        Z = sparse.csc_matrix(values[:, columns])
        p[signal] = mann_whitney_exact(Z, workers=1)(y[None])[0]
        associated[signal] = True
        # Size of the planted effect, in the planted direction
        n1, n0 = y.sum(), len(y) - y.sum()
        auroc = (pooled_ranks(Z, 1)[0].T @ (y - y.mean())) / (n1 * n0) * direction
        prevalence = ((values[:, columns] > 0)[y == 1].mean(axis=0) - (values[:, columns] > 0)[y == 0].mean(axis=0)) * direction
        effects.append(np.column_stack([auroc, prevalence, p[signal] <= .01]))
        if not refit:
            continue
        # Planting changes correlations: refit the clusters of this species
        local = same_data_clusters(values, np.zeros(len(genes), dtype=int))
        sal[genes] = offset + local
        random_clusters[genes] = offset + shuffle_within(local, np.zeros(len(genes), dtype=int), index)
        offset += len(genes)
    effects = np.concatenate(effects)
    checks = dict(planted=associated.sum(), auroc_deviation=np.median(effects[:, 0]), prevalence_difference=np.median(effects[:, 1]),
                  p_below_01=effects[:, 2].mean(), unplanted=np.sum(~associated),
                  **{f"p <= {t}": np.count_nonzero(p[~associated] <= t) for t in TAILS})
    relabel = lambda clusters: np.unique(clusters, return_inverse=True)[1]
    return p, associated, relabel(sal), relabel(random_clusters), checks


def held_out_units(p, found, method, units):
    """The held-out units estimate for one method and level: the reported units keep their p-values, all others get
    shuffled ones, and the method runs again.

    Args:
        p: P-value per gene of the list.
        found: The list.
        method: Function p -> boolean mask over the genes.
        units: Unit per gene.

    Returns:
        Estimated number of false units.
    """
    reported = units_hit(found, units)
    held = reported[units]
    shuffles = SHARED["P"][1 + N_LISTS:][:N_RERUNS]
    chance = np.stack([units_hit(method(np.where(held, p, shuffled)), units) for shuffled in shuffles])
    return held_out_units_estimate(reported, chance)


def estimate_rows(p, lists, run, key, truth=None):
    """Every estimator on the lists of one p-value vector, next to the counted error if the truth is known.

    Args:
        p: P-value per gene.
        lists: Dict method -> mask.
        run: Function (method, p) -> mask.
        key: Dict of columns that identify the list.
        truth: Mask of the associated genes, or None.

    Returns:
        List of dicts.
    """
    levels, rows = SHARED["levels"]["main"], []
    for method in ESTIMATED:
        found = lists[method]
        cutoff = p[found].max() if found.any() else -1.
        for level, units in levels.items():
            R = np.count_nonzero(units_hit(found, units))
            estimates = {"held-out units (ours)": held_out_units(p, found, partial(run, method), units)}
            if method == "BH":
                chance = np.stack([units_hit(shuffled <= cutoff, units) for shuffled in SHARED["P"][1 + N_LISTS:]])
                estimates["shuffle plug-in"] = chance.sum(axis=1).mean()
                estimates["MAYU"] = mayu_estimate(units_hit(found, units), chance, np.bincount(units))
            counted = level_scores(found, truth, units)["fdp"] if truth is not None else np.nan
            rows += [dict(key, method=method, level=level, estimator=name, R=R, counted=counted, estimate=min(1, V / max(1, R)))
                     for name, V in estimates.items()]
    return rows


def list_task(task):
    """Build one list per method on one constructed (or the real) data set and score it.

    Args:
        task: (setting, index): "A", a kind of design B, "no signal", or "real" (estimates only).

    Returns:
        Tuple of row lists: errors, power, checks, estimates.
    """
    setting, index = task
    S = SHARED
    sal, random_clusters, checks = S["sal"], S["random"], None
    kept = S["kept"][S["species"]]
    if setting == "A":
        p, associated, truth, hit = np.where(kept, S["P"][0], S["P"][1 + index]), kept, S["truth"], S["hit"]
    elif setting == "real":
        p, associated = S["P"][0], None
    elif setting == "no signal":
        p, associated = S["P"][1 + index], np.zeros(len(kept), dtype=bool)
        truth = hit = associated
    else:
        p, associated, sal, random_clusters, checks = design_b(setting, index)
        truth = hit = associated
    main = S["levels"]["main"]
    run_all = lambda values: baseline_lists(values, S["species"], sal, random_clusters, main)
    lists = run_all(p)
    key = dict(dataset=S["dataset"], setting=setting, list=index)
    errors, power = [], []
    if setting != "real":
        for method, found in lists.items():
            for family, levels in S["levels"].items():
                for level, units in levels.items():
                    if family != "main" and level in ("gene", "species"):
                        continue  # the same in every family
                    scores = level_scores(found, associated, units)
                    errors.append(dict(key, method=method, family=family, level=level, R=scores["R"], V=scores["V"],
                                       fdp=scores["fdp"], redundancy=scores["redundancy"], genes=found.sum(),
                                       strict=strict_fdp(found, associated, units) if family == "main" else np.nan,
                                       held_only=level_scores(found & S["held"], associated, units)["fdp"] if family == "main" else np.nan))
            power.append(dict(key, method=method, genes=found.sum(), recall=np.sum(found & hit) / max(1, truth.sum()),
                              recall_per_species=recall_per_unit(found & hit, truth, S["species"]) if truth.any() else np.nan))
    estimates = []
    if setting == "real" or (setting != "no signal" and index < N_ESTIMATED_LISTS):
        run = lambda method, values: single_method(method, values, S["species"], sal, main)
        estimates = estimate_rows(p, lists, run, key, associated)
    return errors, power, [] if checks is None else [dict(key, **checks)], estimates


def single_method(method, p, species, sal, levels):
    """One method of ESTIMATED, equal to its list in baseline_lists (checked in the tests)."""
    if method == "BH":
        found = np.zeros(len(p), dtype=bool)
        found[step_up(p, ALPHA)] = True
        return found
    if method == "BH, species with 10% of genes":
        return bh_min_share(p, species, .10, ALPHA)
    if method == "TreeBH species → gene":
        return cohort_power.discoveries(p, species, SHARED["species_sizes"], None, ALPHA)
    if method == "TreeBH, SAL":
        parent = np.empty(sal.max() + 1, dtype=int)
        parent[sal] = species
        return cohort_power.discoveries(p, sal, np.bincount(sal), (parent, np.bincount(parent)), ALPHA)
    return p_filter(p, list(levels.values()), ALPHA)


def suffix(first):
    """File name ending of a run on other shuffles than the frozen ones (first = 0)."""
    return f"_from{first}" if first else ""


def shuffled_p_values(dataset, X, workers, first=0):
    """Exact Mann-Whitney p-values of one cohort under the real labels and the shuffles, saved for reuse.

    Args:
        dataset: Dataset name.
        X: Samples × genes.
        workers: Threads.
        first: First of the project's 999 shuffles to use.

    Returns:
        Label shuffles (shuffles × samples), p-values (row 0 real labels, then the shuffles).
    """
    y = load(dataset).y
    Y = label_permutations(y, dataset + "/full_data", N_SHUFFLES, SEED)[first:first + N_LISTS + N_ESTIMATE]
    saved = PARTS / f"{dataset}_p{suffix(first)}.npy"
    if not saved.exists():
        np.save(saved, mann_whitney_exact(X, workers=workers)(np.vstack([y, Y])))
    return Y, np.load(saved)


def prepare(dataset, workers, families=FAMILIES, first=0):
    """Fill SHARED with the arrays of one cohort: p-values (row 0 real labels, then shuffles), levels, clusters, truth.

    Args:
        dataset: Dataset name (one of FIVE).
        workers: Threads of the exact test.
        families: Families of levels to load (a pilot takes the main one only).
        first: First label shuffle.
    """
    assert dataset in FIVE, f"{dataset} is kept for goal 2"
    X, ids, species = tested_genes(dataset)
    Y, P = shuffled_p_values(dataset, X, workers, first)
    others = [name for cohorts in POWER_COHORTS.values() if dataset in cohorts for name in cohorts
              if name != dataset and (cohort_power.PARTS / f"{name}.npz").exists()]
    cohort, *_, lists, _ = cohort_power.left_out_evidence(dataset, others)
    assert np.array_equal(cohort["gene_ids"], ids) and np.allclose(cohort["p"], P[0]), "genes or p-values differ from E24"
    true_direction = lists[cohort_power.MAIN]
    groupings = prepare_cohort(dataset, EXPERIMENT)[2]
    levels, held = {}, None
    for family, (reference, method) in families.items():
        levels[family], mask = discovery_levels(ids, species, reference, method)
        held = mask if family == "main" else held
    SHARED.update(dataset=dataset, position=FIVE.index(dataset), X=X, Y=Y, P=P, species=species,
                  species_sizes=np.bincount(species), levels=levels, held=held, sal=groupings[LINKAGE][0],
                  random=groupings[RANDOM][0], truth=true_direction != 0,
                  hit=(true_direction != 0) & (true_direction == cohort["direction"]),
                  kept=np.bincount(species, true_direction != 0) > 0)


def run_cohort(dataset, processes, n_lists, settings, first=0):
    """Score all lists of one cohort and save them.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
        n_lists: Lists per setting.
        settings: Settings to run.
        first: First label shuffle; other than 0 is a check on new shuffles, saved under its own name.
    """
    start = time.time()
    pilot = n_lists < N_LISTS
    prepare(dataset, processes, {"main": FAMILIES["main"]} if pilot else FAMILIES, first)
    levels = SHARED["levels"]["main"]
    print(f"{dataset}: ready {time.time() - start:.0f} s; {len(SHARED['species']):,} genes, {SHARED['kept'].sum()} kept of "
          f"{len(SHARED['kept'])} species; in the reference {SHARED['held'].mean():.2f}; units "
          f"{ {name: int(units.max()) + 1 for name, units in levels.items()} }", flush=True)
    # The refit used after planting reproduces the cached partition
    for name in np.flatnonzero((SHARED["species_sizes"] >= 500) & (SHARED["species_sizes"] <= 1500))[:3]:
        genes = np.flatnonzero(SHARED["species"] == name)
        refit = same_data_clusters(SHARED["X"][:, genes].toarray(), np.zeros(len(genes), dtype=int))
        pairs = len(np.unique(np.column_stack([refit, SHARED["sal"][genes]]), axis=0))
        assert pairs == refit.max() + 1 == len(np.unique(SHARED["sal"][genes])), "refitted clusters differ from the cache"
    tasks = [(setting, k) for setting in settings for k in range(1 if setting == "real" else N_LISTS + N_ESTIMATE
                                                                 if setting == "no signal" and n_lists == N_LISTS else n_lists)]
    tasks.sort(key=lambda task: task[1])  # lists with estimates first
    tables = [], [], [], []
    with get_context("fork").Pool(processes) as pool:
        for done, rows in enumerate(pool.imap_unordered(list_task, tasks), 1):
            for table, part in zip(tables, rows):
                table += part
            if done % 40 == 0 or done == len(tasks):
                print(f"{dataset}: {done}/{len(tasks)} lists, {time.time() - start:.0f} s", flush=True)
    for name, table in zip(("errors", "power", "checks", "estimates"), tables):
        pd.DataFrame(table).to_csv(PARTS / f"{dataset}_{name}{'_pilot' if pilot else suffix(first)}.csv.gz", index=False)
    print(f"{dataset}: done, {time.time() - start:.0f} s", flush=True)


def cohort_means(table, columns, keys):
    """Mean over the lists of every cohort, then the mean and SE over the cohorts and the range of the cohorts.

    Args:
        table: Rows of one list each, with a dataset column.
        columns: Value column.
        keys: Grouping columns.

    Returns:
        DataFrame with mean, se, lowest, highest.
    """
    per_cohort = table.groupby([*keys, "dataset"], sort=False)[columns].mean()
    return per_cohort.groupby(keys, sort=False).agg(mean="mean", se="sem", lowest="min", highest="max").reset_index()


def summarize():
    """Tables and figure from the saved rows of the five cohorts."""
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    read = lambda name: pd.concat([pd.read_csv(PARTS / f"{dataset}_{name}.csv.gz") for dataset in FIVE], ignore_index=True)
    errors, power, checks, estimates = [read(name) for name in ("errors", "power", "checks", "estimates")]
    tables, levels = {}, list(LEVEL_LABELS)
    main_rows = errors[errors.family.eq("main")]

    # Design B: null check
    tails = [f"p <= {t}" for t in TAILS]
    tables["planted_effect"] = checks.groupby(["setting", "dataset"], sort=False)[
        ["planted", "auroc_deviation", "prevalence_difference", "p_below_01"]].mean().reset_index()
    counts = checks.groupby("dataset", sort=False)[[*tails, "unplanted"]].sum()
    tables["unplanted_p_values"] = (counts[tails].div(counts.unplanted, axis=0) / TAILS).reset_index()
    null = main_rows[main_rows.setting.eq("no signal")]
    tables["no_signal"] = cohort_means(null, "fdp", ["method", "level"]).pivot(index="method", columns="level", values="mean")[levels].join(
        cohort_means(null[null.level.eq("gene")], "fdp", ["method"]).set_index("method")[["se", "highest"]]).reset_index()

    # Error at every level, and the reading rule
    scored = main_rows[main_rows.setting.ne("no signal")]
    summary = cohort_means(scored, "fdp", ["setting", "method", "level"]).rename(columns={"mean": "fdr"})
    summary["holds"] = summary.fdr <= ALPHA + 2 * summary.se
    summary["p_exceeds"] = cohort_means(scored.assign(above=scored.fdp > ALPHA), "above", ["setting", "method", "level"])["mean"]
    summary["genes_per_unit"] = cohort_means(scored, "redundancy", ["setting", "method", "level"])["mean"]
    summary["strict_fdr"] = cohort_means(scored, "strict", ["setting", "method", "level"])["mean"]
    tables["error_by_level"] = summary
    recall = cohort_means(power[power.setting.ne("no signal")], "recall", ["setting", "method"]).rename(columns={"mean": "recall"})
    by_species = cohort_means(power[power.setting.ne("no signal")], "recall_per_species", ["setting", "method"])["mean"]
    tables["power"] = recall.assign(recall_per_species=by_species, genes=cohort_means(
        power[power.setting.ne("no signal")], "genes", ["setting", "method"])["mean"])

    # Recall per cohort minus that of TreeBH species → gene (design B: mean of the three kinds)
    by_design = power[power.setting.ne("no signal")].assign(design=lambda t: np.where(t.setting.eq("A"), "A", "B"))
    by_design = by_design.groupby(["design", "method", "dataset", "setting"]).recall.mean().groupby(["design", "method", "dataset"]).mean().unstack("dataset")
    difference = by_design - by_design.loc[(slice(None), "TreeBH species → gene"), :].droplevel("method").reindex(by_design.index, level="design")
    tables["recall_paired"] = difference.assign(mean=difference.mean(axis=1), se=difference.sem(axis=1)).reset_index()

    # The one table: error at every level and power, designs A and B
    wide = summary.assign(cell=summary.fdr.map("{:.2f}".format) + np.where(summary.holds, "", "*")).pivot(
        index="method", columns=["setting", "level"], values="cell")
    wide = wide[[(setting, level) for setting in SETTINGS for level in levels]]
    worst = summary.groupby(["method", "setting"]).fdr.max().unstack()[list(SETTINGS)]
    recalls = tables["power"].pivot(index="method", columns="setting", values="recall")[list(SETTINGS)]
    order = list(dict.fromkeys(errors.method))
    overall = pd.DataFrame({**{f"worst {s}": worst[s] for s in SETTINGS}, **{f"recall {s}": recalls[s] for s in SETTINGS},
                            "recall B": recalls[list(KINDS)].mean(axis=1), "failing": summary[~summary.holds].groupby("method").size(),
                            "holds at all levels": summary.groupby("method").holds.all()}).loc[order]
    overall["failing"] = overall.failing.fillna(0).astype(int)
    tables["overall"] = overall.reset_index(names="method")

    # Sensitivity: other units, genes held by the reference only, strict false units, each species counted once
    middle = [level for level in levels if level not in ("gene", "species")]
    views = {"main": scored.fdp, "held genes only": scored.held_only, "strict false units": scored.strict}
    rows = {name: cohort_means(scored.assign(v=values), "v", ["setting", "method", "level"]) for name, values in views.items()}
    ends = rows["main"][~rows["main"].level.isin(middle)]
    for family in ("average linkage", "QinJ_2012"):
        part = errors[errors.family.eq(family) & errors.setting.ne("no signal")]
        rows[family] = pd.concat([ends, cohort_means(part, "fdp", ["setting", "method", "level"])], ignore_index=True)
    sensitivity = pd.concat([row.assign(units=name, holds=row["mean"] <= ALPHA + 2 * row.se) for name, row in rows.items()])
    tables["sensitivity"] = sensitivity
    tables["sensitivity_worst"] = sensitivity.groupby(["units", "method"], sort=False).agg(worst=("mean", "max"), holds=("holds", "all")).unstack(0).loc[order]

    # Estimators against the count
    keys = ["dataset", "method", "level"]
    shuffled = scored[scored.list.lt(N_ESTIMATED_LISTS) & scored.method.isin(ESTIMATED)].merge(
        null.groupby(keys).fdp.mean().rename("estimate").reset_index(), on=keys).rename(columns={"fdp": "counted"})
    known = pd.concat([estimates[estimates.setting.ne("real")], shuffled.assign(estimator="all labels shuffled")[estimates.columns]])
    known["error"] = known.estimate - known.counted
    group = ["estimator", "method", "setting", "level"]
    tables["estimator_bias"] = known.groupby(group, sort=False).agg(counted=("counted", "mean"), estimate=("estimate", "mean"),
                                                                    bias=("error", "mean"), sd=("error", "std"),
                                                                    rmse=("error", lambda e: np.sqrt(np.mean(e ** 2))), lists=("error", "size")).reset_index()
    long_lists = known[known.R.ge(10)].groupby(group, sort=False).error.agg(["mean", "std", "size"]).add_suffix("_R10")
    tables["estimator_bias"] = tables["estimator_bias"].join(long_lists, on=group)  # lists of at least 10 units
    tables["real_lists"] = estimates[estimates.setting.eq("real")].groupby(["estimator", "method", "level"], sort=False).agg(
        estimate=("estimate", "mean"), lowest=("estimate", "min"), highest=("estimate", "max"), R=("R", "mean")).reset_index()

    for name, table in tables.items():
        table.to_csv(EXPERIMENT.tables / f"{name}.csv", index=name == "sensitivity_worst")
    scored.groupby(["dataset", "setting", "method", "level"], sort=False).fdp.mean().unstack()[levels].join(
        power.groupby(["dataset", "setting", "method"], sort=False)[["recall", "genes"]].mean()).to_csv(EXPERIMENT.tables / "by_cohort.csv")
    bias = tables["estimator_bias"]
    print("DESIGN B, NULL CHECK\nplanted effect (medians, planted direction)\n", tables["planted_effect"].round(3).to_string(index=False))
    print("unplanted genes: share of p <= t, divided by t\n", tables["unplanted_p_values"].round(2).to_string(index=False))
    print("nothing planted: FDR at every level (96 shuffles per cohort), SE and highest cohort\n", tables["no_signal"].round(3).to_string(index=False))
    one_table = wide.loc[order].stack("setting", future_stack=True)[levels].join(
        recalls.stack().map("{:.3f}".format).rename("gene recall")).join(
        tables["power"].set_index(["method", "setting"]).genes.round().astype(int).rename("genes"))
    one_table.to_csv(EXPERIMENT.tables / "error_and_power.csv")
    print("\nCOUNTED FDR at every level (* = above 0.10 + 2 SE over the 5 cohorts) and power\n", one_table.to_string())
    print("\nLargest FDR over the five levels, and gene recall\n", overall.round(3).to_string())
    print("\nGene recall minus that of TreeBH species → gene, per cohort\n", tables["recall_paired"].round(3).to_string(index=False))
    print("\nSENSITIVITY, largest FDR over designs and levels, and whether all hold\n", tables["sensitivity_worst"].round(2).to_string())
    print("\nESTIMATORS, bias (SD) against the count, up to 60 lists per cell")
    cells = bias.assign(cell=bias.bias.map("{:+.2f}".format) + bias.sd.map(" ({:.2f})".format))
    print(cells.pivot(index=["estimator", "method", "setting"], columns="level", values="cell")[levels].to_string())
    print("\nREAL LISTS (truth unknown), estimated FDP, mean of 5 cohorts\n", tables["real_lists"].pivot(
        index=["estimator", "method"], columns="level", values="estimate")[levels].round(2).to_string())
    plot_error_by_level(EXPERIMENT, summary, SETTINGS, LEVEL_LABELS, DRAWN, ALPHA)


def main():
    """Command line: score the given cohorts, or summarize the saved ones."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=FIVE, choices=FIVE)
    parser.add_argument("--processes", type=int, default=9)
    parser.add_argument("--lists", type=int, default=N_LISTS)
    parser.add_argument("--settings", nargs="+", default=["A", *KINDS, "no signal", "real"])
    parser.add_argument("--first-shuffle", type=int, default=0, help="Check on other label shuffles than the frozen ones.")
    parser.add_argument("--p-values", action="store_true", help="Only compute and save the p-values.")
    parser.add_argument("--summarize", action="store_true", help="Tables and figure from the saved cohorts.")
    args = parser.parse_args()
    if args.summarize:
        return summarize()
    PARTS.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        if args.p_values:
            print(dataset, shuffled_p_values(dataset, tested_genes(dataset)[0], args.processes, args.first_shuffle)[1].shape, flush=True)
            continue
        run_cohort(dataset, args.processes, args.lists, args.settings, args.first_shuffle)


if __name__ == "__main__":
    main()
