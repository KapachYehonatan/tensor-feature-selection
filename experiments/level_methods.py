"""E26: error at five levels and power of the baselines and of new methods, on data with known truth.

Eight cells of data per cohort: A, real signal with all other species shuffled; B, a signal planted in 20 species (whole
species, one module or scattered genes, each moderate or strong); 0, nothing planted. Designs, levels and baselines are
those of E25 (experiments/level_errors.py). The confirmation cohorts are scored once, after the freeze in the log.

    python -m experiments.level_methods --units                             units of the confirmation cohorts
    python -m experiments.level_methods --datasets JoS_2022 --build         plant and save the lists, no method is run
    python -m experiments.level_methods --checks                            checks of the saved lists
    python -m experiments.level_methods --datasets JoS_2022 --factors       save what the new methods need of the abundances
    python -m experiments.level_methods --datasets JoS_2022 --run baselines score the methods on the saved lists

Tables, decision rule and figures: experiments/level_summary.py.

Spec: docs/goal_signal_level_error.md and docs/research_log.md, E26; definitions: docs/problem_definition.md.
"""
from dataclasses import replace
from multiprocessing import get_context
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri

from datasets.catalog import COHORTS, POWER_COHORTS
from datasets.loading import load
from evaluation.correction import label_permutations
from evaluation.levels import level_scores, recall_per_unit, strict_fdp
from experiments import cohort_power, reference_units
from experiments.cache import CACHE
from experiments.global_null import ALPHA, N_SHUFFLES, SEED
from experiments.grouped_testing import LINKAGE, RANDOM, prepare_cohort
from experiments.level_definitions import baseline_lists
from experiments.level_errors import (KINDS, MIN_MODULE, N_PLANTED, PREVALENCE_SHIFT, SCALE, SHARED, SPECIES_SIZE, TAILS,
                                      design_b, planted_species)
from experiments.reference_units import FIVE as DEVELOPMENT, REFERENCES, discovery_levels, tested_genes
from methods.correction import broad_evidence, filter_and_narrow, two_question_tree, two_tree_reports, two_trees
from methods.statistical_tests import beyond_shift, factor_loadings, mann_whitney_exact, species_shifts

EXPERIMENT = replace(reference_units.EXPERIMENT, name="level_methods")
PARTS = EXPERIMENT.tables / "parts"
LISTS = CACHE / "planted_lists"  # one file per cohort, cell and shuffle
FACTORS = CACHE / "species_factors"  # loadings and signs, per cohort and per planted list
CONFIRM_PLANTED = tuple(name for name in COHORTS if name not in (*DEVELOPMENT, REFERENCES[0]))
CONFIRM_REAL = ("FengQ_2015", "DuruIC_2024")
CONFIRMATION = (*CONFIRM_PLANTED, *CONFIRM_REAL)
POSITIONS = (*DEVELOPMENT, *CONFIRMATION)  # a cohort's place is part of the seed of its planted signals; the first five as in E25
CONFIRMATION_UNITS = "_confirmation"

N_LISTS = 200  # lists per cohort and cell: the project's shuffles 1 to 200
STRENGTHS = {"moderate": (SCALE, PREVALENCE_SHIFT), "strong": (5., .3)}  # abundance scaling, prevalence shift
PLANTED = {f"{kind}, {strength}": (kind, strength) for strength in STRENGTHS for kind in KINDS}
REAL, NOTHING = "A: real", "nothing planted"
CELLS = (REAL, *PLANTED, NOTHING)
TREE, FILTER = "TreeBH species → gene", "BH, species with 10% of genes"
BASELINES = ("BH", "BY", "BH inside each species", FILTER, TREE, "TreeBH, Random clusters", "TreeBH, SAL",
             "Focused BH, one per species", "Focused BH, one per SAL cluster", "p-filter, gene + species", "p-filter, all levels")
FILTER_NARROW, TWO_QUESTIONS, TWO_TREES = CANDIDATES = ("Filter + narrow question", "Two-question tree", "Two trees, shuffle level")  # stage 3
CLUSTERED = ("TreeBH, Random clusters", "TreeBH, SAL", "Focused BH, one per SAL cluster", *CANDIDATES)  # need refitted clusters
SCORE_EDGES = np.linspace(0, 10, 2001)  # bins of the null distribution of beyond_shift
FAMILIES = {"main": (REFERENCES[0], "complete"), "average linkage": (REFERENCES[0], "average"), REFERENCES[1]: (REFERENCES[1], "complete")}


def cells_of(dataset):
    """The cells a cohort is scored on: all (development), planted signal and nothing planted, or real signal only."""
    if dataset in DEVELOPMENT:
        return CELLS
    return (REAL,) if dataset in CONFIRM_REAL else (*PLANTED, NOTHING)


def shuffled_p_values(dataset, X, workers):
    """Exact Mann-Whitney p-values under the real labels and the first N_LISTS shuffles, saved for reuse.

    Args:
        dataset: Dataset name.
        X: Samples × genes.
        workers: Threads.

    Returns:
        Label shuffles (shuffles × samples), p-values (row 0 real labels, then the shuffles).
    """
    y = load(dataset).y
    Y = label_permutations(y, dataset + "/full_data", N_SHUFFLES, SEED)[:N_LISTS]
    saved = PARTS / f"{dataset}_p.npy"
    if not saved.exists():
        np.save(saved, mann_whitney_exact(X, workers=workers)(np.vstack([y, Y])))
    return Y, np.load(saved)


def prepare(dataset, workers, clusters):
    """Fill SHARED (experiments/level_errors.py) with the arrays of one cohort.

    Args:
        dataset: Dataset name.
        workers: Threads of the exact test.
        clusters: Load the SAL and Random clusters.
    """
    X, ids, species = tested_genes(dataset)
    Y, P = shuffled_p_values(dataset, X, workers)
    levels, held = {}, None
    for family, (reference, method) in FAMILIES.items():
        if reference == dataset:
            continue
        levels[family], mask = discovery_levels(ids, species, reference, method, "" if dataset in DEVELOPMENT else CONFIRMATION_UNITS)
        held = mask if family == "main" else held
    SHARED.update(dataset=dataset, position=POSITIONS.index(dataset), X=X, Y=Y, P=P, species=species,
                  species_sizes=np.bincount(species), levels=levels, held=held, sal=np.zeros_like(species), random=np.zeros_like(species))
    if clusters:
        groupings = prepare_cohort(dataset, EXPERIMENT)[2]
        SHARED.update(sal=groupings[LINKAGE][0], random=groupings[RANDOM][0])
    if REAL in cells_of(dataset):  # the replicated genes of E24
        others = [name for cohorts in POWER_COHORTS.values() if dataset in cohorts for name in cohorts
                  if name != dataset and (cohort_power.PARTS / f"{name}.npz").exists()]
        cohort, *_, lists, _ = cohort_power.left_out_evidence(dataset, others)
        assert np.array_equal(cohort["gene_ids"], ids) and np.allclose(cohort["p"], P[0]), "genes or p-values differ from E24"
        direction = lists[cohort_power.MAIN]
        SHARED.update(truth=direction != 0, hit=(direction != 0) & (direction == cohort["direction"]),
                      kept=np.bincount(species, direction != 0) > 0)


def list_file(dataset, cell, index):
    """File of one saved list of design B."""
    return LISTS / dataset / f"{cell.replace(', ', '_').replace(' ', '_')}_{index:03d}.npz"


def build_task(task):
    """Plant one signal (level_errors.design_b) and save the list: the planted genes and their p-values, the refitted
    clusters of the planted species, and the checks. Nothing is done if the list is there already.

    Args:
        task: (cell, index).
    """
    cell, index = task
    file = list_file(SHARED["dataset"], cell, index)
    if file.exists():
        return
    kind, strength = PLANTED[cell]
    p, associated, sal, random_clusters, checks = design_b(kind, index, *STRENGTHS[strength])
    signal = np.flatnonzero(associated)
    refitted = np.flatnonzero(np.isin(SHARED["species"], SHARED["species"][signal]))
    partial = file.with_suffix(f".{os.getpid()}.npz")
    np.savez(partial, signal=signal.astype(np.int32), p=p[signal], refitted=refitted.astype(np.int32),
             sal=sal[refitted].astype(np.int32), random=random_clusters[refitted].astype(np.int32),
             check_names=list(checks), checks=np.array(list(checks.values()), dtype=float))
    partial.rename(file)  # a list that was interrupted while writing is not taken for a finished one


def load_list(cell, index, clusters):
    """The data of one list.

    Args:
        cell: One of CELLS.
        index: Position of the label shuffle.
        clusters: Return the SAL and Random clusters too (else None).

    Returns:
        p-value per gene, mask of the associated genes, mask of the genes to find, mask of those that count as found if
        reported (A: in the right direction), SAL and Random clusters.
    """
    P, groupings = SHARED["P"], (SHARED["sal"], SHARED["random"]) if clusters else (None, None)
    if cell == REAL:
        kept = SHARED["kept"][SHARED["species"]]
        return np.where(kept, P[0], P[1 + index]), kept, SHARED["truth"], SHARED["hit"], *groupings
    p, associated = P[1 + index].copy(), np.zeros(P.shape[1], dtype=bool)
    if cell in PLANTED:
        with np.load(list_file(SHARED["dataset"], cell, index)) as saved:
            p[saved["signal"]], associated[saved["signal"]] = saved["p"], True
            if clusters:
                merged = []
                for name, labels in zip(("sal", "random"), groupings):
                    labels = labels.copy()
                    labels[saved["refitted"]] = labels.max() + 1 + saved[name]
                    merged.append(np.unique(labels, return_inverse=True)[1])
                groupings = merged
    return p, associated, associated, associated, *groupings


# The candidates of stage 3 (methods/correction.py) need, beyond p-values and clusters, the loading of every gene on the factor of its species
# and the sign of its score. Their null distributions come from the cohort's shuffles without the one that built the list.

def centred_labels(Y):
    """Label vectors with mean zero, so that their product with ranks has the sign of the association (positive: higher in cases)."""
    return Y - Y.mean(axis=-1, keepdims=True)


def species_factor_task(name):
    """Genes of one species, their loadings, and the signs of their scores under the real labels and every shuffle."""
    genes = np.flatnonzero(SHARED["species"] == name)
    loadings, ranks = factor_loadings(SHARED["X"][:, genes].toarray())
    return genes, loadings, np.sign(centred_labels(SHARED["labels"]) @ ranks).astype(np.int8)


def factor_file(dataset, cell, index):
    """File with the loadings and signs of the planted species of one list."""
    return FACTORS / dataset / list_file(dataset, cell, index).name


def planted_factor_task(task):
    """Loadings and signs in the planted species of one list, from the abundances with the signal. Nothing is done if they are there.

    Args:
        task: (cell, index).
    """
    cell, index = task
    file = factor_file(SHARED["dataset"], cell, index)
    if file.exists():
        return
    kind, strength = PLANTED[cell]
    y, parts = centred_labels(SHARED["Y"][index]), []
    for genes, values, _, _ in planted_species(kind, index, *STRENGTHS[strength]):
        loadings, ranks = factor_loadings(values)
        parts.append((genes, loadings, np.sign(y @ ranks)))
    genes, loadings, signs = (np.concatenate(column) for column in zip(*parts))
    partial = file.with_suffix(f".{os.getpid()}.npz")
    np.savez(partial, genes=genes.astype(np.int32), loadings=loadings.astype(np.float32), signs=signs.astype(np.int8))
    partial.rename(file)


def save_factors(dataset, processes, n_lists):
    """Loadings and signs of one cohort and of its planted lists, saved for reuse.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
        n_lists: Lists per cell.
    """
    prepare(dataset, processes, clusters=False)
    (FACTORS / dataset).mkdir(parents=True, exist_ok=True)
    species = SHARED["species"]
    SHARED["labels"] = np.vstack([load(dataset).y, SHARED["Y"]])
    loadings, signs = np.empty(len(species), np.float32), np.empty((1 + N_LISTS, len(species)), np.int8)
    for genes, values, directions in in_parallel(species_factor_task, range(species.max() + 1), processes, f"{dataset} factors"):
        loadings[genes], signs[:, genes] = values, directions
    np.save(FACTORS / f"{dataset}_loadings.npy", loadings)
    np.save(FACTORS / f"{dataset}_signs.npy", signs)
    if dataset not in CONFIRM_REAL:
        in_parallel(planted_factor_task, [(cell, k) for k in range(n_lists) for cell in PLANTED], processes, f"{dataset} planted factors")


def shift_scores(p, signs, loadings):
    """How far every gene goes beyond the shift of its species (statistical_tests.beyond_shift), as a bin of SCORE_EDGES.

    Args:
        p, signs, loadings: P-value, sign of the score and loading per gene.

    Returns:
        Bin per gene.
    """
    order, starts = SHARED["by_species"], SHARED["starts"]
    z, loadings = -signs * ndtri(p / 2), loadings.astype(float)
    shifts = species_shifts(z[order], loadings[order], starts)[SHARED["species"]]
    return np.minimum(beyond_shift(z, loadings, shifts) / SCORE_EDGES[1], len(SCORE_EDGES) - 1).astype(int)


def null_task(index):
    """What the candidates see under one label shuffle, with nothing planted.

    Args:
        index: Position of the shuffle.

    Returns:
        Bin of the score per gene; and the species with a broad p-value of at most 0.05 (candidate 2): shuffle, p-value and clusters to report.
    """
    p, starts = SHARED["P"][1 + index], SHARED["starts"]
    order = np.lexsort((p, SHARED["species"]))
    P, _, units = broad_evidence(p[order], SHARED["sal"][order], starts, np.full(len(starts) - 1, ALPHA / 3))
    low = P <= .05
    return shift_scores(p, SHARED["signs"][1 + index], SHARED["loadings"]).astype(np.int16), np.column_stack([np.full(low.sum(), index), P[low], units[low]])


def bin_counts(bins):
    """Number of genes per species and bin of SCORE_EDGES (species × bins)."""
    n_species, n_bins = len(SHARED["starts"]) - 1, len(SCORE_EDGES)
    return np.bincount(SHARED["species"] * n_bins + bins, minlength=n_species * n_bins).reshape(n_species, n_bins)


def null_tail(counts):
    """P-value of a score in each bin: the share of null scores in that bin or above, with the score itself counted in (per row of counts)."""
    return (1 + np.cumsum(counts[..., ::-1], axis=-1)[..., ::-1]) / (1 + counts.sum(axis=-1, keepdims=True))


def tree_null_task(index):
    """Genes, clusters and species that the two trees of candidate 3 report under one label shuffle, at every level (trees × levels × 3)."""
    bins, species = SHARED["null_bins"][index], SHARED["species"]
    adjusted = null_tail(SHARED["null_counts"] - bin_counts(bins))[species, bins]
    return [counts for _, counts in two_tree_reports(SHARED["P"][1 + index], adjusted, species, SHARED["sal"])]


def null_distributions(processes, name):
    """What the candidates see under the label shuffles, from the p-values, signs, loadings and clusters in SHARED: the scores (null_bins, and
    null_counts per species), the chance species of candidate 2 and the reports of candidate 3's trees.

    Args:
        processes: Forked workers.
        name: Label of the progress lines.
    """
    bins, chance = zip(*in_parallel(null_task, range(N_LISTS), processes, f"{name} null", ordered=True))
    SHARED.update(null_bins=np.stack(bins), null_counts=sum(bin_counts(row) for row in bins), chance=np.concatenate(chance))
    SHARED["tree_chance"] = np.array(in_parallel(tree_null_task, range(N_LISTS), processes, f"{name} null, trees", ordered=True))


def prepare_candidates(dataset, processes):
    """Add the loadings, signs and null distributions of one cohort to SHARED.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
    """
    species = SHARED["species"]
    SHARED.update(loadings=np.load(FACTORS / f"{dataset}_loadings.npy"), signs=np.load(FACTORS / f"{dataset}_signs.npy"),
                  by_species=np.argsort(species, kind="stable"), starts=np.r_[0, np.cumsum(np.bincount(species))])
    null_distributions(processes, dataset)


def candidate_lists(cell, index, p, clusters, names):
    """The gene lists of the new methods on one list.

    Args:
        cell, index: As in load_list.
        p, clusters: P-value and SAL cluster per gene of the list.
        names: Which of CANDIDATES to run.

    Returns:
        Dict method name -> boolean mask over the genes.
    """
    signs, loadings = SHARED["signs"][1 + index], SHARED["loadings"]
    if cell == REAL:
        signs = np.where(SHARED["kept"][SHARED["species"]], SHARED["signs"][0], signs)
    if cell in PLANTED:
        signs, loadings = signs.copy(), loadings.copy()
        with np.load(factor_file(SHARED["dataset"], cell, index)) as saved:
            signs[saved["genes"]], loadings[saved["genes"]] = saved["signs"], saved["loadings"]
    # Null distributions without the shuffle that built this list: one for all species (candidates 1 and 2) or one per species (candidate 3)
    species, bins = SHARED["species"], shift_scores(p, signs, loadings)
    counts = SHARED["null_counts"] - bin_counts(SHARED["null_bins"][index])
    adjusted, adjusted_in_species = null_tail(counts.sum(axis=0))[bins], null_tail(counts)[species, bins]
    shuffle, chance_p, chance_units = SHARED["chance"][SHARED["chance"][:, 0] != index].T
    chance = (shuffle - (shuffle > index)).astype(int), chance_p, chance_units
    tree_chance = np.delete(SHARED["tree_chance"], index, axis=0).swapaxes(0, 1)
    methods = {FILTER_NARROW: lambda: filter_and_narrow(p, adjusted, species, clusters, ALPHA),
               TWO_QUESTIONS: lambda: two_question_tree(p, adjusted, species, clusters, chance, N_LISTS - 1, ALPHA),
               TWO_TREES: lambda: two_trees(p, adjusted_in_species, species, clusters, tree_chance, ALPHA)}
    return {name: methods[name]() for name in names}


def list_task(task):
    """Run the methods on one list and score them.

    Args:
        task: (cell, index, methods).

    Returns:
        Row lists: errors (one per method, family and level), power (one per method).
    """
    cell, index, methods = task
    p, associated, truth, hit, sal, random_clusters = load_list(cell, index, any(name in CLUSTERED for name in methods))
    lists = {}
    if any(name in BASELINES for name in methods):
        lists = baseline_lists(p, SHARED["species"], sal, random_clusters, SHARED["levels"]["main"], ALPHA, [name for name in methods if name in BASELINES])
    if any(name in CANDIDATES for name in methods):
        lists.update(candidate_lists(cell, index, p, sal, [name for name in methods if name in CANDIDATES]))
    key, errors, power = dict(dataset=SHARED["dataset"], cell=cell, list=index), [], []
    for method, found in lists.items():
        for family, levels in SHARED["levels"].items():
            for level, units in levels.items():
                main = family == "main"
                if not main and level in ("gene", "species"):
                    continue  # the same in every family
                scores = level_scores(found, associated, units)
                errors.append(dict(key, method=method, family=family, level=level, R=scores["R"], V=scores["V"], fdp=scores["fdp"],
                                   strict=strict_fdp(found, associated, units) if main else np.nan,
                                   held_only=level_scores(found & SHARED["held"], associated, units)["fdp"] if main else np.nan))
        power.append(dict(key, method=method, genes=np.count_nonzero(found), recall=np.count_nonzero(found & hit) / max(1, np.count_nonzero(truth)),
                          recall_per_species=recall_per_unit(found & hit, truth, SHARED["species"]) if truth.any() else np.nan))
    return errors, power


def eligible_species():
    """Number of species in which design B may plant a signal (planted_genes)."""
    species, modules = SHARED["species"], SHARED["levels"]["main"]["r = 0.7"]
    sizes, large = np.bincount(species), np.bincount(modules)[modules] >= MIN_MODULE
    return np.count_nonzero((sizes >= SPECIES_SIZE[0]) & (sizes <= SPECIES_SIZE[1]) & (np.bincount(species, large) > 0))


def in_parallel(function, tasks, processes, name, ordered=False):
    """Run tasks in forked workers, which read SHARED, and report the progress.

    Args:
        function: Task -> result.
        tasks: List of tasks.
        processes: Workers.
        name: Label of the progress lines.
        ordered: Return the results in the order of the tasks (else in any order).

    Returns:
        List of results.
    """
    start, results = time.time(), []
    with get_context("fork").Pool(processes) as pool:
        for done, result in enumerate((pool.imap if ordered else pool.imap_unordered)(function, tasks), 1):
            results.append(result)
            if done % 200 == 0 or done == len(tasks):
                print(f"{name}: {done}/{len(tasks)}, {time.time() - start:.0f} s", flush=True)
    return results


def build_cohort(dataset, processes, n_lists):
    """Describe one cohort and build its planted lists. No method is run.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
        n_lists: Lists per cell.
    """
    prepare(dataset, processes, clusters=True)
    n_eligible = eligible_species()
    print(f"{dataset}: {len(SHARED['species']):,} genes, {len(SHARED['species_sizes'])} species, {n_eligible} eligible; "
          f"in the reference {SHARED['held'].mean():.2f}", flush=True)
    pd.DataFrame([dict(dataset=dataset, samples=len(SHARED["Y"][0]), genes=len(SHARED["species"]), species=len(SHARED["species_sizes"]),
                       eligible=n_eligible, held=SHARED["held"].mean())]).to_csv(PARTS / f"{dataset}_cohort.csv", index=False)
    if dataset in CONFIRM_REAL or n_eligible < N_PLANTED:
        return
    (LISTS / dataset).mkdir(parents=True, exist_ok=True)
    mann_whitney_exact(SHARED["X"][:, :10], workers=1)(SHARED["Y"][:1])  # the workers inherit the exact tables
    in_parallel(build_task, [(cell, k) for k in range(n_lists) for cell in PLANTED], processes, f"{dataset} build")


def design_checks(datasets):
    """Checks of design B from the saved lists, before any method is scored.

    Args:
        datasets: Cohorts with built lists.

    Returns:
        effect (median planted effect per cell and cohort, mean over the lists) and uniform (per cohort, the share of
        unplanted genes with p <= t, divided by t).
    """
    rows = []
    for dataset in datasets:
        for cell in PLANTED:
            for index in range(N_LISTS):
                with np.load(list_file(dataset, cell, index)) as saved:
                    rows.append(dict(dataset=dataset, cell=cell, **dict(zip(saved["check_names"], saved["checks"]))))
    rows = pd.DataFrame(rows)
    effect = rows.groupby(["cell", "dataset"], sort=False)[["planted", "auroc_deviation", "prevalence_difference", "p_below_01"]].mean().reset_index()
    tails = [f"p <= {t}" for t in TAILS]
    counts = rows.groupby("dataset", sort=False)[[*tails, "unplanted"]].sum()
    return effect, (counts[tails].div(counts.unplanted, axis=0) / TAILS).reset_index()


def score_cohort(dataset, processes, run, methods, n_lists):
    """Score the methods on every cell of one cohort and save one row per list, method and level.

    Args:
        dataset: Dataset name.
        processes: Forked workers.
        run: Name of the run, part of the file names.
        methods: Method names.
        n_lists: Lists per cell (fewer than N_LISTS: a pilot, saved under its own name).
    """
    prepare(dataset, processes, any(name in CLUSTERED for name in methods))
    if any(name in CANDIDATES for name in methods):
        prepare_candidates(dataset, processes)
    tasks = [(cell, k, methods) for k in range(n_lists) for cell in cells_of(dataset)]
    results = in_parallel(list_task, tasks, processes, f"{dataset} {run}")
    tag = f"{run}_pilot" if n_lists < N_LISTS else run
    for name, rows in zip(("errors", "power"), zip(*results)):
        pd.DataFrame(sum(rows, [])).to_csv(PARTS / f"{dataset}_{name}_{tag}.csv.gz", index=False)


def main():
    """Command line: units, checks, scores or summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DEVELOPMENT, choices=POSITIONS)
    parser.add_argument("--processes", type=int, default=9)
    parser.add_argument("--units", nargs="+", choices=REFERENCES, help="Fit the units of the confirmation cohorts in these references.")
    parser.add_argument("--build", action="store_true", help="Plant and save the lists.")
    parser.add_argument("--factors", action="store_true", help="Save the loadings and signs of the cohort and its lists.")
    parser.add_argument("--checks", action="store_true", help="Checks of the saved lists.")
    parser.add_argument("--run", default="baselines")
    parser.add_argument("--methods", nargs="+", default=BASELINES)
    parser.add_argument("--lists", type=int, default=N_LISTS)
    args = parser.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    if args.units:
        for reference in args.units:
            reference_units.reference_units(reference, args.processes, CONFIRMATION, CONFIRMATION_UNITS)
        return
    if args.checks:
        for name, table in zip(("planted_effect", "unplanted_p_values"), design_checks(args.datasets)):
            table.to_csv(EXPERIMENT.tables / f"{name}_{args.run}.csv", index=False)
            print(table.round(3).to_string(index=False))
        return
    for dataset in args.datasets:
        if args.build:
            build_cohort(dataset, args.processes, args.lists)
        elif args.factors:
            save_factors(dataset, args.processes, args.lists)
        else:
            score_cohort(dataset, args.processes, args.run, args.methods, args.lists)


if __name__ == "__main__":
    main()
