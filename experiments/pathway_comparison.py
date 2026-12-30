"""E28: seven methods on a hierarchy whose parents overlap, MetaCyc pathway → SAL cluster → gene, in the three scenarios of E27.

Only genes with a pathway are tested. Each step reads only the files of the steps before, and finished files are skipped:

    python -m experiments.pathway_comparison --step maps      step 1: pathways, clusters and pathway groups; the p-values of E27 for these genes
    python -m experiments.pathway_comparison --step plant     step 2: planted data sets, with the clusters of the changed pathways fitted again
    python -m experiments.pathway_comparison --step lists     step 3: genes and pathways reported by every method at every q
    python -m experiments.pathway_comparison --step scores    step 4: reported and false units of every list; replicated genes
    python -m experiments.pathway_comparison_summary          tables and figures

Data sets: a planted signal (six cells) or nothing planted, one per label shuffle; "real", the real labels.
Spec: docs/research_log.md, E28; definitions: docs/stages/3_test.md.
"""
from dataclasses import replace
import argparse
import os

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from datasets.annotations import pathway_pairs
from datasets.catalog import POWER_COHORTS
from datasets.loading import load
from evaluation.correction import fisher_replicated_direction, label_permutations
from evaluation.levels import first_list
from experiments import cohort_power, reference_units
from experiments.cache import CACHE
from experiments.full_comparison import MAIN_Q, MAPS as E27_MAPS, NOWHERE, QS, REAL, REPLICATION_COHORTS, SETS_PER_FILE, found_among_best, slug, tasks_of
from experiments.full_comparison_data import LABEL_P, PLANTED_COHORTS, REAL_COHORTS
from experiments.global_null import ALPHA, N_SHUFFLES, SEED
from experiments.level_definitions import same_data_clusters
from experiments.level_errors import implant
from experiments.level_methods import NOTHING, POSITIONS, STRENGTHS, in_parallel
from experiments.reference_units import tested_genes
from methods.correction import bh_min_share_overlapping, dagger, step_up, tree_bh_overlapping
from methods.statistical_tests import mann_whitney_exact

EXPERIMENT = replace(reference_units.EXPERIMENT, name="pathway_comparison", workers=1)
METHODS = ("BH", "BH, pathways with 10% of genes", "TreeBH pathway → gene", "TreeBH, SAL", "Focused BH pathway → gene", "Focused BH, SAL", "DAGGER")
KINDS = ("whole pathway", "one cluster", "scattered genes")
PLANTED = {f"{kind}, {strength}": (kind, strength) for strength in STRENGTHS for kind in KINDS}
N_PLANTED, PATHWAY_SIZE, MIN_CLUSTER = 10, (50, 2000), 10  # pathways with a signal, their genes, genes of a planted cluster
SAME_GENES = .5  # pathways merge into one group while their mean Jaccard index is at least this
LEVELS = ("gene", "pathway", "pathway group", "pathway, touched", "pathway group, touched")
PATHWAYS, PLANTED_SETS, LISTS = CACHE / "pathways", CACHE / "pathway_planted", CACHE / "pathway_lists"
SHARED = {}  # the arrays of one cohort, read by the forked workers


def save(file, **arrays):
    """Write a compressed file under a temporary name, then rename it, so that an interrupted write is never taken for a finished file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(partial, **arrays)
    partial.rename(file)


def result_file(dataset, name, n_sets):
    """File of step 4. A run with fewer data sets than the full one is a pilot, with its own folder."""
    folder = EXPERIMENT.tables / "parts" if n_sets == N_SHUFFLES else EXPERIMENT.folder / "pilot" / "parts"
    return folder / f"{dataset}_{name}.npz"


# ---------- Step 1: pathways, clusters, pathway groups ----------

def pathway_groups(genes, pathways):
    """Groups of pathways with many genes in common: average linkage on one minus the Jaccard index, cut at 1 - SAME_GENES.

    Args:
        genes, pathways: Gene and pathway (0..m-1) per copy.

    Returns:
        Group 0..G-1 per pathway.
    """
    member = sparse.csr_matrix((np.ones(len(genes)), (pathways, genes)))
    common, sizes = (member @ member.T).toarray(), np.bincount(pathways)
    jaccard = common / (sizes[:, None] + sizes - common)
    tree = linkage(squareform(1 - jaccard, checks=False), "average")
    return np.unique(fcluster(tree, 1 - SAME_GENES, "distance"), return_inverse=True)[1]


def fit_clusters(pathway):
    """SAL (r = 0.7) over the genes of one pathway, all species together. Columns in SHARED["changed"] (gene -> values) replace the data."""
    members = SHARED["genes"][SHARED["bounds"][pathway]:SHARED["bounds"][pathway + 1]]
    values = SHARED["X"][:, members].toarray()
    column = SHARED["column_of"][members]
    values[:, column >= 0] = SHARED["changed"][:, column[column >= 0]]
    return np.unique(same_data_clusters(values, np.zeros(len(members), dtype=int)), return_inverse=True)[1]


def number_clusters(labels):
    """Labels per pathway (each from 0) as one array without repeated numbers."""
    offsets = np.cumsum([0] + [part.max() + 1 for part in labels])
    return np.concatenate([part + offset for part, offset in zip(labels, offsets)])


def save_maps(dataset, processes, _):
    """Step 1 for one cohort: the hierarchy, and the p-values of E27 (row 0 the real labels, then the shuffles) for the genes in it."""
    file = PATHWAYS / f"{dataset}.npz"
    if file.exists():
        return
    X, _, species = tested_genes(dataset)
    with np.load(E27_MAPS / f"{dataset}.npz") as maps:
        assert np.array_equal(maps["species"], species), f"{dataset}: the genes differ from E27"
        genes, pathways, names = pathway_pairs(maps["families"])
    tested, genes = np.unique(genes, return_inverse=True)
    SHARED.clear()
    SHARED.update(X=X[:, tested], genes=genes, bounds=np.r_[0, np.cumsum(np.bincount(pathways))], column_of=np.full(len(tested), -1), changed=np.empty((X.shape[0], 0)))
    clusters = number_clusters(in_parallel(fit_clusters, range(len(names)), processes, f"{dataset} clusters", ordered=True))
    P = np.load(LABEL_P / f"{dataset}.npy", mmap_mode="r")
    PATHWAYS.mkdir(parents=True, exist_ok=True)
    np.save(PATHWAYS / f"{dataset}_p.npy", np.concatenate([P[start:start + 50][:, tested] for start in range(0, len(P), 50)]))
    save(file, tested=tested, species=np.unique(species[tested], return_inverse=True)[1], genes=genes, pathways=pathways, names=names.astype(str),
         clusters=clusters, groups=pathway_groups(genes, pathways))
    print(f"{dataset}: {len(tested):,} of {len(species):,} genes, {len(names)} pathways, {len(genes):,} copies, {clusters.max() + 1:,} clusters", flush=True)


def prepare(dataset, abundances=False):
    """Fill SHARED with one cohort: the maps, the p-values, and for planting the abundances and the shuffled labels."""
    SHARED.clear()
    with np.load(PATHWAYS / f"{dataset}.npz") as maps:
        SHARED.update(maps)
    sizes = np.bincount(SHARED["pathways"])
    SHARED.update(dataset=dataset, P=np.load(PATHWAYS / f"{dataset}_p.npy", mmap_mode="r"), sizes=sizes, bounds=np.r_[0, np.cumsum(sizes)])
    if abundances:
        SHARED.update(X=tested_genes(dataset)[0][:, SHARED["tested"]], position=POSITIONS.index(dataset),
                      Y=label_permutations(load(dataset).y, dataset + "/full_data", N_SHUFFLES, SEED))


# ---------- Step 2: planted data sets ----------

def pathway_signal(pathway, kind, first_up, rng):
    """The genes of one pathway that carry a signal, in blocks that are changed together.

    Args:
        pathway: Pathway 0..m-1.
        kind: One of KINDS.
        first_up: Whether the first block is higher in cases.
        rng: Random generator.

    Returns:
        List of (genes, higher in cases). A whole pathway has one block per species, all in one direction; scattered genes are blocks of
        one gene in alternating directions.
    """
    copies = slice(SHARED["bounds"][pathway], SHARED["bounds"][pathway + 1])
    members, clusters = SHARED["genes"][copies], SHARED["clusters"][copies]
    names, sizes = np.unique(clusters, return_counts=True)
    cluster = members[clusters == rng.choice(names[sizes >= MIN_CLUSTER])]
    if kind == "one cluster":
        return [(cluster, first_up)]
    if kind == "scattered genes":
        return [(np.array([gene]), first_up == (k % 2 == 0)) for k, gene in enumerate(rng.choice(members, len(cluster), replace=False))]
    species = SHARED["species"][members]
    return [(members[species == name], first_up) for name in np.unique(species)]


def eligible_pathways():
    """Pathways that can carry a signal: PATHWAY_SIZE genes and a cluster of at least MIN_CLUSTER."""
    cluster_sizes = np.bincount(SHARED["clusters"])[SHARED["clusters"]]
    largest = np.maximum.reduceat(cluster_sizes, SHARED["bounds"][:-1])
    return np.flatnonzero((SHARED["sizes"] >= PATHWAY_SIZE[0]) & (SHARED["sizes"] <= PATHWAY_SIZE[1]) & (largest >= MIN_CLUSTER))


def plant(kind, strength, index):
    """Plant one signal in N_PLANTED pathways of different groups (implantation of E26). A gene in two of them is changed once. Both strengths
    use the same genes and samples.

    Args:
        kind: One of KINDS.
        strength: One of STRENGTHS.
        index: Position of the label shuffle.

    Returns:
        The planted genes and their abundances (samples × genes).
    """
    X, y = SHARED["X"], SHARED["Y"][index]
    rng = np.random.default_rng([SEED, 28, SHARED["position"], KINDS.index(kind), index])
    eligible = eligible_pathways()
    groups = SHARED["groups"][eligible]
    taken, signal, values = np.zeros(X.shape[1], dtype=bool), [], []
    for k, group in enumerate(rng.permutation(np.unique(groups))[:N_PLANTED]):
        for genes, cases_up in pathway_signal(rng.choice(eligible[groups == group]), kind, k % 2 == 0, rng):
            genes = genes[~taken[genes]]
            if len(genes):
                taken[genes] = True
                signal.append(genes)
                values.append(implant(X[:, genes].toarray(), y == cases_up, rng, *STRENGTHS[strength]))
    return np.concatenate(signal), np.concatenate(values, axis=1)


def sets_file(dataset, cell, start):
    """File with the planted data sets start, start + 1, ... of one cell."""
    return PLANTED_SETS / dataset / f"{slug(cell)}_{start:03d}.npz"


def plant_task(task):
    """Plant some data sets of one cell and save what differs from the shuffled data: the planted genes with their p-values, and the clusters
    of every pathway that holds one.

    Args:
        task: (cell, first index, number of data sets).
    """
    cell, start, n_sets = task
    file = sets_file(SHARED["dataset"], cell, start)
    if file.exists():
        return
    signals, p, touched, clusters = [], [], [], []
    for index in range(start, start + n_sets):
        signal, values = plant(*PLANTED[cell], index)
        column_of = np.full(len(SHARED["tested"]), -1)
        column_of[signal] = np.arange(len(signal))
        SHARED.update(changed=values, column_of=column_of)
        signals.append(signal.astype(np.int32))
        p.append(mann_whitney_exact(sparse.csc_matrix(values), workers=1)(SHARED["Y"][index][None])[0])
        touched.append(np.unique(SHARED["pathways"][column_of[SHARED["genes"]] >= 0]))
        clusters.append(number_clusters([fit_clusters(pathway) for pathway in touched[-1]]).astype(np.int32))
    save(file, signals=np.concatenate(signals), n_signals=[len(part) for part in signals], p=np.concatenate(p), touched=np.concatenate(touched),
         n_touched=[len(part) for part in touched], clusters=np.concatenate(clusters), n_clusters=[len(part) for part in clusters])


def save_planted(dataset, processes, n_sets):
    """Step 2 for one cohort."""
    if dataset not in PLANTED_COHORTS:
        return
    prepare(dataset, abundances=True)
    assert len(np.unique(SHARED["groups"][eligible_pathways()])) >= N_PLANTED, f"{dataset}: too few pathways for a signal"
    mann_whitney_exact(SHARED["X"][:, :10], workers=1)(SHARED["Y"][:1])  # the workers inherit the exact tables
    tasks = [task for task in tasks_of(PLANTED, n_sets) if not sets_file(dataset, *task[:2]).exists()]
    in_parallel(plant_task, tasks, processes, f"{dataset} plant")


def data_sets(cell, start, n_sets):
    """Some data sets of one cell.

    Args:
        cell: A planted cell, NOTHING or REAL.
        start, n_sets: First index and number of data sets.

    Yields:
        p-value per gene, mask of the planted genes, cluster per copy.
    """
    P, none = SHARED["P"], np.zeros(len(SHARED["tested"]), dtype=bool)
    if cell not in PLANTED:
        for index in range(start, start + n_sets):
            yield np.array(P[0 if cell == REAL else 1 + index]), none, SHARED["clusters"]
        return
    with np.load(sets_file(SHARED["dataset"], cell, start)) as saved:
        parts = {name: np.split(saved[name], np.cumsum(saved[counts])[:-1])
                 for name, counts in (("signals", "n_signals"), ("p", "n_signals"), ("touched", "n_touched"), ("clusters", "n_clusters"))}
    for k in range(n_sets):
        p, truth, clusters = np.array(P[1 + start + k]), none.copy(), SHARED["clusters"].copy()
        p[parts["signals"][k]], truth[parts["signals"][k]] = parts["p"][k], True
        clusters[np.isin(SHARED["pathways"], parts["touched"][k])] = clusters.max() + 1 + parts["clusters"][k]
        yield p, truth, np.unique(clusters, return_inverse=True)[1]


# ---------- Step 3: the lists ----------

def method_lists(p, genes, pathways, clusters, groups, q):
    """Genes and pathways reported by every method.

    Args:
        p: P-value per gene.
        genes, pathways, clusters: Gene, pathway and SAL cluster per copy.
        groups: Pathway group per pathway.
        q: Nominal level.

    Returns:
        Dict method -> (boolean mask of the genes, boolean mask of the pathways), in the order of METHODS.
    """
    found = np.zeros(len(p), dtype=bool)
    found[step_up(p, q)] = True
    results = ((found, np.bincount(pathways, found[genes]) > 0),  # BH selects no pathway: all pathways with a reported gene
               bh_min_share_overlapping(p, genes, pathways, .10, q),
               tree_bh_overlapping(p, genes, pathways, None, None, q),
               tree_bh_overlapping(p, genes, pathways, clusters, None, q),
               tree_bh_overlapping(p, genes, pathways, None, groups, q),
               tree_bh_overlapping(p, genes, pathways, clusters, groups, q),
               dagger(p, genes, pathways, q))
    return dict(zip(METHODS, results))


def nested_lists(p, clusters):
    """The lists of every method at every q, as the first q that reports each gene and each pathway. A larger q only adds, which is checked.

    Args:
        p: P-value per gene.
        clusters: SAL cluster per copy.

    Returns:
        first (methods × genes) and first (methods × pathways), uint8: position in QS, NOWHERE if never reported.
    """
    genes, pathways, groups = SHARED["genes"], SHARED["pathways"], SHARED["groups"]
    first = [np.full((len(METHODS), size), NOWHERE, dtype=np.uint8) for size in (len(p), len(groups))]
    for k in reversed(range(len(QS))):
        for m, masks in enumerate(method_lists(p, genes, pathways, clusters, groups, QS[k]).values()):
            for values, mask in zip(first, masks):
                assert k == len(QS) - 1 or not np.any(mask & (values[m] == NOWHERE)), f"{METHODS[m]}: a unit is lost when q grows"
                values[m, mask] = k
    return first


def lists_file(dataset, cell, start):
    """File with the lists of the data sets start, start + 1, ... of one cell."""
    return LISTS / dataset / f"{slug(cell)}_{start:03d}.npz"


def lists_task(task):
    """Run every method on some data sets of one cell and save the lists.

    Args:
        task: (cell, first index, number of data sets).
    """
    cell, start, n_sets = task
    file = lists_file(SHARED["dataset"], cell, start)
    if file.exists():
        return
    first_genes, first_pathways = zip(*(nested_lists(p, clusters) for p, _, clusters in data_sets(cell, start, n_sets)))
    save(file, genes=np.stack(first_genes), pathways=np.stack(first_pathways))


def cells_of(dataset):
    """The cells of a cohort: planted data only where a signal was planted."""
    return (*PLANTED, NOTHING) if dataset in PLANTED_COHORTS else (NOTHING,)


def save_lists(dataset, processes, n_sets):
    """Step 3 for one cohort."""
    prepare(dataset)
    in_parallel(lists_task, [(REAL, 0, 1), *tasks_of(cells_of(dataset), n_sets)], processes, f"{dataset} lists")


# ---------- Step 4: scores ----------

def count_units(first, true):
    """Reported and false units at every q.

    Args:
        first: First q per unit.
        true: Boolean mask of the true units.

    Returns:
        Array 2 × q.
    """
    return np.array([np.cumsum(np.bincount(values, minlength=NOWHERE + 1)[:len(QS)]) for values in (first, first[~true])])


def scores_task(task):
    """Score the saved lists of one file.

    Args:
        task: (cell, first index, number of data sets).

    Returns:
        cell, first index, counts (data sets × methods × LEVELS × (reported, false) × q) and T (data sets × LEVELS), the true units.
    """
    cell, start, n_sets = task
    genes, pathways, groups = SHARED["genes"], SHARED["pathways"], SHARED["groups"]
    n_pathways, n_groups = len(groups), groups.max() + 1
    counts, T = np.zeros((n_sets, len(METHODS), len(LEVELS), 2, len(QS)), dtype=np.int32), np.zeros((n_sets, len(LEVELS)), dtype=np.int32)
    in_group = np.arange(n_pathways), groups, n_groups
    with np.load(lists_file(SHARED["dataset"], cell, start)) as saved:
        lists = saved["genes"], saved["pathways"]
    for s, (_, truth, _) in enumerate(data_sets(cell, start, n_sets)):
        true_pathway = np.bincount(pathways, truth[genes]) > 0
        true_group = np.bincount(groups, true_pathway) > 0
        T[s] = [truth.sum(), *(true_pathway.sum(), true_group.sum()) * 2]
        for m in range(len(METHODS)):
            first_gene, first_pathway = lists[0][s, m], lists[1][s, m]
            touched = first_list(first_gene, (genes, pathways, n_pathways))
            counts[s, m] = [count_units(first_gene, truth), count_units(first_pathway, true_pathway), count_units(first_list(first_pathway, in_group), true_group),
                            count_units(touched, true_pathway), count_units(first_list(touched, in_group), true_group)]
    return cell, start, counts, T


def replicated_genes(dataset):
    """The genes that replicate in the other cohorts of the disease: E24's rule, applied to the genes with a pathway.

    Args:
        dataset: The left-out cohort.

    Returns:
        Boolean masks over the genes: checkable (at least two other cohorts test the gene), replicated, and hit (replicated in the direction of
        the left-out cohort).
    """
    others = [name for cohorts in POWER_COHORTS.values() if dataset in cohorts for name in cohorts
              if name != dataset and (cohort_power.PARTS / f"{name}.npz").exists()]
    cohort, _, upper, lower, checkable, *_ = cohort_power.left_out_evidence(dataset, others)
    tested = SHARED["tested"]
    replicated = fisher_replicated_direction(upper[tested], lower[tested], ALPHA)
    return checkable[tested], replicated != 0, (replicated != 0) & (replicated == cohort["direction"][tested])


def replication_scores(dataset):
    """Scenario C: the lists of the real labels against the replicated genes, for every q and for the k best genes at q = 0.10.

    Args:
        dataset: The left-out cohort.

    Returns:
        Dict: counts (methods × (reported, found) × q) among the checkable genes; k (about 200 values), found (methods × k, -1 beyond the end
        of a list); T, the replicated genes.
    """
    checkable, replicated, hit = replicated_genes(dataset)
    with np.load(lists_file(dataset, REAL, 0)) as saved:
        first = np.where(checkable, saved["genes"][0], NOWHERE).astype(np.uint8)
    p, lists = np.array(SHARED["P"][0]), [np.flatnonzero(row <= MAIN_Q) for row in first]
    longest = max(map(len, lists))
    ks = np.unique(np.r_[np.geomspace(1, longest, 200).round(), [len(genes) for genes in lists if len(genes)]].astype(int))
    found = np.full((len(METHODS), len(ks)), -1)
    for m, genes in enumerate(lists):
        within = ks <= len(genes)
        found[m, within] = found_among_best(genes, p, hit, ks[within]) if len(genes) else 0
    counts = np.stack([np.stack([count_units(row, hit)[0], count_units(row[hit], np.ones(hit.sum(), dtype=bool))[0]]) for row in first])
    return dict(counts=counts, k=ks, found=found, T=replicated.sum())


def save_scores(dataset, processes, n_sets):
    """Step 4 for one cohort: one file per cell."""
    prepare(dataset)
    if dataset in REPLICATION_COHORTS and not result_file(dataset, "replicated", n_sets).exists():
        save(result_file(dataset, "replicated", n_sets), **replication_scores(dataset))
    cells = [cell for cell in (REAL, *cells_of(dataset)) if not result_file(dataset, slug(cell), n_sets).exists()]
    tasks = ([(REAL, 0, 1)] if REAL in cells else []) + tasks_of([cell for cell in cells if cell != REAL], n_sets)
    results = in_parallel(scores_task, tasks, processes, f"{dataset} scores")
    for cell in cells:
        parts = sorted((part[1:] for part in results if part[0] == cell), key=lambda part: part[0])
        save(result_file(dataset, slug(cell), n_sets), counts=np.concatenate([part[1] for part in parts]), T=np.concatenate([part[2] for part in parts]))


STEPS = {"maps": save_maps, "plant": save_planted, "lists": save_lists, "scores": save_scores}


def main():
    """Command line: some steps for some cohorts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--datasets", nargs="+", default=REAL_COHORTS, choices=REAL_COHORTS)
    parser.add_argument("--processes", type=int, default=24)
    parser.add_argument("--sets", type=int, default=N_SHUFFLES, help="Data sets per cell.")
    args = parser.parse_args()
    assert args.sets % SETS_PER_FILE == 0, f"--sets must be a multiple of {SETS_PER_FILE}"
    for dataset in args.datasets:
        for step in args.step:
            STEPS[step](dataset, args.processes, args.sets)


if __name__ == "__main__":
    main()
