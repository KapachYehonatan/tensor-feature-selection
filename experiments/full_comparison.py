"""E27: BH, BH + 10% filter, TreeBH and TreeBH + SAL in three scenarios, counted as genes, genome blocks, protein domains and species.

Each step reads only the files of the step before, so a later change restarts at the step it touches:

    python -m experiments.full_comparison_data --p-values --plant    steps 1 and 2: p-values and planted data sets
    python -m experiments.full_comparison --step maps                step 3: the unit of every gene at every level
    python -m experiments.full_comparison --step lists               step 4: every gene list of every method at every q
    python -m experiments.full_comparison --step scores              step 5: reported, false and found units of every list
    python -m experiments.full_comparison --step redundancy          step 6: correlations inside the lists
    python -m experiments.full_comparison --step at_k                step 7: reported, false and found units among the K best of every list
    python -m experiments.full_comparison --step curves              step 8: replicated genes found among the k best, up to the shortest list
    python -m experiments.full_comparison_summary                    tables and figures

Data sets: A, a planted signal (six cells) or nothing planted, one per label shuffle; "real", the real labels. Scenario B compares the lists
of the real labels with those of the shuffled labels (nothing planted).
Spec: docs/research_log.md, E27; definitions: docs/stages/3_test.md.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import gzip
import hashlib
import json
import os

import numpy as np

from datasets.annotations import gene_positions, read_mapping
from datasets.catalog import POWER_COHORTS
from datasets.loading import INPUTS, load
from evaluation.levels import first_list, nested_counts, units_with
from evaluation.selection import list_correlations
from experiments import cohort_power
from experiments.cache import CACHE
from experiments.full_comparison_data import EXPERIMENT, PLANTED_COHORTS, REAL_COHORTS, load_set, prepare
from experiments.global_null import N_SHUFFLES, SEED
from experiments.level_definitions import baseline_lists
from experiments.level_errors import SHARED, planted_species
from experiments.level_methods import CONFIRM_REAL, FILTER, NOTHING, PLANTED, STRENGTHS, TREE, in_parallel
from methods.clustering.aggregation import standardized_ranks
from methods.preprocessing import prevalence_filter

METHODS = ("BH", FILTER, TREE, "TreeBH, SAL")
QS = (.01, .025, .05, .10, .20, .30, .50)
MAIN_Q = QS.index(.10)
NOWHERE = np.iinfo(np.uint8).max  # "first q" of a gene that is never reported
REAL = "real"
ALONE_CELLS = (*PLANTED, NOTHING)
SETS_PER_FILE = 37  # 999 = 27 × 37
BLOCK, WIDE_BLOCK = 10, 20  # positions per genome block (main, sensitivity)
LEVELS = ("gene", "block", "domain", "species", "block of 20", "block, placed genes", "domain, annotated genes", "cluster, average", "cluster, complete", "SAL cluster")
MAIN_LEVELS = LEVELS[:4]
KS = (5, 10, 20, 50, 100, 200, 500, 1000)
AT_LEVELS = ("gene", "species")  # levels of step 7
AT_KS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000)
N_REDUNDANCY = 100  # planted data sets per cell, and shuffles of the reference line
MAPS, LISTS = CACHE / "level_maps", CACHE / "gene_lists"
REPLICATION_COHORTS = ("WirbelJ_2018", "YachidaS_2019", "YuJ_2015", "ZellerG_2014", "FengQ_2015")  # scenario C: colorectal cancer only
N_RANDOM = 100  # random gene lists per method in scenario C


# ---------- Saving ----------

def settings_tag():
    """Settings that the saved lists depend on, stored in every file and compared on loading."""
    return json.dumps(dict(methods=METHODS, q=QS, seed=SEED, shuffles=N_SHUFFLES))


def code_tag():
    """First 12 digits of the SHA-256 of the modules that make the lists."""
    root = EXPERIMENT.folder.parents[2]
    files = ("experiments/full_comparison.py", "experiments/full_comparison_data.py", "experiments/level_definitions.py", "methods/correction.py")
    return json.dumps({file: hashlib.sha256((root / file).read_bytes()).hexdigest()[:12] for file in files})


def save(file, **arrays):
    """Write a compressed file under a temporary name, then rename it, so that an interrupted write is never taken for a finished file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(partial, settings=settings_tag(), code=code_tag(), **arrays)
    partial.rename(file)


def slug(cell):
    """A cell name as part of a file name."""
    return cell.replace(", ", "_").replace(" ", "_")


def result_file(dataset, name, n_sets):
    """File of steps 5 and 6. A run with fewer data sets than the full one is a pilot, with its own folder."""
    folder = EXPERIMENT.tables / "parts" if n_sets == N_SHUFFLES else EXPERIMENT.folder / "pilot"
    return folder / f"{dataset}_{name}.npz"


def is_saved(file):
    """Whether a file exists. A file made with other settings stops the run instead of being overwritten."""
    if not file.exists():
        return False
    with np.load(file) as saved:
        settings = json.loads(str(saved["settings"]))
        settings.pop("copy_lag", None)  # files from before 2026-12-27 also name a setting of the removed joint test
        assert json.dumps(settings) == settings_tag(), f"{file} was made with other settings; move it away first"
    return True


# ---------- Step 3: the unit of every gene at every level ----------

def number_units(*columns):
    """Number the distinct rows of some columns 0..U-1."""
    return np.unique(np.column_stack(columns), axis=0, return_inverse=True)[1].ravel()


def own_units(units, has_unit):
    """Give every gene without a unit one of its own.

    Args:
        units: Unit 0..U-1 per gene (any value where has_unit is False).
        has_unit: Boolean mask.

    Returns:
        Unit per gene, numbered without gaps.
    """
    alone = np.cumsum(~has_unit)
    return np.unique(np.where(has_unit, units, units.max() + alone), return_inverse=True)[1]


def save_maps(dataset, processes):
    """Step 3: genome, position, blocks and protein domains of every tested gene of one cohort, and the clusters of the side check.

    Args:
        dataset: Dataset name.
        processes: Workers that read the pangenome files.
    """
    file = MAPS / f"{dataset}.npz"
    if is_saved(file):
        return
    prepare(dataset, processes)
    data, species = load(dataset), SHARED["species"]
    axes = data.feature_axes[prevalence_filter(data.X, EXPERIMENT.prevalence, EXPERIMENT.min_samples)]
    species_names, families = [np.array(gzip.open(INPUTS / dataset / f"{axis}.txt.gz", "rt").read().split(), dtype=object)[axes[:, column]]
                               for column, axis in enumerate(("bacteria", "genes"))]
    # Genome and position of every gene
    names = np.unique(species_names)
    with ProcessPoolExecutor(processes) as pool:
        positions = dict(zip(names, pool.map(gene_positions, names, chunksize=4)))
    places = [positions[name].get(family) for name, family in zip(species_names, families)]
    placed = np.array([place is not None for place in places])
    genome = np.unique([place[0] if place else "" for place in places], return_inverse=True)[1]
    position = np.array([place[1] if place else -1 for place in places])
    blocks = {f"block_{width}": own_units(number_units(species, genome, position // width), placed) for width in (BLOCK, WIDE_BLOCK)}
    # Domains: a gene counts in each of its domains, a gene without one is a unit of its own
    genes_of = {}
    for gene, family in enumerate(families):
        genes_of.setdefault(family, []).append(gene)
    pairs = np.array([(gene, domain) for domain, (_, members) in enumerate(read_mapping("map_pfam_uniref90.txt.gz", genes_of))
                      for family in members for gene in genes_of[family]])
    pairs = np.unique(pairs, axis=0)
    units = number_units(species[pairs[:, 0]], pairs[:, 1])
    without = np.setdiff1d(np.arange(len(species)), pairs[:, 0])
    clusters = {name: SHARED["levels"][family]["r = 0.7"] for name, family in (("cluster_average", "average linkage"), ("cluster_complete", "main"))}
    save(file, species=species, species_names=species_names.astype(str), families=families.astype(str), placed=placed, genome=genome, position=position,
         domain_members=np.concatenate([pairs[:, 0], without]), domain_units=np.concatenate([units, units.max() + 1 + np.arange(len(without))]),
         annotated=~np.isin(np.arange(len(species)), without), sal=SHARED["sal"], **blocks, **clusters)
    print(f"{dataset}: maps; position {placed.mean():.3f}, domain {1 - len(without) / len(species):.3f}", flush=True)


def load_levels(dataset):
    """The levels of one cohort in the form of evaluation/levels.py: name -> (members, units, n_units). SAL's own clusters are added per data
    set (sal_level).

    Args:
        dataset: Dataset name.

    Returns:
        Dict level name -> level, in the order of LEVELS.
    """
    with np.load(MAPS / f"{dataset}.npz") as saved:
        maps = dict(saved)
    genes = np.arange(len(maps["species"]))
    whole = lambda units: (genes, units, units.max() + 1)
    domain = maps["domain_members"], maps["domain_units"], maps["domain_units"].max() + 1
    def only(level, kept):
        """The level without the genes outside a mask."""
        rows = kept[level[0]]
        return level[0][rows], level[1][rows], level[2]
    levels = {"gene": whole(genes), "block": whole(maps["block_10"]), "domain": domain, "species": whole(maps["species"]),
              "block of 20": whole(maps["block_20"]), "block, placed genes": only(whole(maps["block_10"]), maps["placed"]),
              "domain, annotated genes": only(domain, maps["annotated"]), "cluster, average": whole(maps["cluster_average"]),
              "cluster, complete": whole(maps["cluster_complete"]), "SAL cluster": whole(maps["sal"])}
    assert tuple(levels) == LEVELS
    return levels


# ---------- Step 4: the gene lists ----------

def nested_lists(p, species, sal):
    """The lists of every method at every q, as the first q that reports each gene. A larger q only adds genes, which is checked.

    Args:
        p: P-value per gene.
        species, sal: Species and SAL cluster per gene.

    Returns:
        Methods × genes, uint8: position in QS of the smallest q that reports the gene, NOWHERE if none does.
    """
    first = np.full((len(METHODS), len(p)), NOWHERE, dtype=np.uint8)
    for k in reversed(range(len(QS))):
        for m, found in enumerate(baseline_lists(p, species, sal, None, None, QS[k], METHODS).values()):
            assert k == len(QS) - 1 or not np.any(found & (first[m] == NOWHERE)), f"{METHODS[m]}: a gene is lost when q grows"
            first[m, found] = k
    return first


def data_set(cell, index):
    """One data set of a cell of ALONE_CELLS, or of the real labels.

    Args:
        cell: Name of the cell.
        index: Position of the shuffle.

    Returns:
        p, species, SAL cluster per gene.
    """
    p, sal = (np.array(SHARED["P"][0]), SHARED["sal"]) if cell == REAL else load_set(cell, index)[::2]
    return p, SHARED["species"], sal


def lists_file(dataset, cell, start):
    """File with the lists of the data sets start, start + 1, ... of one cell."""
    return LISTS / dataset / f"{slug(cell)}_{start:03d}.npz"


def lists_task(task):
    """Run every method on some data sets of one cell and save the lists: per data set and method, the reported genes in increasing order
    (as differences, which compress well) and the first q of each.

    Args:
        task: (cell, first index, number of data sets).
    """
    cell, start, n_sets = task
    file = lists_file(SHARED["dataset"], cell, start)
    if is_saved(file):
        return
    genes, first_q, lengths = [], [], []
    for index in range(start, start + n_sets):
        for first in nested_lists(*data_set(cell, index)):
            listed = np.flatnonzero(first != NOWHERE)
            genes.append(np.diff(listed, prepend=0).astype(np.int32))
            first_q.append(first[listed])
            lengths.append(len(listed))
    save(file, genes=np.concatenate(genes), first_q=np.concatenate(first_q), lengths=np.array(lengths).reshape(n_sets, len(METHODS)))


def read_lists(dataset, cell, start):
    """The lists saved by lists_task.

    Args:
        dataset, cell, start: As in lists_file.

    Yields:
        Per data set, one (genes, first q) pair per method.
    """
    with np.load(lists_file(dataset, cell, start)) as saved:
        genes, first_q, lengths = saved["genes"], saved["first_q"], saved["lengths"]
    ends = np.cumsum(lengths.ravel()).reshape(lengths.shape)
    for row_ends, row in zip(ends, lengths):
        yield [(np.cumsum(genes[end - n:end]), first_q[end - n:end]) for end, n in zip(row_ends, row)]


def tasks_of(cells, n_sets):
    """Tasks (cell, first index, number of data sets) that cover n_sets data sets of every cell."""
    return [(cell, start, min(SETS_PER_FILE, n_sets - start)) for start in range(0, n_sets, SETS_PER_FILE) for cell in cells]


def cells_of(dataset):
    """The cells of a cohort: planted data only where a signal was planted."""
    return (NOTHING,) if dataset in CONFIRM_REAL else ALONE_CELLS


def save_lists(dataset, processes, n_sets):
    """Step 4 for one cohort."""
    prepare(dataset, processes)
    in_parallel(lists_task, [(REAL, 0, 1), *tasks_of(cells_of(dataset), n_sets)], processes, f"{dataset} lists")


# ---------- Step 5: scores ----------

COUNTS = ("R", "V", "F", "chance R", "chance V", "chance F")  # reported, false, found; the same for random genes


def first_per_gene(n, genes, first_q):
    """The first q of every gene, NOWHERE for genes that are not listed."""
    first = np.full(n, NOWHERE, dtype=np.uint8)
    first[genes] = first_q
    return first


def count_list(genes, first_q, truth, true_units, levels, rng):
    """All counts of one nested family of lists.

    Args:
        genes, first_q: Reported genes and the first q of each.
        truth: Boolean mask of the true genes (all False where the truth is unknown).
        true_units: Dict name -> units with a true gene.
        levels: Dict name -> level.
        rng: Random generator of the random lists.

    Returns:
        Array, levels × COUNTS × q.
    """
    n = len(truth)
    first = first_per_gene(n, genes, first_q)
    chance = first_per_gene(n, rng.choice(n, len(genes), replace=False), first_q)  # as many random genes at every q
    counts = np.zeros((len(levels), len(COUNTS), len(QS)), dtype=np.int32)
    for k, (name, level) in enumerate(levels.items()):
        counts[k, :3] = nested_counts(first, truth, true_units[name], level, len(QS))
        counts[k, 3:6] = nested_counts(chance, truth, true_units[name], level, len(QS))
    return counts


def scores_task(task):
    """Score the saved lists of one file.

    Args:
        task: (cell, first index, number of data sets).

    Returns:
        cell, first index, counts (data sets × methods × levels × COUNTS × q), T (data sets × levels), and the reported genes inside the
        species with a true gene (data sets × methods × q).
    """
    cell, start, n_sets = task
    levels, species = dict(SHARED["unit_levels"]), SHARED["species"]
    counts = np.zeros((n_sets, len(METHODS), len(LEVELS), len(COUNTS), len(QS)), dtype=np.int32)
    T, inside = np.zeros((n_sets, len(LEVELS)), dtype=np.int32), np.zeros((n_sets, len(METHODS), len(QS)), dtype=np.int32)
    for s, lists in enumerate(read_lists(SHARED["dataset"], cell, start)):
        truth = np.zeros(len(species), dtype=bool)
        if cell in PLANTED:
            _, truth, sal = load_set(cell, start + s)
            levels["SAL cluster"] = np.arange(len(sal)), sal, sal.max() + 1
        true_units = {name: units_with(truth, level) for name, level in levels.items()}
        T[s] = [np.count_nonzero(units) for units in true_units.values()]
        for m, (genes, first_q) in enumerate(lists):
            rng = np.random.default_rng([SEED, start + s, m, hash_name(cell)])
            counts[s, m] = count_list(genes, first_q, truth, true_units, levels, rng)
            inside[s, m] = np.cumsum(np.bincount(first_q[true_units["species"][species[genes]]], minlength=len(QS)))
    return cell, start, counts, T, inside


def hash_name(name):
    """A fixed number for a name (part of a seed)."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def save_scores(dataset, processes, n_sets):
    """Step 5 for one cohort: one file per cell with the counts of every data set, method, level and q."""
    if dataset in REPLICATION_COHORTS and not is_saved(result_file(dataset, "replicated", n_sets)):
        save(result_file(dataset, "replicated", n_sets), **replication_counts(dataset))
    prepare_scores(dataset)
    cells = [cell for cell in (REAL, *cells_of(dataset)) if not is_saved(result_file(dataset, slug(cell), n_sets))]
    tasks = [(cell, start, 1 if cell == REAL else size) for cell, start, size in tasks_of(cells, n_sets) if cell != REAL or start == 0]
    results = in_parallel(scores_task, tasks, processes, f"{dataset} scores")
    for cell in cells:
        parts = sorted((part[1:] for part in results if part[0] == cell), key=lambda part: part[0])
        counts, T, inside = (np.concatenate([part[k] for part in parts]) for k in (1, 2, 3))
        save(result_file(dataset, slug(cell), n_sets), counts=counts, T=T, inside=inside, axes=json.dumps(["data set", METHODS, LEVELS, COUNTS, QS]))


def prepare_scores(dataset):
    """Fill SHARED with what the scores need. No abundances are read: the p-values are only opened for load_set."""
    levels = load_levels(dataset)
    SHARED.clear()
    SHARED.update(dataset=dataset, unit_levels=levels, species=levels["species"][1], sal=levels["SAL cluster"][1],
                  P=np.load(CACHE / "label_p" / f"{dataset}.npy", mmap_mode="r"))


def replicated_genes(dataset):
    """The genes that replicate in the other cohorts of the disease (E24).

    Args:
        dataset: The left-out cohort.

    Returns:
        Boolean masks over the genes: checkable (at least two other cohorts test the gene), replicated, and hit (replicated in the direction of
        the left-out cohort).
    """
    others = [name for cohorts in POWER_COHORTS.values() if dataset in cohorts for name in cohorts
              if name != dataset and (cohort_power.PARTS / f"{name}.npz").exists()]
    cohort, _, _, _, checkable, _, lists, _ = cohort_power.left_out_evidence(dataset, others)
    replicated = lists[cohort_power.MAIN]
    return checkable, replicated != 0, (replicated != 0) & (replicated == cohort["direction"])


def replication_counts(dataset):
    """Scenario C: the lists of the real labels against the genes that replicate in the other cohorts of the disease (E24).

    A reported gene counts if at least two other cohorts test it, and is found if it is on the list of replicated genes with the same direction.

    Args:
        dataset: The left-out cohort.

    Returns:
        Dict: counts (methods × levels × 4 × q: reported and found units, and their means over random lists of the same length), T (replicated
        units per level).
    """
    checkable, replicated, hit = replicated_genes(dataset)
    levels, n = load_levels(dataset), len(hit)
    rng = np.random.default_rng([SEED, hash_name(dataset)])

    def reported_and_found(first, level):
        """Reported and found units at every q."""
        return [np.cumsum(np.bincount(first_list(np.where(mask, first, NOWHERE).astype(np.uint8), level), minlength=NOWHERE + 1)[:len(QS)])
                for mask in (checkable, hit)]

    counts = np.zeros((len(METHODS), len(LEVELS), 4, len(QS)))
    for m, (genes, first_q) in enumerate(next(read_lists(dataset, REAL, 0))):
        chance = [first_per_gene(n, rng.choice(n, len(genes), replace=False), first_q) for _ in range(N_RANDOM)]
        for k, level in enumerate(levels.values()):
            counts[m, k, :2] = reported_and_found(first_per_gene(n, genes, first_q), level)
            counts[m, k, 2:] = np.mean([reported_and_found(first, level) for first in chance], axis=0)
    T = np.array([len(np.unique(units[replicated[members]])) for members, units, _ in levels.values()])
    return dict(counts=counts, T=T)


# ---------- Step 6: redundancy ----------

def top_items(genes, p, units, k):
    """The k best genes of a list, or the best gene of each of its k best units, in increasing order of p.

    Args:
        genes: Reported genes.
        p: P-value per gene.
        units: Unit per gene.
        k: Largest number of items.

    Returns:
        Gene indices, at most k.
    """
    ordered = genes[np.argsort(p[genes], kind="stable")]
    return ordered[np.sort(np.unique(units[ordered], return_index=True)[1])[:k]]


def redundancy_rows(values_of, y, p, lists, levels, n_correlations):
    """Mean and nearest-neighbour correlation of the Top-K items of every list and level.

    Args:
        values_of: Function genes -> samples × genes array.
        y: Labels of the data set.
        p: P-value per gene.
        lists: One array of reported genes per method.
        levels: Dict name -> unit per gene.
        n_correlations: Items whose correlation matrix is kept.

    Returns:
        values (lists × levels × KS × 4 metrics, NaN if the list has fewer than K items), top (lists × levels × largest K, -1 where empty) and
        the correlation matrices of the best items (float16, NaN where empty).
    """
    out = np.full((len(lists), len(levels), len(KS), 4), np.nan, dtype=np.float32)
    top = np.full((len(lists), len(levels), max(KS)), -1, dtype=np.int32)
    correlations = np.full((len(lists), len(levels), n_correlations, n_correlations), np.nan, dtype=np.float16)
    for i, genes in enumerate(lists):
        for j, units in enumerate(levels.values()):
            items = top_items(genes, p, units, max(KS))
            top[i, j, :len(items)] = items
            if not len(items):
                continue
            values = values_of(items)
            for k, size in enumerate(KS):
                if size <= len(items):
                    out[i, j, k] = list(list_correlations(values[:, :size], y).values())
            ranks = standardized_ranks(values[:, :n_correlations])
            correlations[i, j, :ranks.shape[1], :ranks.shape[1]] = ranks.T @ ranks / len(y)
    return out, top, correlations


def redundancy_task(task):
    """Redundancy of one data set: the lists of the methods at q = 0.10; for shuffled labels, the genes with the smallest p-values.

    Args:
        task: (cell, index). REAL has one data set.

    Returns:
        cell, index and the output of redundancy_rows.
    """
    cell, index = task
    X, units = SHARED["X"], {"gene": np.arange(len(SHARED["species"])), "block": SHARED["block"], "species": SHARED["species"]}
    y = SHARED["labels"] if cell == REAL else SHARED["Y"][index]
    p = SHARED["P"][0] if cell == REAL else load_set(cell, index)[0]
    column_of, planted = np.full(len(p), -1), None
    if cell in PLANTED:  # abundances with the signal, rebuilt from the seed
        kind, strength = PLANTED[cell]
        parts = [(genes[columns], values[:, columns]) for genes, values, columns, _ in planted_species(kind, index, *STRENGTHS[strength])]
        changed, planted = np.concatenate([part[0] for part in parts]), np.concatenate([part[1] for part in parts], axis=1)
        column_of[changed] = np.arange(len(changed))

    def values_of(genes):
        """Abundances of some genes in this data set."""
        values = X[:, genes].toarray()
        rows = column_of[genes] >= 0
        if rows.any():
            values[:, rows] = planted[:, column_of[genes[rows]]]
        return values

    if cell == NOTHING:
        lists = [np.arange(len(p))]
    else:
        start = index // SETS_PER_FILE * SETS_PER_FILE
        family = next(lists for k, lists in enumerate(read_lists(SHARED["dataset"], cell, start), start) if k == index)
        lists = [genes[first_q <= MAIN_Q] for genes, first_q in family]
    return cell, index, *redundancy_rows(values_of, y, p, lists, units, max(KS) if cell == REAL else 100)


def save_redundancy(dataset, processes, n_sets):
    """Step 6 for one cohort: real labels, the first planted data sets, and the reference line under shuffled labels."""
    cells = [cell for cell in (REAL, NOTHING, *(PLANTED if dataset in PLANTED_COHORTS else ()))
             if not is_saved(result_file(dataset, f"redundancy_{slug(cell)}", n_sets))]
    prepare(dataset, processes)
    SHARED.update(labels=load(dataset).y, block=load_levels(dataset)["block"][1])
    tasks = [(cell, k) for cell in cells for k in range(1 if cell == REAL else min(N_REDUNDANCY, n_sets))]
    results = in_parallel(redundancy_task, tasks, processes, f"{dataset} redundancy", ordered=True)
    for cell in cells:
        rows = [part[2:] for part in results if part[0] == cell]
        values, top, correlations = (np.stack(column) for column in zip(*rows))
        save(result_file(dataset, f"redundancy_{slug(cell)}", n_sets), values=values, top=top, correlations=correlations)


# ---------- Step 7: the K best of every list ----------

def counts_at_k(genes, p, hit, units, true_units):
    """Reported, false and found units among the K best units of a list, for every K. A list with fewer than K units counts as a whole.

    Args:
        genes: Reported genes.
        p: P-value per gene. A unit is ranked by its best reported gene.
        hit: Boolean mask of the true genes.
        units: Unit 0..U-1 per gene.
        true_units: Boolean mask of the units with a true gene.

    Returns:
        Array 3 × AT_KS: reported units, those without a true gene, and those in which a true gene is reported.
    """
    items = units[top_items(genes, p, units, len(genes))]
    found = np.zeros(len(true_units), dtype=bool)
    found[units[genes[hit[genes]]]] = True
    reported = np.minimum(AT_KS, len(items))
    return np.array([reported, *(np.concatenate([[0], np.cumsum(mask[items])])[reported] for mask in (~true_units, found))])


def at_k_task(task):
    """Step 7 for the lists of one file at q = 0.10.

    Args:
        task: (cell, first index, number of data sets).

    Returns:
        cell, first index, counts (data sets × methods × AT_LEVELS × 3 × AT_KS) and T (data sets × AT_LEVELS).
    """
    cell, start, n_sets = task
    units = [np.arange(len(SHARED["species"])), SHARED["species"]]
    counts, T = np.zeros((n_sets, len(METHODS), len(units), 3, len(AT_KS)), dtype=np.int32), np.zeros((n_sets, len(units)), dtype=np.int32)
    for s, lists in enumerate(read_lists(SHARED["dataset"], cell, start)):
        p, truth, _ = load_set(cell, start + s)
        true_units = [np.bincount(of, truth) > 0 for of in units]
        T[s] = [mask.sum() for mask in true_units]
        for m, (genes, first_q) in enumerate(lists):
            counts[s, m] = [counts_at_k(genes[first_q <= MAIN_Q], p, truth, *pair) for pair in zip(units, true_units)]
    return cell, start, counts, T


def save_at_k(dataset, processes, n_sets):
    """Step 7 for one cohort: planted signal, and the real labels against the replicated genes (genes that no two other cohorts test are left out)."""
    prepare_scores(dataset)
    axes = json.dumps(["data set", METHODS, AT_LEVELS, ["reported", "false", "found"], AT_KS])
    file = result_file(dataset, "at_k_replicated", n_sets)
    if dataset in REPLICATION_COHORTS and not is_saved(file):
        (checkable, replicated, hit), species = replicated_genes(dataset), SHARED["species"]
        lists = [genes[(first_q <= MAIN_Q) & checkable[genes]] for genes, first_q in next(read_lists(dataset, REAL, 0))]
        pairs = [(units, np.bincount(units, replicated) > 0) for units in (np.arange(len(species)), species)]
        save(file, counts=np.array([[[counts_at_k(genes, SHARED["P"][0], hit, *pair) for pair in pairs] for genes in lists]]),
             T=np.array([[mask.sum() for _, mask in pairs]]), axes=axes)
    cells = [cell for cell in (PLANTED if dataset in PLANTED_COHORTS else ()) if not is_saved(result_file(dataset, f"at_k_{slug(cell)}", n_sets))]
    results = in_parallel(at_k_task, tasks_of(cells, n_sets), processes, f"{dataset} at K") if cells else []
    for cell in cells:
        parts = sorted((part[1:] for part in results if part[0] == cell), key=lambda part: part[0])
        save(result_file(dataset, f"at_k_{slug(cell)}", n_sets), counts=np.concatenate([part[1] for part in parts]), T=np.concatenate([part[2] for part in parts]), axes=axes)


# ---------- Step 8: replicated genes found as the list grows ----------

def found_among_best(genes, p, hit, ks):
    """True genes among the k best genes of a list.

    Args:
        genes: Reported genes.
        p: P-value per gene.
        hit: Boolean mask of the true genes.
        ks: Numbers of genes kept, at most the length of the list.

    Returns:
        Number of true genes for every k.
    """
    best = genes[np.argsort(p[genes], kind="stable")]
    return np.cumsum(hit[best])[np.asarray(ks) - 1]


def save_curves(dataset, _, n_sets):
    """Step 8 for one cohort: real labels, q = 0.10, confirmable genes. About 200 values of k, up to the shortest list of the four methods."""
    file = result_file(dataset, "replicated_curve", n_sets)
    if dataset not in REPLICATION_COHORTS or is_saved(file):
        return
    prepare_scores(dataset)
    checkable, replicated, hit = replicated_genes(dataset)
    lists = [genes[(first_q <= MAIN_Q) & checkable[genes]] for genes, first_q in next(read_lists(dataset, REAL, 0))]
    ks = np.unique(np.geomspace(1, min(map(len, lists)), 200).round().astype(int))
    save(file, k=ks, found=np.array([found_among_best(genes, SHARED["P"][0], hit, ks) for genes in lists]), T=replicated.sum(),
         axes=json.dumps([METHODS, "k"]))


STEPS = {"maps": lambda dataset, processes, _: save_maps(dataset, processes), "lists": save_lists, "scores": save_scores, "redundancy": save_redundancy,
         "at_k": save_at_k, "curves": save_curves}


def main():
    """Command line: one step for some cohorts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", nargs="+", choices=STEPS, required=True)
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
