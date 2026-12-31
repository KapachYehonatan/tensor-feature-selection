"""E29: TreeBH against flat abundance tables, for species, MetaCyc pathways and Pfam domains, in the three scenarios of E27.

A unit is one species, pathway or Pfam. Flat tests the total abundance of a unit; TreeBH and TreeBH + SAL combine the p-values of its genes. Every method
is saved as one p-value per unit (methods/correction.py, unit_p_values), so a list at any level q is BH (or BY) over saved numbers. Each step reads only
the files of the steps before, and finished files are skipped:

    python -m datasets.acquisition.flat_tables                published species and pathway tables, genes of unknown species
    python -m experiments.level_benchmark --step maps         step 1: units, their genes, the flat tables before planting, SAL clusters
    python -m experiments.level_benchmark --step labels       step 2: p-value of every unit under the real labels and 999 shuffles
    python -m experiments.level_benchmark --step plant        step 3: the same after planting a signal, with the kind of every unit
    python -m experiments.level_benchmark --step scores       step 4: reported units of every list; replicated units
    python -m experiments.level_benchmark_summary             tables and figures

Genes: the tested genes of a known species first, then those of unknown species, both only if they belong to a unit.
Spec: docs/research_log.md, E29; definitions: docs/stages/3_test.md.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing import get_context
import argparse
import gzip
import time

import numpy as np
import pandas as pd
from scipy import sparse, stats

from datasets.acquisition.flat_tables import COHORTS, FLAT
from datasets.annotations import METACYC, PUBLISHED_PATHWAYS, pfam_pairs, reaction_pairs
from datasets.loading import INPUTS, load
from evaluation.correction import fisher_replicated_direction, label_permutations
from experiments import cohort_power, reference_units
from experiments.cache import CACHE
from experiments.full_comparison import MAPS as E27_MAPS, QS, REPLICATION_COHORTS, slug
from experiments.full_comparison_data import LABEL_P
from experiments.global_null import ALPHA, N_SHUFFLES, SEED
from experiments.level_errors import implant
from experiments.level_methods import in_parallel
from experiments.pathway_comparison import save
from methods.clustering.signed_average import centered_ranks, refit_clusters
from methods.correction import step_up, unit_p_values
from methods.preprocessing import prevalence_filter
from methods.quantification import pathway_abundance, reactions_of, read_structures
from methods.statistical_tests import mann_whitney_exact, mann_whitney_one_sided

EXPERIMENT = replace(reference_units.EXPERIMENT, name="level_benchmark", workers=1)
LEVELS = ("species", "pathway", "pfam")
TREE_P = {"tree": ("simes", False, False), "sal": ("simes", True, False), "cct": ("cct", False, False), "cct sal": ("cct", True, False), "pc": ("pc", False, False),
          "pc sal": ("pc", True, False), "tree BY": ("simes", False, True), "sal BY": ("simes", True, True)}  # p-value -> (combination, with clusters, adjusted)
PC_SHARE = .10  # partial conjunction: at least this share of the genes (or clusters) of a unit
EVIDENCE = ("flat", *TREE_P)
METHODS = {"Flat + BH": ("flat", "bh"), "TreeBH": ("tree", "bh"), "TreeBH + SAL": ("sal", "bh"), "TreeBH-CCT": ("cct", "bh"), "TreeBH-CCT + SAL": ("cct sal", "bh"),
           "TreeBH-PC": ("pc", "bh"), "TreeBH-PC + SAL": ("pc sal", "bh"),
           "Flat + BY": ("flat", "by"), "TreeBH, BY": ("tree BY", "by"), "TreeBH + SAL, BY": ("sal BY", "by")}  # method -> (p-value, step-up over the units)
STRENGTHS = {"moderate": (2., .2), "weak": (1.5, .1)}  # abundance scaling, prevalence shift; moderate as in Wirbel et al. 2024
SCENARIOS = {"species": ("whole species", "low-abundance species", "strain change"),
             "pathway": ("whole unit", "one copy", "mixed copies"), "pfam": ("whole unit", "one copy", "mixed copies")}
CELLS = (("species", "whole species", "moderate"), ("species", "whole species", "weak"), ("species", "low-abundance species", "moderate"),
         ("species", "strain change", "moderate"),
         *((level, *cell) for level in ("pathway", "pfam") for cell in (("whole unit", "weak"), ("one copy", "moderate"), ("mixed copies", "moderate"))))
BLOOM = CELLS[0]  # also scored for pathways and Pfams, where nothing is a target
TARGET_SHARE = {"species": .10, "pathway": .05, "pfam": .10}
LOW_PREVALENCE = .25  # a low-abundance species is detected in a smaller share of the samples (75th percentile 0)
BLOCK_GENES = 50  # neighbouring genes of a strain change
MIN_COPY, MIN_COPIES, AGAINST = 5, 4, .25  # genes of "one copy"; copies of "mixed copies", and the share of them that goes the other way
UNTOUCHED, LINKED, TARGET = range(3)  # kind of a unit in a planted data set
N_SETS, SETS_PER_FILE, PILOT_SETS = 200, 5, 40
MIN_REBUILT = .95  # smallest median Spearman correlation between rebuilt and published pathways
ZERO = 1e-12  # abundances below it are rounding errors of a changed total
GENES_AT_ONCE, LABELS_AT_ONCE = 4000, 100
FILES = CACHE / "level_benchmark"
MATRIX_GB, LARGE_GB = 130, 1  # memory for the distance matrices of all workers together; smaller matrices are not counted
ROOM, FREE_GB = get_context("fork").Condition(), get_context("fork").Value("d", MATRIX_GB, lock=False)  # shared by the forked workers
SHARED = {}  # the arrays of one cohort, read by the forked workers


def step_file(dataset, name):
    """A file of steps 1 to 3."""
    return FILES / dataset / f"{name}.npz"


def number_clusters(labels):
    """Labels per unit (each from 0) as one array without repeated numbers."""
    offsets = np.cumsum([0] + [part.max() + 1 for part in labels])
    return np.concatenate([part + offset for part, offset in zip(labels, offsets)])


def test_table(table, Y, workers=1):
    """Exact Mann-Whitney p-value of every column of a flat table; 1 for a constant column.

    Args:
        table: Samples × units.
        Y: Label vectors.
        workers: Threads.

    Returns:
        P-values, labels × units.
    """
    p, varies = np.ones((len(Y), table.shape[1])), (table != table[0]).any(axis=0)
    if varies.any():
        p[:, varies] = mann_whitney_exact(sparse.csc_matrix(table[:, varies]), workers=workers)(Y)
    return p


# ---------- Step 1: units, genes, flat tables, clusters ----------

def pathway_table(structures, names, reactions, reaction_names):
    """Rebuild pathway abundances from reaction abundances.

    Args:
        structures: Output of read_structures.
        names: The pathways to compute.
        reactions: Samples × reactions.
        reaction_names: Dict reaction -> column.

    Returns:
        Samples × pathways.
    """
    table = np.empty((len(reactions), len(names)))
    for column, name in enumerate(names):
        structure, keys = structures[name]
        scores = {reaction: reactions[:, reaction_names[reaction]] for reaction in reactions_of(structure) if reaction in reaction_names}
        table[:, column] = pathway_abundance(structure, keys, scores, len(reactions))
    return table


@contextmanager
def matrix_memory(n_genes):
    """Wait until the distance matrix of a unit fits in the memory that all workers share, and hold that memory during the block.

    Without it, several workers cluster the largest species at once (77,139 genes in one matrix, 24 GB each, in YuJ_2015) and the run passes its memory cap.

    Args:
        n_genes: Genes of the unit, an upper bound for the genes clustered in one matrix.
    """
    need = min(n_genes ** 2 / 2 * 8 / 1e9, MATRIX_GB)
    if need < LARGE_GB:
        yield
        return
    with ROOM:
        ROOM.wait_for(lambda: FREE_GB.value >= need)
        FREE_GB.value -= need
    try:
        yield
    finally:
        with ROOM:
            FREE_GB.value += need
            ROOM.notify_all()


def first_fit(task):
    """SAL groups and clusters of one unit before planting."""
    level, unit = task
    maps = SHARED[level]
    genes = maps["genes"][maps["bounds"][unit]:maps["bounds"][unit + 1]]
    with matrix_memory(len(genes)):
        return refit_clusters(SHARED["ranks"][genes])


def base_ranks(X, threads):
    """Centered ranks of every gene, genes × samples."""
    X, ranks = X.tocsc(), np.empty(X.shape[::-1], dtype=np.float32)

    def fill(start):
        """Ranks of some genes."""
        ranks[start:start + GENES_AT_ONCE] = centered_ranks(np.ascontiguousarray(X[:, start:start + GENES_AT_ONCE].toarray().T))
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, range(0, X.shape[1], GENES_AT_ONCE)))
    return ranks


def indicator(rows, columns, shape):
    """Sparse 0/1 matrix with ones at (rows, columns)."""
    return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape)


def family_terms(totals, all_families, tested, find):
    """Total abundance of every term (reaction or Pfam) and the terms of the tested genes.

    Args:
        totals: Samples × gene families, all species together.
        all_families: The family names.
        tested: Tested genes × families, 0/1.
        find: reaction_pairs or pfam_pairs.

    Returns:
        Samples × terms (dense), tested genes × terms (sparse) and the term names.
    """
    members, terms, names = find(all_families)
    of_family = indicator(members, terms, (len(all_families), len(names)))
    return np.asarray((totals @ of_family).todense()), (tested @ of_family).tocsr(), names


def units_of(gene_unit, table, names):
    """The units of one level: prevalent in the flat table and with a tested gene.

    Args:
        gene_unit: Tested genes × units, sparse.
        table: Samples × units, the flat table of the real data.
        names: Unit names.

    Returns:
        Dict with one entry per copy of a gene (genes, units), the names, and the flat table.
    """
    gene_unit = gene_unit.tocsc()
    prevalent = np.zeros(table.shape[1], dtype=bool)
    prevalent[prevalence_filter(sparse.csc_matrix(table), EXPERIMENT.prevalence, EXPERIMENT.min_samples)] = True
    kept = np.flatnonzero(prevalent & (np.diff(gene_unit.indptr) > 0))
    gene_unit = gene_unit[:, kept]
    gene_unit.sort_indices()
    return dict(genes=gene_unit.indices.astype(np.int64), units=np.repeat(np.arange(len(kept)), np.diff(gene_unit.indptr)), names=names[kept].astype(str), published=table[:, kept])


def save_maps(dataset, processes, _):
    """Step 1 for one cohort."""
    if step_file(dataset, "maps").exists():
        return
    start, data = time.time(), load(dataset)
    with np.load(E27_MAPS / f"{dataset}.npz") as saved:
        species_of, families, placed = saved["species_names"], saved["families"], saved["placed"]
        genome, position = np.where(placed, saved["genome"], -1), saved["position"]
    with np.load(FLAT / dataset / "tables.npz") as saved:
        published = dict(saved)
    with np.load(FLAT / dataset / "families.npz") as saved:
        unknown_families = saved["families"]
    assert np.array_equal(published["sample_id"], data.sample_ids.astype(str)), f"{dataset}: other samples in the flat tables"
    all_species, known_families = [np.array(gzip.open(INPUTS / dataset / f"{axis}.txt.gz", "rt").read().split()) for axis in ("bacteria", "genes")]
    unknown = sparse.load_npz(FLAT / dataset / "unknown.npz").tocsc()
    known_tested, unknown_tested = (prevalence_filter(X, EXPERIMENT.prevalence, EXPERIMENT.min_samples) for X in (data.X, unknown))
    assert len(known_tested) == len(families), f"{dataset}: the genes differ from E27"
    tested_families = np.r_[families, unknown_families[unknown_tested]]

    # Community total of every gene family, then of every reaction and Pfam: all genes count, tested or not
    all_families = np.union1d(known_families, unknown_families)
    to_family = lambda names: indicator(np.arange(len(names)), np.searchsorted(all_families, names), (len(names), len(all_families)))
    totals = data.X @ to_family(known_families[data.feature_axes[:, 1]]) + unknown.tocsr() @ to_family(unknown_families)
    tested = to_family(tested_families)
    reaction_total, gene_reaction, reaction_names = family_terms(totals, all_families, tested, reaction_pairs)
    pfam_total, gene_pfam, pfam_names = family_terms(totals, all_families, tested, pfam_pairs)

    # A gene belongs to a pathway if it catalyses one of its reactions, optional ones included
    structures = read_structures(METACYC / PUBLISHED_PATHWAYS, set(reaction_names))
    reaction_column = {name: column for column, name in enumerate(reaction_names)}
    inside = np.array([name in structures for name in published["pathway_names"]])
    pathway_names = published["pathway_names"][inside]
    pairs = [(reaction_column[reaction], column) for column, name in enumerate(pathway_names) for reaction in set(reactions_of(structures[name][0])) if reaction in reaction_column]
    gene_pathway = gene_reaction @ indicator(*np.array(pairs).T, (len(reaction_names), len(pathway_names)))

    # Units, with the flat table of the real data
    short = lambda names: np.array([name.split(".s__")[-1] for name in names])
    row = pd.Index(published["species_names"]).get_indexer(short(species_of))
    held = np.flatnonzero(row >= 0)
    levels = {"species": units_of(indicator(held, row[held], (len(tested_families), len(published["species_names"]))), published["species"], published["species_names"]),
              "pathway": units_of(gene_pathway, published["pathways"][:, inside], pathway_names), "pfam": units_of(gene_pfam, pfam_total, pfam_names)}
    # The same tables from the genes, which change with a planted signal: the sum of a species' genes, HUMAnN's rules, and for Pfams the same sum
    sums = np.asarray((data.X @ indicator(np.arange(data.X.shape[1]), data.feature_axes[:, 0], (data.X.shape[1], len(all_species)))).todense())
    levels["species"]["rebuilt"] = sums[:, pd.Index(short(all_species)).get_indexer(levels["species"]["names"])]
    levels["pathway"]["rebuilt"] = pathway_table(structures, levels["pathway"]["names"], reaction_total, reaction_column)
    levels["pfam"]["rebuilt"] = levels["pfam"]["published"]
    agreement = [np.nanmedian([stats.spearmanr(a, b)[0] for a, b in zip(levels[level]["published"].T, levels[level]["rebuilt"].T)]) for level in ("species", "pathway")]
    print(f"{dataset}: {inside.sum()} of {len(inside)} published pathways are in the pathway file; rebuilt against published, median Spearman: "
          f"species {agreement[0]:.3f}, pathway {agreement[1]:.3f}", flush=True)
    assert agreement[1] >= MIN_REBUILT, f"{dataset}: the rebuilt pathways differ from the published ones"

    # Keep the genes that belong to a unit and number them again, known species first
    used = np.unique(np.concatenate([part["genes"] for part in levels.values()]))
    for part in levels.values():
        part["genes"], part["bounds"] = np.searchsorted(used, part["genes"]), np.r_[0, np.cumsum(np.bincount(part["units"]))]
    known, unknown_columns = used[used < len(families)], unknown_tested[used[used >= len(families)] - len(families)]
    missing = np.full(len(unknown_columns), -1)
    species_names, species = np.unique(species_of[known], return_inverse=True)
    species = np.r_[species, missing]
    # A species has a pathway if HUMAnN reports it there in some sample; it has a Pfam if it has a tested gene with it
    reported, own_name = set(zip(published["copy_pathways"], published["copy_species"])), np.r_[short(species_names), [""]]
    part = levels["pathway"]
    part["allowed"] = np.array([pair in reported for pair in zip(part["names"][part["units"]], own_name[species[part["genes"]]])])
    levels["pfam"]["allowed"] = species[levels["pfam"]["genes"]] >= 0

    # SAL clusters inside every unit
    X = sparse.hstack([data.X.tocsc()[:, known_tested[known]], unknown[:, unknown_columns]], format="csc")
    SHARED.clear()
    SHARED.update(ranks=base_ranks(X, processes), **levels)
    for level, part in levels.items():
        order = np.argsort(-np.diff(part["bounds"]))  # the largest first
        fits = dict(zip(order, in_parallel(first_fit, [(level, unit) for unit in order], processes, f"{dataset} {level} clusters", ordered=True)))
        for k, name in enumerate(("groups", "clusters")):
            part[name] = number_clusters([fits[unit][k] for unit in range(len(order))])
    save(step_file(dataset, "maps"), known=known, known_columns=known_tested[known], unknown_columns=unknown_columns, gene_families=tested_families[used], gene_species=species,
         gene_species_names=species_names, gene_genome=np.r_[genome[known], missing], gene_position=np.r_[position[known], missing], reaction_total=reaction_total,
         reaction_names=reaction_names, gene_reaction=np.column_stack(gene_reaction[used].nonzero()), agreement=agreement,
         **{f"{level}_{name}": values for level, part in levels.items() for name, values in part.items()})
    print(f"{dataset}: {len(data.y)} samples, {len(known):,} genes of known and {len(missing):,} of unknown species; " + "; ".join(
        f"{len(part['names']):,} {level} units with {len(part['genes']):,} copies" for level, part in levels.items()) + f"; {time.time() - start:.0f} s", flush=True)


def prepare(dataset):
    """Fill SHARED with one cohort: labels, abundances of the tested genes, and the maps of step 1."""
    SHARED.clear()
    with np.load(step_file(dataset, "maps")) as saved:
        maps = dict(saved)
    for level in LEVELS:
        SHARED[level] = {name.removeprefix(f"{level}_"): maps.pop(name) for name in list(maps) if name.startswith(f"{level}_")}
    data = load(dataset)
    y = np.asarray(data.y, dtype=np.int8)
    X = sparse.hstack([data.X.tocsc()[:, maps["known_columns"]], sparse.load_npz(FLAT / dataset / "unknown.npz").tocsc()[:, maps["unknown_columns"]]], format="csc")
    SHARED.update(maps, dataset=dataset, X=X, labels=np.vstack([y, label_permutations(data.y, dataset + "/full_data", N_SHUFFLES, SEED)]))


# ---------- Step 2: real and shuffled labels ----------

def tree_p_values(p, units, clusters):
    """The p-values of TREE_P for every unit, one row each."""
    return np.stack([unit_p_values(p, units, clusters if with_clusters else None, adjusted, combination, PC_SHARE) for combination, with_clusters, adjusted in TREE_P.values()])


def label_task(row):
    """Unit p-values of the trees under one label vector, per level."""
    return [tree_p_values(SHARED["P"][row][SHARED[level]["genes"]], SHARED[level]["units"], SHARED[level]["clusters"]) for level in LEVELS]


def save_labels(dataset, processes, _):
    """Step 2 for one cohort: row 0 the real labels, then the shuffles. The p-values of the known genes come from E27."""
    if step_file(dataset, "labels").exists():
        return
    start = time.time()
    prepare(dataset)
    labels, n_known, results, first_rows = SHARED["labels"], len(SHARED["known"]), [], []
    test, P_known = mann_whitney_exact(SHARED["X"][:, n_known:], workers=processes), np.load(LABEL_P / f"{dataset}.npy", mmap_mode="r")
    check = mann_whitney_exact(SHARED["X"][:, :1000], workers=processes)(labels[[0, 1]])
    assert np.array_equal(check, P_known[[0, 1]][:, SHARED["known"][:1000]]), f"{dataset}: the p-values differ from E27"
    for first in range(0, len(labels), LABELS_AT_ONCE):
        batch = labels[first:first + LABELS_AT_ONCE]
        SHARED["P"] = np.concatenate([P_known[first:first + LABELS_AT_ONCE][:, SHARED["known"]], test(batch)], axis=1)
        results += in_parallel(label_task, range(len(batch)), processes, f"{dataset} labels from {first}", ordered=True)
        if first <= N_SETS:
            first_rows.append(SHARED["P"][:N_SETS + 1 - first, n_known:])
    np.save(FILES / dataset / "unknown_p.npy", np.concatenate(first_rows))  # for the planted data sets
    arrays = {}
    for k, level in enumerate(LEVELS):
        arrays.update({f"{level}_{name}": np.stack([row[k][t] for row in results]) for t, name in enumerate(TREE_P)})
        arrays[f"{level}_flat"] = test_table(SHARED[level]["published"], labels, processes)
        arrays[f"{level}_flat rebuilt"] = test_table(SHARED[level]["rebuilt"], labels[:N_SETS + 1], processes)
    if dataset in REPLICATION_COHORTS and not step_file(dataset, "one_sided").exists():
        save_one_sided(dataset, processes)
    save(step_file(dataset, "labels"), **arrays)
    print(f"{dataset}: unit p-values under {len(labels):,} label vectors, {time.time() - start:.0f} s", flush=True)


def save_one_sided(dataset, processes):
    """One-sided p-values of the real labels (cases higher, cases lower), for the replicated units: genes, and units of the flat tables."""
    one_sided = lambda table: mann_whitney_one_sided(sparse.csc_matrix(table), workers=processes)(SHARED["labels"][:1])[:, 0]
    names = np.r_[SHARED["gene_species_names"], ["unclassified"]][SHARED["gene_species"]]
    save(step_file(dataset, "one_sided"), gene_ids=pd.util.hash_array((pd.Series(names) + "|" + SHARED["gene_families"]).to_numpy(dtype=object)), genes=one_sided(SHARED["X"]),
         **{level: one_sided(SHARED[level]["published"]) for level in LEVELS})


# ---------- Step 3: planted data sets ----------

def prepare_planting(dataset, processes):
    """Add to SHARED what planting needs: ranks, p-values before planting, the copies of every unit, and the tables that change."""
    prepare(dataset)
    n_genes = SHARED["X"].shape[1]
    with np.load(step_file(dataset, "labels")) as saved:
        for level in LEVELS:
            SHARED[level]["before"] = np.stack([saved[f"{level}_{name}"][:N_SETS + 1] for name in ("flat rebuilt", *TREE_P)], axis=1)
    SHARED.update(ranks=base_ranks(SHARED["X"], processes), P_known=np.load(LABEL_P / f"{dataset}.npy", mmap_mode="r"), P_unknown=np.load(FILES / dataset / "unknown_p.npy", mmap_mode="r"),
                  structures=read_structures(METACYC / PUBLISHED_PATHWAYS, set(SHARED["reaction_names"])), reaction_column={name: k for k, name in enumerate(SHARED["reaction_names"])})
    for level in LEVELS:
        part = SHARED[level]
        n_units = len(part["names"])
        part["in_total"] = (indicator(*SHARED["gene_reaction"].T, (n_genes, len(SHARED["reaction_names"]))) if level == "pathway"
                            else indicator(part["genes"], part["units"], (n_genes, n_units)))
        if level == "species":
            prevalence, blocks = (part["published"] > 0).mean(axis=0), genome_blocks(part)
            part["eligible"] = dict(zip(SCENARIOS[level], (np.ones(n_units, dtype=bool), prevalence < LOW_PREVALENCE, np.array([len(genomes) > 0 for genomes in blocks]))))
            part["genomes"] = blocks
        else:
            copies, sizes = np.unique(np.column_stack([part["units"], SHARED["gene_species"][part["genes"]]])[part["allowed"]], axis=0, return_counts=True)
            part.update(copy_unit=copies[:, 0], copy_species=copies[:, 1], copy_size=sizes)
            n_copies = np.bincount(copies[:, 0], minlength=n_units)
            part["eligible"] = dict(zip(SCENARIOS[level], (n_copies > 0, np.bincount(copies[:, 0], sizes >= MIN_COPY, minlength=n_units) > 0, n_copies >= MIN_COPIES)))


def genome_blocks(part):
    """For every species, its genomes with at least BLOCK_GENES tested genes, each as the genes in their order on the genome."""
    genome, position, result = SHARED["gene_genome"], SHARED["gene_position"], []
    for low, high in zip(part["bounds"][:-1], part["bounds"][1:]):
        genes = part["genes"][low:high]
        genes = genes[genome[genes] >= 0]
        genes = genes[np.lexsort((position[genes], genome[genes]))]
        parts = np.split(genes, np.flatnonzero(np.diff(genome[genes])) + 1)
        result.append([genes for genes in parts if len(genes) >= BLOCK_GENES])
    return result


def signal_blocks(level, scenario, unit, rng):
    """The genes of one target that change, in blocks whose samples are exchanged together.

    Args:
        level, scenario: As in SCENARIOS.
        unit: Unit 0..m-1.
        rng: Random generator.

    Returns:
        List of (genes, whether the block follows the direction of the target).
    """
    part = SHARED[level]
    genes = part["genes"][part["bounds"][unit]:part["bounds"][unit + 1]]
    if scenario == "strain change":
        genomes = part["genomes"][unit]
        placed = genomes[rng.integers(len(genomes))]
        start = rng.integers(len(placed) - BLOCK_GENES + 1)
        return [(placed[start:start + BLOCK_GENES], True)]
    if level == "species":
        return [(genes, True)]
    copies = np.flatnonzero(part["copy_unit"] == unit)
    if scenario == "one copy":
        copies = rng.choice(copies[part["copy_size"][copies] >= MIN_COPY], 1)
    n_against = max(1, round(AGAINST * len(copies))) if scenario == "mixed copies" else 0
    species = SHARED["gene_species"][genes]
    return [(genes[species == part["copy_species"][copy]], k >= n_against) for k, copy in enumerate(rng.permutation(copies))]


def choose_targets(level, scenario, rng):
    """Draw the targets of one data set. A gene of two targets is changed with the first one; a unit that would lose more than half of its genes to
    earlier targets is not drawn.

    Args:
        level, scenario: As in SCENARIOS.
        rng: Random generator.

    Returns:
        List of (unit, blocks), blocks as in signal_blocks.
    """
    eligible = SHARED[level]["eligible"][scenario]
    wanted, taken, targets = round(TARGET_SHARE[level] * len(eligible)), np.zeros(SHARED["X"].shape[1], dtype=bool), []
    for unit in rng.permutation(np.flatnonzero(eligible)):
        if len(targets) == wanted:
            break
        blocks = signal_blocks(level, scenario, unit, rng)
        genes = np.concatenate([block for block, _ in blocks])
        if taken[genes].mean() > .5:
            continue
        targets.append((unit, [(block[~taken[block]], along) for block, along in blocks if not taken[block].all()]))
        taken[genes] = True
    return targets


def planted_blocks(cell, index):
    """Plant one data set, block by block. The strengths of a scenario share targets and samples.

    Args:
        cell: One of CELLS.
        index: Position of the label shuffle.

    Yields:
        The unit, its genes in the block, and their changed abundances (samples × genes).
    """
    level, scenario, strength = cell
    y = SHARED["labels"][1 + index]
    rng = np.random.default_rng([SEED, 29, COHORTS.index(SHARED["dataset"]), LEVELS.index(level), SCENARIOS[level].index(scenario), index])
    for k, (unit, blocks) in enumerate(choose_targets(level, scenario, rng)):
        for genes, along in blocks:
            values, up = SHARED["X"][:, genes].toarray(), y == ((k % 2 == 0) == along)
            if scenario == "strain change":  # only samples that have the species: the rest of the species does not change
                own = SHARED["species"]["genes"][SHARED["species"]["bounds"][unit]:SHARED["species"]["bounds"][unit + 1]]
                carriers = SHARED["X"][:, own].getnnz(axis=1) > 0
                values[carriers] = implant(values[carriers], up[carriers], rng, *STRENGTHS[strength])
            else:
                values = implant(values, up, rng, *STRENGTHS[strength], present=(values > 0).any(axis=1) if level == "species" else None)
            yield unit, genes, values


def change_genes(cell, index, levels):
    """Everything about the changed genes of one data set.

    Args:
        cell, index: As in planted_blocks.
        levels: Levels whose totals are needed.

    Returns:
        targets (units), genes, their p-values and centered ranks, and the change of every total (level -> samples × columns).
    """
    y, targets, waiting, n_waiting = SHARED["labels"][1 + index], [], [], 0
    genes, p, ranks, change = [], [], [], {level: np.zeros((len(y), SHARED[level]["in_total"].shape[1])) for level in levels}

    def finish():
        """Test and rank the waiting genes together."""
        columns, values = np.concatenate([part[0] for part in waiting]), np.concatenate([part[1] for part in waiting], axis=1)
        genes.append(columns)
        p.append(mann_whitney_exact(sparse.csc_matrix(values), workers=1)(y[None])[0])
        ranks.append(centered_ranks(np.ascontiguousarray(values.T)))
        difference = values - SHARED["X"][:, columns].toarray()
        for level in levels:
            change[level] += (SHARED[level]["in_total"][columns].T @ difference.T).T
        waiting.clear()
    for unit, columns, values in planted_blocks(cell, index):
        targets.append(unit)
        waiting.append((columns, values))
        n_waiting += len(columns)
        if n_waiting >= GENES_AT_ONCE:
            finish()
            n_waiting = 0
    if waiting:
        finish()
    return np.unique(targets), np.concatenate(genes), np.concatenate(p), np.concatenate(ranks), change


def flat_after(level, touched, change):
    """The flat table of the touched units after planting.

    Args:
        level: One of LEVELS.
        touched: Units.
        change: Samples × columns, the change of the totals (reactions for pathways, else units).

    Returns:
        Samples × touched units.
    """
    clean = lambda total: np.where(total < ZERO, 0, total)  # what is left of a removed abundance is rounding error
    if level == "pathway":
        return pathway_table(SHARED["structures"], SHARED[level]["names"][touched], clean(SHARED["reaction_total"] + change), SHARED["reaction_column"])
    return clean(SHARED[level]["rebuilt"][:, touched] + change[:, touched])


def evaluate(level, index, targets, genes, p, ranks, change):
    """P-value and kind of every unit of one level in one planted data set. Units without a changed gene keep their p-values.

    Args:
        level: One of LEVELS.
        index: Position of the label shuffle.
        targets: The planted units of this level (none for the bloom).
        genes, p, ranks: The changed genes, their p-values and centered ranks.
        change: Change of the totals of this level.

    Returns:
        P-values (EVIDENCE × units), kind and share of changed genes per unit.
    """
    part = SHARED[level]
    place = np.full(SHARED["X"].shape[1], -1)
    place[genes] = np.arange(len(genes))
    of_copy = place[part["genes"]]
    share = np.bincount(part["units"], of_copy >= 0) / np.diff(part["bounds"])
    kinds = np.where(share > 0, LINKED, UNTOUCHED).astype(np.uint8)
    kinds[targets] = TARGET
    touched, evidence = np.flatnonzero(share > 0), part["before"][1 + index].copy()
    if not len(touched):
        return evidence, kinds, share
    # The trees: only the touched units, with their clusters fitted again
    inside = (share > 0)[part["units"]]
    copies, changed = part["genes"][inside], of_copy[inside]
    p_copies = np.concatenate([SHARED["P_known"][1 + index][SHARED["known"]], SHARED["P_unknown"][1 + index]])[copies]
    p_copies[changed >= 0] = p[changed[changed >= 0]]
    clusters = []
    for unit in touched:
        rows = slice(part["bounds"][unit], part["bounds"][unit + 1])
        moved, own = of_copy[rows] >= 0, SHARED["ranks"][part["genes"][rows]]
        own[moved] = ranks[of_copy[rows][moved]]
        with matrix_memory(len(own)):
            clusters.append(refit_clusters(own, moved, *(part[name][rows] - part[name][rows].min() for name in ("groups", "clusters")))[1])
    units = np.repeat(np.arange(len(touched)), np.diff(part["bounds"])[touched])
    evidence[1:, touched] = tree_p_values(p_copies, units, number_clusters(clusters))
    evidence[0, touched] = test_table(flat_after(level, touched, change), SHARED["labels"][1 + index][None])[0]
    return evidence, kinds, share


def scored_levels(cell):
    """The levels at which a cell is scored: its own, and all of them for the species bloom."""
    return LEVELS if cell == BLOOM else (cell[0],)


def cell_slug(cell):
    """Name of a cell in file names."""
    return slug("_".join(cell)).replace("-", "_")


def planted_file(dataset, cell, start):
    """File with the planted data sets start, start + 1, ... of one cell."""
    return FILES / dataset / "planted" / f"{cell_slug(cell)}_{start:03d}.npz"


def plant_task(task):
    """Plant and test some data sets of one cell.

    Args:
        task: (cell, first index).
    """
    cell, start = task
    results = {level: [] for level in scored_levels(cell)}
    for index in range(start, start + SETS_PER_FILE):
        targets, genes, p, ranks, change = change_genes(cell, index, scored_levels(cell))
        for level, rows in results.items():
            rows.append(evaluate(level, index, targets if level == cell[0] else np.zeros(0, dtype=int), genes, p, ranks, change[level]))
    save(planted_file(SHARED["dataset"], cell, start), **{f"{level}_{name}": np.stack([row[k] for row in rows])
                                                          for level, rows in results.items() for k, name in enumerate(("evidence", "kinds", "shares"))})


def save_planted(dataset, processes, n_sets):
    """Step 3 for one cohort."""
    tasks = [(cell, start) for start in range(0, n_sets, SETS_PER_FILE) for cell in CELLS if not planted_file(dataset, cell, start).exists()]
    if not tasks:
        return
    prepare_planting(dataset, processes)
    for level, scenario, _ in CELLS:
        eligible = SHARED[level]["eligible"][scenario]
        assert eligible.sum() >= TARGET_SHARE[level] * len(eligible), f"{dataset}: too few units for {level}, {scenario}"
    mann_whitney_exact(SHARED["X"][:, :10], workers=1)(SHARED["labels"][:1])  # the workers inherit the exact tables
    in_parallel(plant_task, tasks, processes, f"{dataset} plant")


# ---------- Step 4: scores ----------

def result_file(dataset, name, n_sets):
    """File of step 4. A run with fewer data sets than the full one is a pilot, with its own folder."""
    folder = EXPERIMENT.tables / "parts" if n_sets == N_SETS else EXPERIMENT.folder / "pilot" / "parts"
    return folder / f"{dataset}_{name}.npz"


def reported_units(evidence):
    """The list of every method at every q for one data set.

    Args:
        evidence: P-values, EVIDENCE × units.

    Returns:
        Boolean array, METHODS × QS × units.
    """
    found = np.zeros((len(METHODS), len(QS), evidence.shape[1]), dtype=bool)
    for m, (name, procedure) in enumerate(METHODS.values()):
        for k, q in enumerate(QS):
            found[m, k, step_up(evidence[EVIDENCE.index(name)], q, procedure)] = True
    return found


def planted_scores(evidence, kinds, shares, sizes):
    """Counts of the reported units by kind, and what happened to every target.

    Args:
        evidence, kinds, shares: One row per data set, as saved in step 3.
        sizes: Genes per unit.

    Returns:
        Dict: counts (data sets × METHODS × QS × kinds), below (data sets × METHODS × QS: reported units, of any kind, with less than PC_SHARE of their genes
        changed), units (data sets × kinds), and for every target its share of changed genes, its size and whether each method reports it (targets × METHODS × QS).
    """
    counts, below, units, target_shares, target_sizes, target_found = [], [], [], [], [], []
    for p, kind, share in zip(evidence, kinds, shares):
        found = reported_units(p)
        counts.append(np.stack([found[:, :, kind == value].sum(axis=2) for value in range(3)], axis=-1))
        below.append(found[:, :, share < PC_SHARE - 1e-9].sum(axis=2))
        units.append(np.bincount(kind, minlength=3))
        target_sizes.append(sizes[kind == TARGET])
        target_shares.append(share[kind == TARGET])
        target_found.append(np.moveaxis(found[:, :, kind == TARGET], -1, 0))
    return dict(counts=np.stack(counts), below=np.stack(below), units=np.stack(units), target_shares=np.concatenate(target_shares), target_sizes=np.concatenate(target_sizes),
                target_found=np.concatenate(target_found))


def replicated_units(dataset, level):
    """The units of the left-out cohort that replicate in the other colorectal cohorts, by two lists. Both use E24's rule: the same direction in at least
    two other cohorts, Fisher partial conjunction, BY at 10%.

    Args:
        dataset: The left-out cohort.
        level: One of LEVELS.

    Returns:
        Dict list name -> (checkable, replicated), boolean masks over the units. "flat": the unit's total replicates. "genes": it holds a replicated gene.
    """
    others = []
    for name in REPLICATION_COHORTS:
        if name != dataset:
            with np.load(step_file(name, "one_sided")) as saved, np.load(step_file(name, "maps")) as maps:
                in_level = np.unique(maps[f"{level}_genes"])
                others.append((maps[f"{level}_names"], saved[level], saved["gene_ids"][in_level], saved["genes"][:, in_level]))
    def evidence(names, column):
        """One-sided p-values of the other cohorts in the order of names, directions × names × cohorts, NaN where not tested."""
        aligned = []
        for other in others:
            position = pd.Index(other[column]).get_indexer(names)
            aligned.append(np.where(position >= 0, other[column + 1][:, position], np.nan))
        return np.stack(aligned, axis=-1)
    tested_twice = lambda p: np.sum(~np.isnan(p[0]), axis=1) >= 2
    part = SHARED[level]
    p_units = evidence(part["names"], 0)
    genes, copy = np.unique(part["genes"], return_inverse=True)
    with np.load(step_file(dataset, "one_sided")) as saved:
        p_genes = evidence(saved["gene_ids"][genes], 2)
    in_unit = lambda mask: np.bincount(part["units"], mask[copy]) > 0
    return {"flat": (tested_twice(p_units), fisher_replicated_direction(*p_units, ALPHA) != 0),
            "genes": (in_unit(tested_twice(p_genes)), in_unit(fisher_replicated_direction(*p_genes, ALPHA) != 0))}


def save_scores(dataset, processes, n_sets):
    """Step 4 for one cohort."""
    with np.load(step_file(dataset, "labels")) as saved:
        labels = {level: {name: saved[f"{level}_{name}"] for name in (*EVIDENCE, "flat rebuilt")} for level in LEVELS}
    prepare(dataset)
    for level, p in labels.items():
        # Scenario B: the published flat tables; scenario A with nothing planted: the rebuilt ones, where every unit is untouched
        found = [reported_units(np.stack([p[name][row] for name in EVIDENCE])) for row in range(len(p["flat"]))]
        nothing = np.stack([np.stack([p["flat rebuilt" if name == "flat" else name][1 + row] for name in EVIDENCE]) for row in range(n_sets)])
        m = nothing.shape[2]
        arrays = dict(reported=np.stack([part.sum(axis=2) for part in found]), real=found[0], names=SHARED[level]["names"], sizes=np.diff(SHARED[level]["bounds"]),
                      n_clusters=np.bincount(np.unique(np.column_stack([SHARED[level]["units"], SHARED[level]["clusters"]]), axis=0)[:, 0]))
        arrays.update({f"nothing_{name}": values for name, values in planted_scores(nothing, np.full((n_sets, m), UNTOUCHED), np.zeros((n_sets, m)), np.diff(SHARED[level]["bounds"])).items() if name in ("counts", "below", "units")})
        if dataset in REPLICATION_COHORTS:
            for name, (checkable, replicated) in replicated_units(dataset, level).items():
                arrays.update({f"{name}_checkable": checkable, f"{name}_replicated": replicated})
        save(result_file(dataset, f"{level}_labels", n_sets), **arrays)
    for cell in CELLS:
        parts = []
        for start in range(0, n_sets, SETS_PER_FILE):
            with np.load(planted_file(dataset, cell, start)) as saved:
                parts.append(dict(saved))
        for level in scored_levels(cell):
            rows = [np.concatenate([part[f"{level}_{name}"] for part in parts]) for name in ("evidence", "kinds", "shares")]
            save(result_file(dataset, f"{level}_from_{cell_slug(cell)}", n_sets), **planted_scores(*rows, np.diff(SHARED[level]["bounds"])))
    print(f"{dataset}: scored", flush=True)


STEPS = {"maps": save_maps, "labels": save_labels, "plant": save_planted, "scores": save_scores}


def main():
    """Command line: some steps for some cohorts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--datasets", nargs="+", default=COHORTS, choices=COHORTS)
    parser.add_argument("--processes", type=int, default=24)
    parser.add_argument("--sets", type=int, default=N_SETS, help="Planted data sets per cell.")
    args = parser.parse_args()
    assert args.sets % SETS_PER_FILE == 0 and args.sets <= N_SETS, f"--sets must be a multiple of {SETS_PER_FILE}, at most {N_SETS}"
    for step in args.step:  # step by step: the replicated units need the labels step of every colorectal cohort
        for dataset in args.datasets:
            start = time.time()
            STEPS[step](dataset, args.processes, args.sets)
            print(f"{dataset} {step}: done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
