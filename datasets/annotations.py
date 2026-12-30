"""Bacterium taxonomy and gene GO terms of one cohort, read from local MetaPhlAn and HUMAnN files.

Used to build known-structure clusterings and to score cluster coherence.
Results are cached per cohort in cache/annotations/<cohort>.npz.
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import bz2
import gzip
import pickle
import re

import numpy as np
from scipy import sparse

from datasets.loading import INPUTS

METAPHLAN = Path("/shared/databases/metaphlan_db/mpa_vJun23_CHOCOPhlAnSGB_202307.pkl")
HUMANN_MAPPING = Path("/shared/databases/humann_db/utility_mapping")
PANGENOMES = Path("/shared/databases/humann_db/chocophlan")
LOCUS_TAG = re.compile(r"^(.*?)(\d{3,})$")  # genome and running number, e.g. B5G17_00005
TAG_STEPS = (1, 2, 5, 10)  # usual differences between the numbers of neighbouring genes
CACHE = Path(__file__).resolve().parents[1] / "cache" / "annotations"
GO_ONTOLOGY = CACHE / "go-basic.obo"  # GO release 2026-07-26, from https://current.geneontology.org/ontology/
METACYC = CACHE / "metacyc"  # the pathway files of HUMAnN 3.9 (origin and checksums: ORIGIN.txt there)
PATHWAY_REACTIONS = "metacyc_pathways_structured_filtered_v24_subreactions"  # pathway -> reactions, "-" marks an optional one
PUBLISHED_PATHWAYS = "metacyc_pathways_structured_filtered"  # the older pathway file, behind the published cMD tables (E29)
REACTION_GENES = "metacyc_reactions_level4ec_only.uniref.bz2"  # reaction -> EC number, UniRef families
FUNCTION_BRANCHES = ("biological_process", "molecular_function")  # GO lift pools both; cellular component is left out
RANKS = ("species", "genus", "family", "order", "class", "phylum")
RANK_PREFIXES = ("s__", "g__", "f__", "o__", "c__", "p__")


@dataclass
class Annotations:
    """Annotation of the two tensor axes of one cohort.

    taxonomy: bacteria × 6 integer taxon codes for RANKS (species ... phylum); -1 if unknown.
    go: genes × function GO terms (BP and MF) boolean sparse matrix (row g = propagated terms of gene g).
    """
    taxonomy: np.ndarray
    go: sparse.csr_matrix


def load_annotations(name, root=INPUTS):
    """Load (or build and cache) the taxonomy and GO annotation of one cohort.

    Args:
        name: Cohort folder name.
        root: Folder holding the exported cohorts.

    Returns:
        Annotations aligned with the cohort's bacterium and gene indices.
    """
    path = CACHE / f"{name}.npz"
    if path.exists():
        with np.load(path) as saved:
            go = sparse.csr_matrix((saved["go_data"], saved["go_indices"], saved["go_indptr"]),
                                   shape=tuple(saved["go_shape"]))
            return Annotations(saved["taxonomy"], go)
    bacteria = gzip.open(Path(root) / name / "bacteria.txt.gz", "rt").read().split()
    genes = gzip.open(Path(root) / name / "genes.txt.gz", "rt").read().split()
    annotations = Annotations(taxonomy_codes(bacteria), go_matrix(genes))
    CACHE.mkdir(parents=True, exist_ok=True)
    go = annotations.go
    np.savez(path, taxonomy=annotations.taxonomy, go_data=go.data, go_indices=go.indices,
             go_indptr=go.indptr, go_shape=go.shape)
    return annotations


def taxonomy_codes(bacteria):
    """Taxon codes per rank for bacterium names like 'g__Bacteroides.s__Bacteroides_fragilis'.

    The genus is read from the name; family to phylum come from the MetaPhlAn lineage of
    that genus. A pseudo-genus 'X_unclassified' has an unknown genus, and its higher
    ranks come from the lineage of X at X's own rank.

    Args:
        bacteria: Bacterium names in index order.

    Returns:
        bacteria × 6 integer codes (one code per distinct taxon name per rank), -1 if unknown.
    """
    lineage_of = metaphlan_lineages()
    names = np.full((len(bacteria), len(RANKS)), "", dtype=object)
    for row, bacterium in enumerate(bacteria):
        genus = bacterium.split(".s__")[0].removeprefix("g__")
        names[row, 0] = bacterium
        stem = genus.removesuffix("_unclassified")
        lineage = lineage_of.get(stem, {})
        for column, prefix in enumerate(RANK_PREFIXES[1:], start=1):
            names[row, column] = lineage.get(prefix, "")
        if genus.endswith("_unclassified"):
            names[row, 1] = ""
    # Encode each rank's names as integers; empty names are unknown (-1)
    codes = np.full(names.shape, -1, dtype=np.int64)
    for column in range(len(RANKS)):
        known = names[:, column] != ""
        codes[known, column] = np.unique(names[known, column], return_inverse=True)[1].ravel()
    return codes


def metaphlan_lineages():
    """Map every taxon name (genus and above) to its lineage, from the MetaPhlAn database.

    Returns:
        Dict taxon name -> dict rank prefix ('g__', 'f__', ...) -> taxon name at that rank.
    """
    with open(METAPHLAN, "rb") as handle:
        try:
            database = pickle.load(bz2.BZ2File(handle))
        except OSError:
            handle.seek(0)
            database = pickle.load(handle)
    lineage_of = {}
    for clade in database["taxonomy"]:
        # Clades list ranks from phylum down to genus; a taxon's lineage is itself and its ancestors
        ranks = [rank for rank in clade.split("|") if rank[:3] in RANK_PREFIXES[1:]]
        for depth, rank in enumerate(ranks):
            lineage_of.setdefault(rank[3:], {r[:3]: r[3:] for r in ranks[:depth + 1]})
    return lineage_of


def go_matrix(genes, ontology=None):
    """Function GO terms (biological process and molecular function, pooled) of each UniRef90 gene: the direct
    UniRef90 -> GO terms, propagated to all their ancestors (is_a, part_of), as standard GO analyses do.

    Genes without a direct annotation stay unannotated: inheriting the terms of a UniRef50
    parent assumes shared function and adds generic terms (E5 GO check, 2026-11-25). Direct terms
    that are obsolete or cellular components (a location, not a function) are dropped; alternative ids are
    mapped to their term.

    Args:
        genes: UniRef90 identifiers in index order.
        ontology: (parents, alias) of the function terms (default: read_ontology()).

    Returns:
        genes × function terms boolean sparse matrix (propagated, the two roots included).
    """
    parents, alias = ontology or read_ontology()
    terms = sorted(parents)
    term_index = {term: index for index, term in enumerate(terms)}
    gene_index = {gene: index for index, gene in enumerate(genes)}
    rows, columns = [], []
    for term, members in read_mapping("map_go_uniref90.txt.gz", gene_index):
        term = alias.get(term, term)
        if term not in term_index:
            continue  # obsolete, or a cellular component
        rows += [gene_index[member] for member in members]
        columns += [term_index[term]] * len(members)
    direct = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(genes), len(terms)))
    return propagate(direct, terms, parents)


def propagate(direct, terms, parents):
    """Add every ancestor of a gene's terms to the gene.

    Args:
        direct: genes × terms sparse matrix of direct annotations (columns in the order of terms).
        terms: Term ids.
        parents: dict term -> parent terms (all in terms).

    Returns:
        genes × terms boolean sparse matrix.
    """
    term_index = {term: index for index, term in enumerate(terms)}
    memo = {}
    # Term -> ancestor matrix (each term is its own ancestor): direct @ ancestry > 0 propagates
    pairs = [(term_index[term], term_index[ancestor]) for term in terms for ancestor in ancestors(term, parents, memo)]
    ancestry = sparse.csr_matrix((np.ones(len(pairs)), tuple(zip(*pairs))), shape=(len(terms), len(terms)))
    return sparse.csr_matrix(direct @ ancestry > 0)


def read_ontology(path=GO_ONTOLOGY):
    """Function terms (biological process, molecular function) of the GO ontology (go-basic.obo): their parents
    and alternative ids.

    Args:
        path: The go-basic.obo file.

    Returns:
        parents: dict term -> list of parent terms (is_a and part_of, function terms only);
        alias: dict alternative id -> term.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; download it with: curl -L -o {path} "
                                "https://current.geneontology.org/ontology/go-basic.obo")
    parents, alias, stanzas, stanza = {}, {}, [], None
    with open(path) as handle:
        lines = [line.strip() for line in handle]
    for line in lines:
        if line.startswith("["):
            stanza = {"parents": [], "alt_ids": []} if line == "[Term]" else None
            stanzas.append(stanza)
        elif stanza is not None and ": " in line:
            key, value = line.split(": ", 1)
            if key in ("id", "namespace", "is_obsolete"):
                stanza[key] = value
            elif key == "alt_id":
                stanza["alt_ids"].append(value)
            elif key == "is_a":  # "GO:0048308 ! organelle inheritance"
                stanza["parents"].append(value.split()[0])
            elif key == "relationship" and value.startswith("part_of "):  # "part_of GO:0007005 ! ..."
                stanza["parents"].append(value.split()[1])
    for stanza in stanzas:
        if stanza and stanza.get("namespace") in FUNCTION_BRANCHES and stanza.get("is_obsolete") != "true":
            parents[stanza["id"]] = stanza["parents"]
            alias.update({alt: stanza["id"] for alt in stanza["alt_ids"]})
    # Keep only parents that are function terms themselves
    parents = {term: [p for p in ps if p in parents] for term, ps in parents.items()}
    return parents, alias


def ancestors(term, parents, memo):
    """The term and all its ancestors.

    Args:
        term: GO term id.
        parents: dict term -> parent terms.
        memo: dict filled with finished results (shared across calls).

    Returns:
        Set of term ids.
    """
    if term not in memo:
        result = {term}
        for parent in parents[term]:
            result |= ancestors(parent, parents, memo)
        memo[term] = result
    return memo[term]


def read_mapping(filename, keep):
    """Stream a HUMAnN mapping file ('key<TAB>member<TAB>member...'), keeping only members in keep.

    Args:
        filename: File in the HUMAnN utility_mapping folder.
        keep: Members of interest (a set or dict).

    Yields:
        (key, list of kept members) for lines with at least one kept member.
    """
    with gzip.open(HUMANN_MAPPING / filename, "rt") as handle:
        for line in handle:
            key, *members = line.rstrip("\n").split("\t")
            kept = [member for member in members if member in keep]
            if kept:
                yield key, kept


def gene_positions(species, folder=PANGENOMES):
    """Order of the genes on their genome, from the locus tags in HUMAnN's pangenome file of one species (E27).

    A tag such as B5G17_00005 is a genome and a running number. The numbers of a genome grow in fixed steps; the step is the most common
    difference (of TAG_STEPS) between neighbouring numbers of the whole file, so a position does not depend on the genes a cohort holds.

    Args:
        species: Species name as in the data ("g__Bacteroides.s__Bacteroides_uniformis").
        folder: Folder of the pangenome files.

    Returns:
        Dict gene family -> (genome, position); empty without a file. A family without a locus tag is left out, and one that occurs twice
        keeps its first position.
    """
    file = Path(folder) / f"{species}.centroids.v201901_v31.ffn.gz"
    if not file.exists():
        return {}
    numbers, places = {}, {}
    with gzip.open(file, "rt") as handle:
        for line in handle:
            if not line.startswith(">"):
                continue
            name, _, family = line[1:].split("|")[:3]
            tag = LOCUS_TAG.match(name.split("__")[-1])
            if tag:
                genome, number = tag[1], int(tag[2])
                numbers.setdefault(genome, []).append(number)
                places.setdefault(family, (genome, number))
    steps = {}
    for genome, values in numbers.items():
        gaps = np.diff(np.unique(values))
        steps[genome] = max(TAG_STEPS, key=lambda step: (np.count_nonzero(gaps == step), -step))
    return {family: (genome, number // steps[genome]) for family, (genome, number) in places.items()}


def reaction_pairs(families, folder=METACYC):
    """The MetaCyc reactions of every gene family, from HUMAnN's reaction file (E29).

    Args:
        families: Distinct UniRef90 families.
        folder: Folder of the file.

    Returns:
        families, reactions (one entry per pair, positions in families and in the names) and the reaction names.
    """
    position, pairs, names = {family: i for i, family in enumerate(families)}, set(), []
    with bz2.open(Path(folder) / REACTION_GENES, "rt") as handle:
        for line in handle:
            reaction, _, *members = line.rstrip("\n").split("\t")
            pairs.update((position[member], len(names)) for member in members if member in position)
            names.append(reaction)
    pairs = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1], np.array(names)


def pfam_pairs(families):
    """The Pfam domains of every gene family, from HUMAnN's mapping file (E29).

    Args:
        families: Distinct UniRef90 families.

    Returns:
        families, Pfams (one entry per pair, positions in families and in the names) and the Pfam names.
    """
    position, pairs, names = {family: i for i, family in enumerate(families)}, set(), []
    for name, members in read_mapping("map_pfam_uniref90.txt.gz", position):
        pairs.update((position[member], len(names)) for member in members)
        names.append(name)
    pairs = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1], np.array(names)


def pathway_pairs(families, folder=METACYC):
    """The MetaCyc pathways of every gene (E28): a gene belongs to a pathway if its UniRef90 family catalyses one of the pathway's reactions,
    optional ones included. A gene can be in several pathways or in none.

    Args:
        families: UniRef90 family per gene (the same family can occur in several species).
        folder: Folder of the two HUMAnN files.

    Returns:
        genes, pathways (one entry per pair, sorted by pathway, then gene) and the pathway names; pathways without a gene are left out.
    """
    pathways_of = defaultdict(set)
    with open(Path(folder) / PATHWAY_REACTIONS) as handle:
        for line in handle:
            name, structure = line.rstrip("\n").split("\t", 1)
            for reaction in re.findall(r"[^\s(),+]+", structure):
                pathways_of[reaction.removeprefix("-")].add(name)
    genes_of = defaultdict(list)
    for gene, family in enumerate(families):
        genes_of[family].append(gene)
    pairs = set()
    with bz2.open(Path(folder) / REACTION_GENES, "rt") as handle:
        for line in handle:
            reaction, _, *members = line.rstrip("\n").split("\t")
            genes = [gene for member in members if member in genes_of for gene in genes_of[member]] if reaction in pathways_of else []
            pairs.update((name, gene) for name in pathways_of.get(reaction, ()) for gene in genes)
    names, pathways = np.unique([name for name, _ in pairs], return_inverse=True)
    genes = np.array([gene for _, gene in pairs], dtype=np.int64)
    order = np.lexsort((genes, pathways))
    return genes[order], pathways[order], names
