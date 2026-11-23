"""Bacterium taxonomy and gene GO terms of one cohort, read from local MetaPhlAn and HUMAnN files.

Used to build known-structure clusterings and to score cluster coherence.
Results are cached per cohort in cache/annotations/<cohort>.npz.
"""
from dataclasses import dataclass
from pathlib import Path
import bz2
import gzip
import pickle

import numpy as np
from scipy import sparse

from datasets.loading import INPUTS

METAPHLAN = Path("/shared/databases/metaphlan_db/mpa_vJun23_CHOCOPhlAnSGB_202307.pkl")
HUMANN_MAPPING = Path("/shared/databases/humann_db/utility_mapping")
CACHE = Path(__file__).resolve().parents[1] / "cache" / "annotations"
RANKS = ("species", "genus", "family", "order", "class", "phylum")
RANK_PREFIXES = ("s__", "g__", "f__", "o__", "c__", "p__")


@dataclass
class Annotations:
    """Annotation of the two tensor axes of one cohort.

    taxonomy: bacteria × 6 integer taxon codes for RANKS (species ... phylum); -1 if unknown.
    go: genes × GO terms boolean sparse matrix (row g = GO terms of gene g).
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


def go_matrix(genes):
    """GO terms of each UniRef90 gene; genes without terms take those of their UniRef50 parent.

    Args:
        genes: UniRef90 identifiers in index order.

    Returns:
        genes × GO terms boolean sparse matrix.
    """
    gene_index = {gene: index for index, gene in enumerate(genes)}
    term_index = {}
    rows, columns = [], []
    # Direct UniRef90 -> GO annotation
    for term, members in read_mapping("map_go_uniref90.txt.gz", gene_index):
        column = term_index.setdefault(term, len(term_index))
        rows += [gene_index[member] for member in members]
        columns += [column] * len(members)
    annotated = set(rows)

    # UniRef50 parents of the genes still without terms
    parent_of = {}
    missing = {gene: index for gene, index in gene_index.items() if index not in annotated}
    for parent, members in read_mapping("map_uniref50_uniref90.txt.gz", missing):
        for member in members:
            parent_of[member] = parent
    children = {}
    for member, parent in parent_of.items():
        children.setdefault(parent, []).append(missing[member])
    for term, parents in read_mapping("map_go_uniref50.txt.gz", children):
        column = term_index.setdefault(term, len(term_index))
        for parent in parents:
            rows += children[parent]
            columns += [column] * len(children[parent])

    values = np.ones(len(rows), dtype=bool)
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(len(genes), len(term_index)), dtype=bool)
    matrix.sum_duplicates()
    return matrix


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
