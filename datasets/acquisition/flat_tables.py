"""E29: the published species and pathway tables of the cMD cohorts, and the genes of unknown species.

    python -m datasets.acquisition.flat_tables --datasets WirbelJ_2018

Per cohort, in cache/flat/<cohort>/, always in the sample order of the input export:
    tables.npz     species (samples × species) and pathways (samples × pathways) as published, with their names, and the pathway copies: every
                   pathway and species for which HUMAnN reports the pathway in at least one sample
    unknown.npz    samples × gene families, the rows "UniRef90_...|unclassified" of the gene table
    families.npz   the names of these families
The input export (cache/inputs) holds only genes of a known species. Two checks stop the export: known and unknown species together must give the
community totals of the gene table, and the species in a sample's genes must be those of its own MetaPhlAn profile (this fails in the ASAP-MAC
cohorts, research log 2026-12-30).
"""
from pathlib import Path
import argparse
import gzip
import subprocess

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from datasets.acquisition.acquire import DOWNLOADS, HUB, R, SOURCE, download, read_sparse_rds
from datasets.loading import INPUTS, load

FLAT = INPUTS.parent / "flat"
COHORTS = ("WirbelJ_2018", "YachidaS_2019", "YuJ_2015", "ZellerG_2014", "FengQ_2015", "QinJ_2012", "LiJ_2017", "NielsenHB_2014_unique", "RubelMA_2020",
           "ZhuF_2020", "QinN_2014", "MetaCardis_2020_a")
MIN_OWN_PROFILE = .95  # smallest share of samples whose genes match their own species profile best
N_TOTALS = 20000  # gene families whose community total is checked


def positions(samples, wanted):
    """Position of every wanted sample. A missing one stops the export."""
    found = pd.Index(samples).get_indexer(wanted)
    assert (found >= 0).all(), "a sample of the export is missing in the source table"
    return found


def published_table(study, kind, sample_ids):
    """Download one published table and put its samples in the order of the export.

    Args:
        study: Study name in curatedMetagenomicData.
        kind: "relative_abundance" (MetaPhlAn) or "pathway_abundance" (HUMAnN).
        sample_ids: Samples to keep, in order.

    Returns:
        Samples × features array and the feature names.
    """
    resources = pd.read_csv(DOWNLOADS / "resources.csv")
    path = resources.RDataPath[resources.Title.astype(str).str.fullmatch(rf"[\d-]+\.{study}\.{kind}")].sort_values().iloc[-1]
    folder = DOWNLOADS / study
    download(HUB + path, folder / f"{kind}.rda")
    if not (folder / kind / "x.bin").exists():
        subprocess.run([str(R), str(Path(__file__).with_name("read_table.R")), str(folder / f"{kind}.rda"), str(folder / kind)], check=True)
    features, samples = [(folder / kind / name).read_text().splitlines() for name in ("features.txt", "samples.txt")]
    values = np.fromfile(folder / kind / "x.bin", dtype="<f8").reshape(len(features), len(samples), order="F")
    return values[:, positions(samples, sample_ids)].T, np.array(features, dtype=object)


def gene_table(study):
    """The supplied gene table: features × samples (csr), feature names and sample names."""
    folder = SOURCE / study
    if folder.exists():
        matrix = mmread(folder / f"{study}_gene_families.mtx", spmatrix=True)
        return matrix.tocsr(), *((folder / f"{study}_{name}.txt").read_text().splitlines() for name in ("genes", "samples"))
    matrix, features, samples = read_sparse_rds(DOWNLOADS / study / "gene_families.rds", DOWNLOADS / study / "slots")
    return matrix.tocsr(), features, samples


def own_profile_share(genes, profiles):
    """Share of the samples whose species, as present in the genes, agree best with their own profile.

    Args:
        genes, profiles: Samples × species, abundances from the gene table and from MetaPhlAn.

    Returns:
        Share between 0 and 1.
    """
    a, b = [(part - part.mean(axis=1, keepdims=True)) / part.std(axis=1, keepdims=True) for part in ((genes > 0).astype(float), (profiles > 0).astype(float))]
    return np.mean(np.argmax(a @ b.T, axis=1) == np.arange(len(a)))


def export(dataset):
    """Export one cohort and run the two checks.

    Args:
        dataset: Dataset name of the input export.
    """
    folder = FLAT / dataset
    if (folder / "tables.npz").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    data, study = load(dataset), dataset.removesuffix("_unique")
    known_species, known_families = [np.array(gzip.open(INPUTS / dataset / f"{axis}.txt.gz", "rt").read().split(), dtype=object) for axis in ("bacteria", "genes")]

    # Published tables: species (rows that end at the species), pathway totals, pathway copies
    lineages, lineage_names = published_table(study, "relative_abundance", data.sample_ids)
    is_species = np.array([name.rsplit("|", 1)[-1].startswith("s__") for name in lineage_names])
    species, species_names = lineages[:, is_species], np.array([name.rsplit("|s__", 1)[-1] for name in lineage_names[is_species]])
    rows, row_names = published_table(study, "pathway_abundance", data.sample_ids)
    pathway_of = np.array([name.split("|")[0].split(":")[0] for name in row_names])
    is_pathway = ~np.isin(pathway_of, ("UNMAPPED", "UNINTEGRATED"))
    total = is_pathway & np.array(["|" not in name for name in row_names])
    copy = is_pathway & np.array(["|g__" in name for name in row_names]) & (rows > 0).any(axis=0)

    # Genes of unknown species, and the community totals as a check
    matrix, features, samples = gene_table(study)
    matrix, features = matrix[:, positions(samples, data.sample_ids)], np.array(features, dtype=object)
    unknown = np.flatnonzero([name.startswith("UniRef90_") and name.endswith("|unclassified") for name in features])
    unknown = unknown[np.diff(matrix[unknown].indptr) > 0]
    families = np.array([features[row].split("|")[0] for row in unknown])
    whole = np.flatnonzero([name.startswith("UniRef90_") and "|" not in name for name in features])
    whole = np.sort(np.random.default_rng(0).choice(whole, min(N_TOTALS, len(whole)), replace=False))
    order = pd.Index(features[whole])
    known = sparse.csr_matrix((np.ones(data.X.shape[1]), (order.get_indexer(known_families[data.feature_axes[:, 1]]) + 1, np.arange(data.X.shape[1]))),
                              (len(whole) + 1, data.X.shape[1])) @ data.X.T
    rest = sparse.csr_matrix((np.ones(len(unknown)), (order.get_indexer(families) + 1, np.arange(len(unknown)))), (len(whole) + 1, len(unknown))) @ matrix[unknown]
    difference = np.abs((known + rest)[1:] - matrix[whole]).sum() / matrix[whole].sum()
    assert difference < 1e-3, f"{dataset}: the strata do not add up to the community totals ({difference:.2g})"

    # Every sample's genes against the species profiles
    names = np.array([name.split(".s__")[-1] for name in known_species])
    shared, of_species, of_genes = np.intersect1d(species_names, names, return_indices=True)
    sums = np.asarray((data.X @ sparse.csr_matrix((np.ones(data.X.shape[1]), (np.arange(data.X.shape[1]), data.feature_axes[:, 0])))).todense())[:, of_genes]
    own = own_profile_share(sums, species[:, of_species])
    assert own >= MIN_OWN_PROFILE, f"{dataset}: only {own:.0%} of the samples match their own species profile"

    sparse.save_npz(folder / "unknown.npz", sparse.csc_matrix(matrix[unknown].T))
    np.savez_compressed(folder / "families.npz", families=families)
    np.savez_compressed(folder / "tables.npz", sample_id=data.sample_ids.astype(str), species=species, species_names=species_names, pathways=rows[:, total],
                        pathway_names=pathway_of[total], copy_pathways=pathway_of[copy], copy_species=np.array([name.split(".s__")[-1] for name in row_names[copy]]))
    print(f"{dataset}: {len(data.y)} samples, {species.shape[1]} species ({len(shared)} with genes), {total.sum()} pathways, {copy.sum():,} pathway copies, "
          f"{len(unknown):,} genes of unknown species; strata against totals {difference:.1e}; own profile {own:.1%}", flush=True)


def main():
    """Command line: export some cohorts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=COHORTS, choices=COHORTS)
    for dataset in parser.parse_args().datasets:
        export(dataset)


if __name__ == "__main__":
    main()
