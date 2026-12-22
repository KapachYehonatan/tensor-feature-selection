"""E24 extension: recall and FDP of E24's saved discoveries counted in four units: genes, gene families, protein domains
in a species, and species.

A unit counts once per direction. It is true if it holds at least one true gene, and reported if it holds at least one
reported gene (Barber & Ramdas 2017). The true genes, cohorts, methods and decision rule are those of E24.

Spec: docs/research_log.md, "E24 extension".
"""
from concurrent.futures import ProcessPoolExecutor
import gzip

import numpy as np
import pandas as pd

from datasets.annotations import read_mapping
from datasets.catalog import POWER_COHORTS
from datasets.loading import INPUTS, load
from evaluation.correction import unit_recall_and_fdp
from experiments.cohort_power import (ALPHA, EXPERIMENT, LEVELS, MAIN, METHODS, MIN_TRUE, MW, SEED, TESTS, all_decisions,
                                      equal_length, final_results, left_out_evidence)
from experiments.discovery_redundancy import LABELS
from experiments.merge_criterion import holm
from methods.preprocessing import prevalence_filter
from reporting.plots import plot_power_by_definition

UNITS = {"gene": "Gene in a species", "family": "Gene family,\nall species", "domain": "Protein domain\nin a species",
         "species": "Species"}  # display order
N_RANDOM = 100  # random gene lists per method


def discovery_units(dataset, bacteria):
    """The genes of one cohort grouped into every unit.

    Args:
        dataset: Dataset name.
        bacteria: Bacterium (species) index per tested gene.

    Returns:
        Dict unit name -> (members, units): gene index and unit of every membership.
    """
    data = load(dataset)
    kept = prevalence_filter(data.X, EXPERIMENT.prevalence, EXPERIMENT.min_samples)
    names = np.array(gzip.open(INPUTS / dataset / "genes.txt.gz", "rt").read().split(), dtype=object)
    genes = pd.DataFrame({"member": np.arange(len(bacteria)), "species": bacteria,
                          "gene": names[data.feature_axes[kept, 1]]})
    pfam = pd.DataFrame([(gene, domain) for domain, members in read_mapping("map_pfam_uniref90.txt.gz", set(genes.gene))
                         for gene in members], columns=["gene", "domain"]).drop_duplicates()
    domains = genes.merge(pfam, on="gene")
    groupings = {"gene": genes.groupby("member"), "family": genes.groupby("gene"),
                 "domain": domains.groupby(["species", "domain"]), "species": genes.groupby("species")}
    return {name: (grouped.obj.member.to_numpy(), grouped.ngroup().to_numpy()) for name, grouped in groupings.items()}


def score_units_task(disease, dataset, others):
    """Score every method on one left-out cohort in every unit.

    Args:
        disease: Disease name.
        dataset: The left-out cohort.
        others: The other cohorts of the disease.

    Returns:
        DataFrame, one row per unit, true list, test, q and method.
    """
    cohort, _, _, _, checkable, _, lists, exact = left_out_evidence(dataset, others)
    direction, n_genes = cohort["direction"], len(exact)
    groupings = discovery_units(dataset, cohort["bacteria"])
    rng = np.random.default_rng(SEED)
    by_p = np.lexsort((np.random.default_rng(SEED).random(n_genes), cohort["p"]))  # random order within ties, as in E24
    def top(order, length):
        """Mask of the first genes of an order."""
        mask = np.zeros(n_genes, dtype=bool)
        mask[order[:length]] = True
        return mask

    rows = []
    for list_name, true_direction in lists.items():
        genes = exact if list_name.endswith("only") else np.ones(n_genes, dtype=bool)
        for t, test in enumerate(TESTS):
            for level, q in enumerate(LEVELS):
                if list_name != MAIN and (test != MW or q != ALPHA):
                    continue
                for name, mask in zip(METHODS, cohort["found"][t, level] & genes):
                    main = list_name == MAIN and test == MW and q == ALPHA
                    same_length = top(by_p, mask.sum()) if main else None
                    random_lists = [top(rng.permutation(n_genes), mask.sum()) for _ in range(N_RANDOM * main)]
                    for unit, (members, units) in groupings.items():
                        score = lambda found: unit_recall_and_fdp(found, direction, true_direction, checkable, members, units)
                        recall, fdp = score(mask)
                        row = dict(disease=disease, dataset=dataset, unit=unit, true_list=list_name,
                                   n_true=np.count_nonzero(true_direction), test=test, q=q, method=name, recall=recall, fdp=fdp)
                        if main:  # the BH ranking cut at the same number of genes, and random lists of that length
                            row["recall_same_length"], row["fdp_same_length"] = score(same_length)
                            row["random_recall"] = np.mean([score(found)[0] for found in random_lists])
                        rows.append(row)
    print(f"{dataset}: scored", flush=True)
    return pd.DataFrame(rows)


def main():
    """Score the left-out cohorts E24 used, apply its decision rule in every unit, and draw the figure."""
    e24 = pd.read_csv(EXPERIMENT.tables / "scores.csv")
    cohorts = pd.read_csv(EXPERIMENT.tables / "cohorts.csv").query("enters").groupby("disease", sort=False).dataset.agg(list)
    usable = set(e24[e24.true_list.eq(MAIN) & (e24.n_true >= MIN_TRUE)].dataset)
    with ProcessPoolExecutor(len(usable)) as pool:
        futures = [pool.submit(score_units_task, disease, dataset, [other for other in names if other != dataset])
                   for disease, names in cohorts.items() for dataset in names if dataset in usable]
        scores = pd.concat([future.result() for future in futures], ignore_index=True)
    # The non-repeatable share describes the gene list, so it is that of E24 in every unit
    keys = ["dataset", "true_list", "test", "q", "method"]
    scores = scores.merge(e24[[*keys, "non_repeatable"]], on=keys, validate="many_to_one")

    kept = scores[scores.n_true >= MIN_TRUE]
    per_unit = lambda function: pd.concat([function(kept[kept.unit.eq(unit)]).assign(unit=unit) for unit in UNITS],
                                          ignore_index=True)
    decisions, same_length = per_unit(all_decisions), per_unit(equal_length)
    final = pd.concat([final_results(part).assign(unit=unit) for unit, part in decisions.groupby("unit", sort=False)],
                      ignore_index=True)
    # Holm over the three new units, needed only for a claim of more power
    new = final.unit.ne("gene")
    final.loc[new, "recall_p_holm"] = final[new].groupby(["baseline", "method"]).recall_p.transform(
        lambda p: holm(p.to_numpy()))
    for name, table in dict(scores=scores, decisions=decisions, final_results=final, equal_length=same_length).items():
        table.to_csv(EXPERIMENT.tables / f"{name}_units.csv", index=False)
    plot_power_by_definition(EXPERIMENT, final[final.baseline.eq("Identity")], UNITS, LABELS)


if __name__ == "__main__":
    main()
