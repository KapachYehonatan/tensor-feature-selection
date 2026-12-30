"""E25, stage 3: the brief's six tests of every definition, on toy data with known truth. No real data and no real method
score enters here.

Toy: 60 species of 5 blocks of 8 genes, Gaussian, correlation 0.8 inside a block and 0.3 inside a species, 60 cases and 60
controls. Signal (shift 0.9 SD): 5 whole species, 1 block in 5 species, 8 scattered genes in 5 species. The reference
cohort is an independent sample of 385. EXPECTED was written before the first run.

Spec: docs/research_log.md, E25; definitions: docs/problem_definition.md.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.levels import gene_recall, level_scores, recall_per_unit, strict_fdp
from experiments.cohort_power import discoveries
from experiments.grouped_testing import shuffle_within
from experiments.reference_units import EXPERIMENT, correlation_units
from methods.clustering.agglomerative import average_levels
from methods.clustering.aggregation import standardized_ranks
from methods.correction import bh_min_share, bh_within, cluster_leads, focused_bh, p_filter, step_up

N_WORLDS, N_COPIES, SEED = 192, 50, 42
N_SPECIES, N_BLOCKS, BLOCK = 60, 5, 8
SHIFT = .9
SPECIES = np.repeat(np.arange(N_SPECIES), N_BLOCKS * BLOCK)
BLOCKS = np.repeat(np.arange(N_SPECIES * N_BLOCKS), BLOCK)
Q = .10

# (group, definition, test) -> expected value, written before running. "!" = expected to break the requirement
EXPECTED = {
    ("same finding", "species", "copies"): "error above the gene unchanged; redundancy (|R| + 50) / R_s",
    ("same finding", "species", "independence"): "! 40 unrelated genes share a unit, so redundancy > 1",
    ("same finding", "reference correlation, every pair", "copies"): "error above the gene unchanged; redundancy (|R| + 50) / R_s",
    ("same finding", "reference correlation, every pair", "independence"): "all levels below species equal the gene level; redundancy 1",
    ("same finding", "correlation in the tested data", "independence"): "all levels equal the gene level; redundancy 1",
    ("same finding", "correlation in the tested data", "neutrality"): "! smallest error for the method that uses the same clusters",
    ("same finding", "reference correlation, chained", "every pair"): "! some pairs of a unit far below r = 0.7",
    ("same finding", "reference correlation, every pair", "every pair"): "smallest correlation of a pair >= 0.7",
    ("same finding", "conditional on y", "copies"): "50 copies add no finding",
    ("same finding", "conditional on y", "labels"): "! findings in one block of 8 genes grow with n (120 against 2,000)",
    ("same finding", "reference correlation, every pair", "labels"): "findings in one block of 8 genes do not depend on n: 1 and 1",
}


def toy_world(rng, n=120, correlated=True, signal=True, n_species=N_SPECIES):
    """One toy cohort.

    Args:
        rng: Random generator.
        n: Samples, half of them cases.
        correlated: Blocks and species share factors; if False all genes are independent.
        signal: Plant the three kinds of signal.
        n_species: Species.

    Returns:
        values (samples × genes), y, mask of the associated genes.
    """
    d = n_species * N_BLOCKS * BLOCK
    noise = rng.normal(size=(n, d))
    if correlated:
        noise = (np.sqrt(.3) * rng.normal(size=(n, n_species))[:, SPECIES[:d]]
                 + np.sqrt(.5) * rng.normal(size=(n, n_species * N_BLOCKS))[:, BLOCKS[:d]] + np.sqrt(.2) * noise)
    y = np.repeat([1, 0], [n // 2, n - n // 2])
    associated = np.zeros(d, dtype=bool)
    if signal:
        associated[SPECIES[:d] < 5] = True
        for species in range(5, 10):
            associated[species * N_BLOCKS * BLOCK:][:BLOCK] = True
        for species in range(10, 15):
            associated[species * N_BLOCKS * BLOCK + rng.choice(N_BLOCKS * BLOCK, 8, replace=False)] = True
    return noise + SHIFT * np.outer(y, associated), y, associated


def same_data_clusters(values, species):
    """SAL on the tested data: signed average linkage at r = 0.7 inside every species.

    Args:
        values: Samples × genes.
        species: Species per gene.

    Returns:
        Cluster 0..m-1 per gene.
    """
    labels = np.empty(len(species), dtype=np.int64)
    for name in np.unique(species):
        genes = np.flatnonzero(species == name)
        U = standardized_ranks(values[:, genes]) / np.sqrt(len(values))
        labels[genes] = name * 10**6 + (average_levels(U, [.7], signed=True)[:, 0] if len(genes) > 1 else 0)
    return np.unique(labels, return_inverse=True)[1]


def baseline_lists(p, species, sal, random_clusters, levels, alpha=Q, names=None):
    """The gene list of every existing method of the brief, as published, at nominal level alpha.

    Args:
        p: P-value per gene.
        species: Species 0..S-1 per gene.
        sal, random_clusters: Clusters 0..m-1 per gene, each inside one species.
        levels: Dict level name -> units, for the p-filter with all levels.
        alpha: Nominal level of every method.
        names: The methods to run (default: all).

    Returns:
        Dict method name -> boolean mask over the genes.
    """
    def mask(genes):
        """Mask of a set of gene indices."""
        found = np.zeros(len(p), dtype=bool)
        found[genes] = True
        return found

    def tree(clusters):
        """TreeBH species -> cluster -> gene."""
        parent = np.empty(clusters.max() + 1, dtype=int)
        parent[clusters] = species
        return discoveries(p, clusters, np.bincount(clusters), (parent, np.bincount(parent)), alpha)

    def focused(clusters):
        """Focused BH with one lead gene per cluster."""
        order = np.argsort(p, kind="stable")
        leads = order[np.unique(clusters[order], return_index=True)[1]]
        return mask(leads[p[leads] <= focused_bh(cluster_leads(p, clusters, clusters.max() + 1), len(p), alpha)])

    methods = {
        "BH": lambda: mask(step_up(p, alpha)),
        "BY": lambda: mask(step_up(p, alpha, "by")),
        "BH inside each species": lambda: bh_within(p, species, alpha),
        "BH, species with 10% of genes": lambda: bh_min_share(p, species, .10, alpha),
        "TreeBH species → gene": lambda: discoveries(p, species, np.bincount(species), None, alpha),
        "TreeBH, Random clusters": lambda: tree(random_clusters),
        "TreeBH, SAL": lambda: tree(sal),
        "Focused BH, one per species": lambda: focused(species),
        "Focused BH, one per SAL cluster": lambda: focused(sal),
        "p-filter, gene + species": lambda: p_filter(p, [levels["gene"], species], alpha),
        "p-filter, all levels": lambda: p_filter(p, list(levels.values()), alpha),
    }
    return {name: methods[name]() for name in names or methods}


def p_values(values, y):
    """Two-sided t-test p-value per gene."""
    return stats.ttest_ind(values[y == 1], values[y == 0]).pvalue


def conditional_findings(values, y, p, genes, alpha=.05):
    """Greedy conditional rule: a gene, in order of p, joins the first lead given which it adds nothing about y (partial
    t-test above alpha), or becomes a new lead.

    Args:
        values, y, p: Toy data and p-values.
        genes: The reported genes.
        alpha: Level of the conditional test.

    Returns:
        Unit per reported gene (index of its lead), aligned with genes sorted by p; the sorted genes.
    """
    genes, leads, unit = genes[np.argsort(p[genes])], [], []
    centred = values - values.mean(axis=0)
    target = y - y.mean()
    for gene in genes:
        joined = None
        for lead in leads:
            a, b = centred[:, lead], centred[:, gene]
            residual = b - a * (a @ b) / (a @ a)
            rest = target - a * (a @ target) / (a @ a)
            if residual @ residual < 1e-9 * (b @ b):  # an exact copy
                joined = lead
                break
            r = residual @ rest / np.sqrt((residual @ residual) * (rest @ rest))
            t = r * np.sqrt((len(y) - 3) / (1 - r * r))
            if 2 * stats.t.sf(abs(t), len(y) - 3) > alpha:
                joined = lead
                break
        if joined is None:
            leads.append(gene)
            joined = gene
        unit.append(joined)
    return np.array(unit), genes


def reference_levels(rng, correlated=True, copied=None):
    """The levels from an independent reference sample: r = 0.9, 0.7, 0.5 by complete linkage, and r = 0.7 by single
    linkage (chained).

    Args:
        rng: Random generator.
        correlated: As in toy_world.
        copied: Gene to which N_COPIES exact copies are added at the end.

    Returns:
        Dict level -> units, units of the chained rule, smallest correlation of a pair in a unit at 0.7 (complete, single).
    """
    values = toy_world(rng, 385, correlated, signal=False)[0]
    species = SPECIES
    if copied is not None:
        values = np.column_stack([values, np.repeat(values[:, [copied]], N_COPIES, axis=1)])
        species = np.r_[SPECIES, np.full(N_COPIES, SPECIES[copied])]
    labels, lowest = np.empty((len(species), 4), dtype=np.int64), [1., 1.]
    for name in range(N_SPECIES):
        genes = np.flatnonzero(species == name)
        local = correlation_units(values[:, genes], (.9, .7, .5), ("complete", "single"))
        labels[genes, :3], labels[genes, 3] = name * 1000 + local[:, 0], name * 1000 + local[:, 1, 1]
        rho = stats.spearmanr(values[:, genes]).statistic
        for k, units in enumerate((local[:, 0, 1], local[:, 1, 1])):
            lowest[k] = min(lowest[k], rho[units[:, None] == units].min())
    labels = [np.unique(column, return_inverse=True)[1] for column in labels.T]
    return {"gene": np.arange(len(species)), "r = 0.9": labels[0], "r = 0.7": labels[1], "r = 0.5": labels[2],
            "species": species}, labels[3], lowest


def signal_weighted_recall(found, associated, values, species, r=.7):
    """The correlation-weighted recall dropped on 2026-12-22: weight 1 / (associated genes of the species with rho >= r in
    the tested data)."""
    genes = np.flatnonzero(associated)
    rho = stats.spearmanr(values[:, genes]).statistic
    weight = 1 / np.sum((rho >= r) & (species[genes][:, None] == species[genes]), axis=1)
    return np.sum(weight[found[genes]]) / weight.sum()


def nnr(values, genes):
    """Nearest-neighbour redundancy of a list: the mean of the largest squared Spearman correlation with another one."""
    if len(genes) < 2:
        return np.nan
    rho2 = stats.spearmanr(values[:, genes[:300]]).statistic ** 2 if len(genes) > 2 else np.eye(2)
    np.fill_diagonal(rho2, 0)
    return rho2.max(axis=1).mean()


def errors(found, associated, levels):
    """FDP per level and redundancy per level."""
    scores = [level_scores(found, associated, units) for units in levels.values()]
    return np.array([s["fdp"] for s in scores]), np.array([s["redundancy"] for s in scores])


def world_rows(seed):
    """Every quantity the tests need, on one toy world.

    Args:
        seed: Seed of the world.

    Returns:
        List of (quantity, unit, value).
    """
    rng, rows = np.random.default_rng([SEED, seed]), []
    add = lambda name, key, value: rows.append((name, key, float(value)))
    values, y, associated = toy_world(rng)
    p = p_values(values, y)
    levels, chained, lowest = reference_levels(np.random.default_rng([SEED, seed, 1]))
    sal = same_data_clusters(values, SPECIES)
    found = np.zeros(len(p), dtype=bool)
    found[step_up(p, Q)] = True
    fdp, redundancy = errors(found, associated, levels)
    names = list(levels)
    for name, e, r in zip(names, fdp, redundancy):
        add("BH fdp", name, e), add("BH redundancy", name, r)
    add("lowest pair", "complete", lowest[0]), add("lowest pair", "chained", lowest[1])

    # 1. Copies: 50 exact copies of one reported true gene, in the tested and in the reference cohort
    gene = rng.choice(np.flatnonzero(found & associated))
    extend = lambda v: np.r_[v, np.full(N_COPIES, v[gene])]
    levels_copies = reference_levels(np.random.default_rng([SEED, seed, 1]), copied=gene)[0]
    found_c, associated_c = extend(found), extend(associated)
    fdp_c, redundancy_c = errors(found_c, associated_c, levels_copies)
    for k, name in enumerate(names[1:], 1):
        R = found.sum() / redundancy[k]
        add("copies: change of fdp", name, fdp_c[k] - fdp[k])
        add("copies: redundancy minus prediction", name, redundancy_c[k] - (found.sum() + N_COPIES) / R)
    add("copies: change of fdp", "gene", fdp_c[0] - fdp[0])
    add("copies: change of strict fdp", "r = 0.7", strict_fdp(found_c, associated_c, levels_copies["r = 0.7"])
        - strict_fdp(found, associated, levels["r = 0.7"]))
    in_false = lambda f, a, u: level_scores(f, a, u)["genes_in_false"] / max(1, f.sum())
    add("copies: change of gene-weighted error", "species", in_false(found_c, associated_c, extend(SPECIES)) - in_false(found, associated, SPECIES))
    missed = np.flatnonzero(associated & ~found)
    for kind, chosen in (("found", gene), ("missed", rng.choice(missed) if len(missed) else gene)):
        ext = lambda v: np.r_[v, np.full(N_COPIES, v[chosen])]
        f, a, s = ext(found), ext(associated), ext(SPECIES)
        add(f"copies of a {kind} gene: change of gene recall", "", gene_recall(f, a) - gene_recall(found, associated))
        add(f"copies of a {kind} gene: change of recall per species", "", recall_per_unit(f, a, s) - recall_per_unit(found, associated, SPECIES))
        hit = lambda ff, aa, ss: len(np.intersect1d(ss[ff], ss[aa])) / len(np.unique(ss[aa]))
        add(f"copies of a {kind} gene: change of species recall", "", hit(f, a, s) - hit(found, associated, SPECIES))
        V = np.column_stack([values, np.repeat(values[:, [chosen]], N_COPIES, axis=1)])
        add(f"copies of a {kind} gene: change of correlation-weighted recall", "",
            signal_weighted_recall(f, a, V, s) - signal_weighted_recall(found, associated, values, SPECIES))
    genes_list = np.flatnonzero(found)
    few = np.r_[rng.choice(genes_list, min(20, len(genes_list)), replace=False)]
    add("copies: NNR with 1 copy", "", nnr(np.column_stack([values[:, few], values[:, few[:1]]]), np.arange(len(few) + 1)))
    add("copies: NNR with 50 copies", "", nnr(np.column_stack([values[:, few], np.repeat(values[:, few[:1]], 50, axis=1)]), np.arange(len(few) + 50)))

    # 2. Independence
    values_i, y_i, associated_i = toy_world(rng, correlated=False)
    p_i = p_values(values_i, y_i)
    found_i = np.zeros(len(p_i), dtype=bool)
    found_i[step_up(p_i, Q)] = True
    levels_i, chained_i, _ = reference_levels(np.random.default_rng([SEED, seed, 2]), correlated=False)
    groupings_i = {**levels_i, "same data": same_data_clusters(values_i, SPECIES), "chained": chained_i}
    fdp_i, redundancy_i = errors(found_i, associated_i, groupings_i)
    for name, e, r in zip(groupings_i, fdp_i, redundancy_i):
        add("independence: fdp minus gene fdp", name, e - fdp_i[0]), add("independence: redundancy", name, r)
    add("independence: NNR", "", nnr(values_i, np.flatnonzero(found_i)[:20]))
    unit, _ = conditional_findings(values_i, y_i, p_i, np.flatnonzero(found_i)[:60])
    add("independence: redundancy", "conditional", len(unit) / max(1, len(np.unique(unit))))

    # 3. Trivial lists
    everything, nothing = np.ones(len(p), dtype=bool), np.zeros(len(p), dtype=bool)
    K = found.sum()
    random_list = np.zeros(len(p), dtype=bool)
    random_list[rng.choice(len(p), K, replace=False)] = True
    one_per_unit = np.zeros(len(p), dtype=bool)
    one_per_unit[np.unique(levels["r = 0.7"], return_index=True)[1]] = True
    for list_name, f in (("nothing", nothing), ("everything", everything), ("random", random_list), ("one per unit", one_per_unit)):
        e, r = errors(f, associated, levels)
        for k, name in enumerate(names):
            add(f"{list_name}: fdp", name, e[k]), add(f"{list_name}: redundancy", name, r[k])
            add("share of null units", name, 1 - len(np.unique(levels[name][associated])) / (levels[name].max() + 1))
        add(f"{list_name}: gene recall", "", gene_recall(f, associated))
        add(f"{list_name}: recall per species", "", recall_per_unit(f, associated, SPECIES))
        add(f"{list_name}: species recall", "", len(np.intersect1d(SPECIES[f], SPECIES[associated])) / len(np.unique(SPECIES[associated])))
        add(f"{list_name}: correlation-weighted recall", "", signal_weighted_recall(f, associated, values, SPECIES))
        add(f"{list_name}: strict fdp", "species", strict_fdp(f, associated, SPECIES))
    add("list share", "", K / len(p))
    add("BH: species recall", "", len(np.intersect1d(SPECIES[found], SPECIES[associated])) / len(np.unique(SPECIES[associated])))

    # 4. Neutrality: every baseline under every unit rule
    random_clusters = np.unique(shuffle_within(sal, SPECIES, seed), return_inverse=True)[1]
    for method, f in baseline_lists(p, SPECIES, sal, random_clusters, levels).items():
        for rule, units in {**levels, "same data": sal, "chained": chained, "true blocks": BLOCKS}.items():
            add(f"method fdp | {rule}", method, level_scores(f, associated, units)["fdp"])
            add(f"method strict fdp | {rule}", method, strict_fdp(f, associated, units))
        add("method worst fdp", method, errors(f, associated, levels)[0].max())
        add("method gene recall", method, gene_recall(f, associated))
        add("method recall per species", method, recall_per_unit(f, associated, SPECIES))
        add("method correlation-weighted recall", method, signal_weighted_recall(f, associated, values, SPECIES))

    # 5. Labels: nothing associated, so every reported unit is false at every level
    null = p_values(values, rng.permutation(y))
    values_0, y_0, none = toy_world(rng, signal=False)
    p_0 = p_values(values_0, y_0)
    found_0 = np.zeros(len(p_0), dtype=bool)
    found_0[step_up(p_0, Q)] = True
    for name, e in zip(names, errors(found_0, none, levels)[0]):
        add("no signal: fdp", name, e)
    add("no signal: gene recall of a shuffled list", "", gene_recall(np.isin(np.arange(len(null)), step_up(null, Q)), associated))
    for n in (120, 2000):  # one associated block of 8 genes
        v, labels, _ = toy_world(rng, n, signal=False, n_species=1)
        block = v[:, :BLOCK] + SHIFT * labels[:, None]
        unit, _ = conditional_findings(block, labels, p_values(block, labels), np.arange(BLOCK))
        add("findings in one block, conditional", n, len(np.unique(unit)))
        add("findings in one block, reference units", n, len(np.unique(levels["r = 0.7"][:BLOCK])))
    return rows


def main():
    """Run the toy worlds, and print and save the mean and SD of every quantity."""
    EXPERIMENT.tables.mkdir(parents=True, exist_ok=True)
    print("EXPECTED (written before the first run; ! = expected to break the requirement)")
    for key, value in EXPECTED.items():
        print("  ", " | ".join(key), "->", value)
    with ProcessPoolExecutor(40) as pool:
        rows = sum(pool.map(world_rows, range(N_WORLDS)), [])
    table = pd.DataFrame(rows, columns=["quantity", "unit", "value"])
    summary = table.groupby(["quantity", "unit"], sort=False).value.agg(["mean", "std", "min", "max"]).reset_index()
    summary.to_csv(EXPERIMENT.tables / "definition_checks.csv", index=False)
    methods = summary.quantity.str.startswith("method")
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 80)
    print(summary[~methods].round(4).to_string(index=False))
    print(summary[methods].pivot(index="unit", columns="quantity", values="mean").round(3).T.to_string())


if __name__ == "__main__":
    main()
