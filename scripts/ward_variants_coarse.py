"""E7c: coarser levels (|rho| 0.4, 0.3) for the stage 1 procedures PC1 ρ² and Ward ρ² - bacteria.

Runs the production code (methods/clustering/agglomerative.py) against exact ClustOfVar (C0) on the
E7 data, at the coarse levels and at the validated ones (0.5, 0.7, 0.9, which reproduce E7b).
Agreement rule of E7: ARI >= 0.9, |Δ fidelity| <= 0.01 (mean and medoid), |Δ compression| <= 0.02;
synthetic cells average over the 5 seeds.
"""
import time
import tracemalloc

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import adjusted_rand_score

import ward_variants as wv
import ward_variants_cb as wvcb
from methods.clustering.agglomerative import (latent_component_merges, nearest_neighbours,
                                              squared_ward_tree, ward_levels)

LEVELS = (.3, .4, .5, .7, .9)  # coarse to fine; 0.3 and 0.4 are new
N_NEIGHBOURS = 50


def compare_set(X, info):
    """C0, PC1 ρ² (production) and Ward ρ² (calibrated and at C0's m) on one feature set.

    Args:
        X: Samples × features matrix of one set (no constant columns).
        info: Identifying columns.

    Returns:
        Row dicts, one per (variant, level).
    """
    U = wv.unit_ranks(X)
    raw_ranks = wv.standardized_ranks(X.toarray())
    raw_lambda = wv.inflation(raw_ranks)
    taus = [1 - r for r in LEVELS]
    c0 = wv.clv_exact(U, taus)
    pc1 = latent_component_merges(U, nearest_neighbours(U, N_NEIGHBOURS), taus)
    ward = ward_levels(U, LEVELS)
    tree = squared_ward_tree(U)
    rows = []
    for level, r in enumerate(LEVELS):
        reference = c0[1 - r]
        m_c0 = len(np.unique(reference))
        partitions = {"C0": reference, "PC1 ρ²": pc1[:, level], "Ward ρ²": ward[:, level],
                      "Ward ρ² matched m": fcluster(tree, m_c0, criterion="maxclust")}
        for variant, labels in partitions.items():
            rows.append(dict(info, variant=variant, level=r, d=X.shape[1],
                             ari_c0=adjusted_rand_score(reference, labels),
                             **wv.partition_metrics(X, raw_ranks, raw_lambda, labels)))
    return rows


def agreement(table):
    """Agreement with C0 per (set, level) cell, synthetic seeds averaged (the E7 convention).

    Args:
        table: Rows of compare_set.

    Returns:
        Dataframe with one row per (variant, set, level) and an `agrees` column.
    """
    c0 = table[table.variant == "C0"].set_index(["set", "seed", "level"])
    others = table[table.variant != "C0"].set_index(["set", "seed", "level"])
    deltas = pd.DataFrame({
        "variant": others.variant, "ari_c0": others.ari_c0,
        "d_fidelity_mean": (others.fidelity_mean - c0.fidelity_mean.reindex(others.index)).abs(),
        "d_fidelity_medoid": (others.fidelity_medoid - c0.fidelity_medoid.reindex(others.index)).abs(),
        "d_compression": (others.compression - c0.compression.reindex(others.index)).abs(),
    }).reset_index()
    cells = deltas.groupby(["variant", "set", "level"]).mean(numeric_only=True).drop(columns="seed")
    cells["agrees"] = ((cells.ari_c0 >= .9) & (cells.d_fidelity_mean <= .01)
                       & (cells.d_fidelity_medoid <= .01) & (cells.d_compression <= .02))
    return cells.reset_index()


def scaling(X_all, largest, d=20000):
    """Runtime and peak memory of PC1 ρ² (production) on a 20k-feature slice, 3 vs 5 levels.

    Args:
        X_all: Kept features of JoS_2022.
        largest: Features of the largest bacterium.
        d: Slice size.

    Returns:
        Row dicts.
    """
    U = wv.unit_ranks(X_all[:, largest[:d]].tocsr())
    rows = []
    for levels in ((.5, .7, .9), LEVELS):
        taus = [1 - r for r in levels]
        start = time.time()
        latent_component_merges(U, nearest_neighbours(U, N_NEIGHBOURS), taus)
        seconds = time.time() - start
        tracemalloc.start()
        latent_component_merges(U, nearest_neighbours(U, N_NEIGHBOURS), taus)
        peak = tracemalloc.get_traced_memory()[1] / 1e9
        tracemalloc.stop()
        rows.append(dict(levels=" / ".join(map(str, levels)), d=d, seconds=seconds, peak_gb=peak))
        print(f"scale {rows[-1]['levels']}: {seconds:.1f} s, peak {peak:.2f} GB", flush=True)
    return rows


def main():
    """Agreement with C0 at all five levels, then the cost at scale; writes three tables."""
    start = time.time()
    sets, (X_all, largest) = wvcb.data_sets()
    rows = []
    for X, info in sets:
        set_start = time.time()
        rows += compare_set(X, info)
        print(f"{info['set']} {info['seed']}: d={X.shape[1]}, {time.time() - set_start:.1f} s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(wv.OUT / "tables/coarse_levels.csv", index=False)
    agreement(table).to_csv(wv.OUT / "tables/coarse_levels_agreement.csv", index=False)
    pd.DataFrame(scaling(X_all, largest)).to_csv(wv.OUT / "tables/coarse_levels_scaling.csv", index=False)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
