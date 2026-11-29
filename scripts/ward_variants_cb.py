"""E7b: scaled ClustOfVar (CB) with wider candidate sets vs exact ClustOfVar (C0), and its cost at scale.

Candidate sets: k nearest neighbours by rho^2 (k = 10, 25, 50, 100), or all pairs with |rho| >= t
(t = 0.4, 0.3). Same data, levels and agreement rule as E7 (ward_variants.py).
"""
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import ward_variants as wv

CANDIDATES = {"knn 10": ("knn", 10), "knn 25": ("knn", 25), "knn 50": ("knn", 50), "knn 100": ("knn", 100),
              "|rho| >= 0.4": ("threshold", .4), "|rho| >= 0.3": ("threshold", .3)}
MAX_PAIRS_AT_SCALE = 20_000_000  # threshold sets larger than this on the 20k slice are not built


def threshold_pairs(U, t, block=2000):
    """Number of pairs with |rho| >= t, and the candidate sets (only if counting is all that is asked, None).

    Args:
        U: Unit rank vectors.
        t: Minimum |rho|.
        block: Rows of correlations computed at once.

    Returns:
        Number of pairs i < j with |rho| >= t.
    """
    d, count = U.shape[1], 0
    for start in range(0, d, block):
        rho = U[:, start:start + block].T @ U[:, start:]
        upper = np.triu(np.abs(rho) >= t, k=1)
        count += int(upper.sum())
    return count


def threshold_neighbours(U, t, block=2000):
    """Candidate sets: all features with |rho| >= t.

    Args:
        U: Unit rank vectors.
        t: Minimum |rho|.
        block: Rows of correlations computed at once.

    Returns:
        List of neighbour sets.
    """
    d = U.shape[1]
    neighbours = [set() for _ in range(d)]
    for start in range(0, d, block):
        rho = U[:, start:start + block].T @ U
        rows, columns = np.nonzero(np.abs(rho) >= t)
        for i, j in zip(rows + start, columns):
            if i != j:
                neighbours[i].add(int(j))
    return neighbours


def candidates(U, kind, value):
    """Candidate sets of one kind.

    Args:
        U: Unit rank vectors.
        kind: "knn" or "threshold".
        value: k or t.

    Returns:
        List of neighbour sets.
    """
    return wv.nearest_neighbours(U, k=value) if kind == "knn" else threshold_neighbours(U, value)


def compare_candidates(X, info):
    """CB with every candidate set against C0 at the calibrated levels.

    Args:
        X: Samples × features matrix of one set.
        info: Identifying columns.

    Returns:
        Row dicts.
    """
    U = wv.unit_ranks(X)
    raw_ranks = wv.standardized_ranks(X.toarray())
    raw_lambda = wv.inflation(raw_ranks)
    taus = [1 - r for r in wv.LEVELS]
    c0 = wv.clv_exact(U, taus)
    rows = []
    for r in wv.LEVELS:
        rows.append(dict(info, variant="C0", level=r, d=X.shape[1], ari_c0=1.,
                         **wv.partition_metrics(X, raw_ranks, raw_lambda, c0[1 - r])))
    for name, (kind, value) in CANDIDATES.items():
        sets = candidates(U, kind, value)
        n_pairs = sum(len(s) for s in sets) // 2
        by_tau = wv.clv_greedy(U, sets, taus)[0]
        for r in wv.LEVELS:
            rows.append(dict(info, variant=name, level=r, d=X.shape[1], n_pairs=n_pairs,
                             ari_c0=adjusted_rand_score(c0[1 - r], by_tau[1 - r]),
                             **wv.partition_metrics(X, raw_ranks, raw_lambda, by_tau[1 - r])))
    return rows


def data_sets():
    """The E7 synthetic sets and real JoS_2022 bacteria, plus the largest bacterium's features.

    Returns:
        List of (X, info), and (X_all, largest member indices).
    """
    sets = []
    for scenario, settings in wv.SCENARIOS.items():
        for seed in wv.SEEDS:
            X, _, _ = wv.simulate_set(seed, **settings)
            sets.append((X, dict(set=scenario, seed=seed)))
    data = wv.load("JoS_2022")
    kept = wv.prevalence_filter(data.X, wv.EXPERIMENT.prevalence, wv.EXPERIMENT.min_samples)
    X_all = data.X[:, kept].tocsc()
    bacterium = data.feature_axes[kept][:, 0]
    sizes = np.bincount(bacterium)
    rng = np.random.default_rng(42)  # the same choice as E7
    for target in wv.REAL_SIZES:
        chosen = int(rng.choice(np.flatnonzero((sizes >= .8 * target) & (sizes <= 1.2 * target))))
        sets.append((X_all[:, np.flatnonzero(bacterium == chosen)].tocsr(), dict(set=f"real ~{target}", seed=chosen)))
    return sets, (X_all, np.flatnonzero(bacterium == sizes.argmax()))


def scaling(X_all, largest, d=20000):
    """Candidate pairs, runtime and peak memory of every candidate set on a 20k-feature slice.

    Args:
        X_all: Kept features of JoS_2022.
        largest: Features of the largest bacterium.
        d: Slice size.

    Returns:
        Row dicts.
    """
    U = wv.unit_ranks(X_all[:, largest[:d]].tocsr())
    taus = [1 - r for r in wv.LEVELS]
    rows = []
    for name, (kind, value) in CANDIDATES.items():
        n_pairs = threshold_pairs(U, value) if kind == "threshold" else None
        if n_pairs is not None and n_pairs > MAX_PAIRS_AT_SCALE:
            rows.append(dict(variant=name, d=d, n_pairs=n_pairs, seconds=np.nan, peak_gb=np.nan))
            print(f"scale {name}: {n_pairs:,} pairs, not built", flush=True)
            continue
        start = time.time()
        sets = candidates(U, kind, value)
        wv.clv_greedy(U, sets, taus)
        seconds = time.time() - start
        tracemalloc.start()
        wv.clv_greedy(U, candidates(U, kind, value), taus)
        peak = tracemalloc.get_traced_memory()[1] / 1e9
        tracemalloc.stop()
        rows.append(dict(variant=name, d=d, n_pairs=sum(len(s) for s in sets) // 2, seconds=seconds, peak_gb=peak))
        print(f"scale {name}: {rows[-1]['n_pairs']:,} pairs, {seconds:.1f} s, peak {peak:.2f} GB", flush=True)
    return rows


def main():
    """Agreement with C0 per candidate set, then the cost at scale; writes two tables."""
    start = time.time()
    sets, (X_all, largest) = data_sets()
    rows = []
    for X, info in sets:
        rows += compare_candidates(X, info)
        print(f"{info['set']} {info['seed']}: d={X.shape[1]} done", flush=True)
    pd.DataFrame(rows).to_csv(wv.OUT / "tables/candidates.csv", index=False)
    pd.DataFrame(scaling(X_all, largest)).to_csv(wv.OUT / "tables/candidates_scaling.csv", index=False)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
