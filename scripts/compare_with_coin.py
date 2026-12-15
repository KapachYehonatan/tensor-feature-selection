"""Check mann_whitney_exact against the R package coin (wilcox_test, distribution = "exact") on a sample of real columns.

Per cohort: raw features with at most 200 non-zeros, half with tied non-zeros and half without, from the smallest to the
largest p-value, under the real labels and under one permutation of them.

Needs R with coin, e.g. conda create -p <folder> -c conda-forge r-base r-coin; then
python -m scripts.compare_with_coin --rscript <folder>/bin/Rscript
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

from datasets.loading import load
from evaluation.correction import label_permutations
from methods.statistical_tests import EXACT_MAX_NONZERO, mann_whitney, mann_whitney_exact

COLUMNS = {"LiJ_2017": 40, "WirbelJ_2018": 40, "WallenZD_2022": 12}  # per cohort and tie group
OUT = Path("outputs/3_test/looks/2026-12-15_coin_comparison")


def sample_tests(dataset, n_columns):
    """Our exact and asymptotic p-values for a sample of columns, with the data coin needs.

    Args:
        dataset: Cohort name.
        n_columns: Columns per tie group (tied non-zeros or not).

    Returns:
        DataFrame, one row per column and label vector.
    """
    data = load(dataset)
    X = sparse.csc_matrix(data.X)
    present = np.diff(X.indptr)
    candidates = np.flatnonzero((present >= max(5, .05 * len(data.y))) & (present <= EXACT_MAX_NONZERO))
    X = X[:, candidates]
    tied = np.array([len(np.unique(X.data[a:b])) < b - a for a, b in zip(X.indptr[:-1], X.indptr[1:])])
    Y = np.vstack([data.y, label_permutations(data.y, dataset + "/coin", 1)])
    # Geometric spacing over the columns sorted by real-label p-value: covers the smallest and the largest
    chosen = []
    for group in (np.flatnonzero(tied), np.flatnonzero(~tied)):
        order = group[np.argsort(mann_whitney(X[:, group])(data.y)[0])]
        chosen.append(order[np.unique(np.geomspace(1, len(order), n_columns).astype(int)) - 1])
    chosen = np.concatenate(chosen)
    Z = X[:, chosen]
    exact, asymptotic = mann_whitney_exact(Z)(Y), mann_whitney(Z)(Y)
    values = Z.toarray()
    return pd.DataFrame([dict(dataset=dataset, labels_used=("real", "permuted")[row], column=int(candidates[chosen[k]]),
                              tied=bool(tied[chosen[k]]), nonzeros=int((values[:, k] > 0).sum()),
                              p_ours=exact[row, k], p_asymptotic=asymptotic[row, k], labels=" ".join(map(str, Y[row])),
                              # Ranks carry the same information as the values and survive the text format exactly
                              values=" ".join(map(str, stats.rankdata(values[:, k], method="dense"))))
                         for row in range(2) for k in range(len(chosen))])


def main():
    """Compute both sets of p-values, save the table and draw them against each other."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript", help="Rscript of an R installation with coin.")
    parser.add_argument("--cores", type=int, default=48)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tests = pd.concat([sample_tests(*item) for item in COLUMNS.items()], ignore_index=True)
    tests["id"] = np.arange(len(tests))
    tests[["id", "labels", "values"]].to_csv(OUT / "coin_input.csv", index=False)
    subprocess.run([args.rscript, "scripts/coin_p_values.R", OUT / "coin_input.csv", OUT / "coin_output.csv",
                    str(args.cores)], check=True)
    tests = tests.merge(pd.read_csv(OUT / "coin_output.csv"), on="id").drop(columns=["labels", "values"])
    tests["relative_difference"] = (tests.p_ours / tests.p_coin - 1).abs()
    tests.to_csv(OUT / "comparison.csv", index=False)

    tests["error_factor"] = np.exp(np.abs(np.log(tests.p_asymptotic / tests.p_coin)))
    print(tests.groupby(["dataset", "tied"]).agg(tests=("id", "size"), min_p=("p_coin", "min"),
          largest_difference=("relative_difference", "max"), asymptotic_worst_factor=("error_factor", "max")).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, column, title in zip(axes, ("p_ours", "p_asymptotic"), ("Our exact test", "Normal approximation")):
        for tied, marker, label in ((False, "o", "no tied non-zeros"), (True, "x", "tied non-zeros")):
            part = tests[tests.tied.eq(tied)]
            ax.scatter(-np.log10(part.p_coin), -np.log10(part[column]), s=22, marker=marker, alpha=.7, label=label)
        limit = -np.log10(tests[["p_coin", "p_asymptotic"]].min().min()) * 1.05
        ax.plot([0, limit], [0, limit], color="black", lw=.8, ls="--", label="equal")
        ax.set(title=title, xlabel="-log10 p, R package coin (exact)", ylabel="-log10 p, our code")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Mann-Whitney p-values of {len(tests)} tests on real columns ({', '.join(COLUMNS)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "coin_comparison.png", dpi=130)


if __name__ == "__main__":
    main()
