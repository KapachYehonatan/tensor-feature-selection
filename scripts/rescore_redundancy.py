"""One-off: recompute the Top-K and discovery redundancy columns of saved tables as the nearest-neighbour
redundancy (NNR) on ranks, with its chance level (2026-12-01).

The old columns were the mean |Pearson r| on raw values, and NaN for more than 10,000 discoveries. Stages 1-4
are refitted on the full data from the cache (no label shuffles); the discovery counts are checked against
the saved tables. Usage: python -m scripts.rescore_redundancy
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib import import_module

import pandas as pd

from datasets.loading import load
from experiments.runner import fit_methods, output_folder, redundancy_columns, scopes

EXPERIMENTS = ("main_comparison", "pipeline_comparison")


def recompute(module, dataset, threads=4):
    """NNR and its chance level of every method's Top-K and discoveries on one dataset's full data.

    Args:
        module: Experiment module name (its EXPERIMENT is used).
        dataset: Dataset name.
        threads: Worker threads.

    Returns:
        Top-K rows and discovery rows (dataset, method, ..., redundancy, redundancy_chance, and the discovery
        count).
    """
    experiment = replace(import_module(f"experiments.{module}").EXPERIMENT, workers=threads)
    data = load(dataset)
    scope, train, _ = scopes(data.y, experiment.n_folds, experiment.seed)[-1]
    fitted = fit_methods(data, scope, train, experiment)
    topk = [dict(dataset=dataset, method=method.name, requested_k=k,
                 **redundancy_columns(result["Z"], result["ranking"][:k]))
            for method, result in fitted.items() for k in experiment.coarse_k]
    discoveries = [dict(dataset=dataset, method=method.name, real_discoveries=len(result["discoveries"]),
                        **redundancy_columns(result["Z"], result["discoveries"]))
                   for method, result in fitted.items()]
    return module, topk, discoveries


def update(path, new, keys):
    """Replace the redundancy columns of a saved table with the recomputed values.

    Args:
        path: CSV path.
        new: Recomputed rows (keys, redundancy and redundancy_chance).
        keys: Columns that identify a row.
    """
    table = pd.read_csv(path)
    columns = ["redundancy", "redundancy_chance"]
    merged = table.drop(columns=columns, errors="ignore").merge(new[keys + columns], on=keys, how="left")
    if merged.redundancy.isna().sum() > table.redundancy.isna().sum() + (len(merged) - len(table)):
        print(f"warning: rows without a recomputed value in {path}")
    order = list(table.columns) + ([] if "redundancy_chance" in table else ["redundancy_chance"])
    merged[order].to_csv(path, index=False)


def main():
    """Recompute both experiments' redundancy columns, eight datasets at a time."""
    jobs = [(module, dataset) for module in EXPERIMENTS
            for dataset in pd.read_csv(output_folder(module) / "tables" / "discoveries.csv").dataset.unique()]
    results = {module: ([], []) for module in EXPERIMENTS}
    with ProcessPoolExecutor(8) as pool:
        for module, topk, discoveries in pool.map(recompute, *zip(*jobs)):
            results[module][0].extend(topk)
            results[module][1].extend(discoveries)
            print(f"{module} {topk[0]['dataset']}: done", flush=True)
    for module, (topk, discoveries) in results.items():
        tables = output_folder(module) / "tables"
        saved = pd.read_csv(tables / "discoveries.csv")
        check = saved.merge(pd.DataFrame(discoveries), on=["dataset", "method"], suffixes=("", "_new"))
        mismatch = (check.real_discoveries != check.real_discoveries_new).sum()
        print(f"{module}: {len(check)} discovery rows, {mismatch} with a different count", flush=True)
        update(tables / "topk_redundancy.csv", pd.DataFrame(topk), ["dataset", "method", "requested_k"])
        update(tables / "discoveries.csv", pd.DataFrame(discoveries), ["dataset", "method"])


if __name__ == "__main__":
    main()
