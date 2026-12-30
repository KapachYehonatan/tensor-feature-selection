"""Figures drawn from saved experiment tables only (never fits a method)."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.colors import to_hex, to_rgba
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

from evaluation.selection import held_out_k_auroc

# Project palette: one fixed colour per method, by name, in every figure (the E12 colours; decided 2026-12-13, see
# docs/research_log.md). A signed variant takes the colour of the unsigned procedure it replaced (E16, E18). A new
# method gets a new entry here, never a colour chosen inside a plot function.
METHOD_COLORS = {
    "Identity": "#7f7f7f",  # tab:gray
    "Bacteria collapse": "#ff7f0e",  # tab:orange
    "Gene collapse": "#2ca02c",  # tab:green
    "Bernoulli-join - bacteria": "#8c564b",  # tab:brown
    "Signed Bernoulli-join - bacteria": "#8c564b",
    "Ward ρ² - bacteria, fitted-fixed": "#b6b6d8",  # Purples at 0.4
    "Average ρ² - bacteria, r = 0.7": "#17becf",  # tab:cyan
    "Signed average ρ² - bacteria, r = 0.7": "#17becf",
    "Signed average ρ² r = 0.7": "#17becf",
    "Random clusters": "#e377c2",  # tab:pink; average-linkage sizes, random members (E20b)
    # E25: the methods by their full names; the first four are the same procedures as above
    "BH": "#7f7f7f",
    "TreeBH species → gene": "#ff7f0e",  # Bacteria collapse
    "TreeBH, SAL": "#17becf",
    "TreeBH, Random clusters": "#e377c2",
    "BH, species with 10% of genes": "#8b0000",
    "p-filter, all levels": "#6a3d9a",
    # E26: the new methods
    "Filter + narrow question": "#4c9f70",
    "Two-question tree": "#1f4e9c",
    "Two trees, shuffle level": "#d62728",
    # E28: the same procedures with pathways as parents, and the new ones (chosen to stay apart under colour blindness)
    "TreeBH pathway → gene": "#ff7f0e",
    "BH, pathways with 10% of genes": "#8b0000",
    "Focused BH pathway → gene": "#008300",
    "Focused BH, SAL": "#5b2a86",
    "DAGGER": "#2a78d6",
    # E29: the flat tables, and TreeBH with other combinations of the p-values (chosen to stay apart under colour blindness)
    "Flat + BH": "#333333",
    "TreeBH": "#ff7f0e",
    "TreeBH + SAL": "#17becf",
    "TreeBH-CCT": "#067979",
    "TreeBH-CCT + SAL": "#9e68d3",
    "TreeBH-PC": "#b83509",
    "TreeBH-PC + SAL": "#790679",
}

PALETTE = {"Bacteria-collapsed": "tab:orange", "Gene-collapsed": "tab:green", "Bernoulli-join": "tab:blue"}


# One hue per family of procedures with rules or variants (family: the first word of the name)
RULE_SHADES = {"Ward": "Purples", "PC1": "Reds", "PC1-corr": "Reds"}
OTHER_COLORS = ("tab:gray", "tab:orange", "tab:green", "tab:brown", "tab:cyan", "tab:olive", "tab:pink")


def method_colors(experiment):
    """Color of each method: METHOD_COLORS for the project's methods, fixed for the E3 baselines, shades of one hue
    for the rules of one procedure ("<procedure>, <rule>"), distinct colors for the others.

    Args:
        experiment: The Experiment.

    Returns:
        Dict method name -> color, in method order.
    """
    colors = {}
    for method in experiment.methods:
        if method.name in METHOD_COLORS:
            colors[method.name] = METHOD_COLORS[method.name]
        elif method.name in PALETTE:
            colors[method.name] = PALETTE[method.name]
        elif family(method.name) in RULE_SHADES and ", " in method.name:
            hue = RULE_SHADES[family(method.name)]
            shade = sum(", " in name and RULE_SHADES.get(family(name)) == hue for name in colors)
            colors[method.name] = plt.get_cmap(hue)(.4 + .18 * shade)
        else:
            # The first color not yet taken in this figure (compared as hex, so fixed colors count)
            used = {to_hex(color) for color in colors.values()}
            unused = [color for color in OTHER_COLORS if to_hex(color) not in used]
            colors[method.name] = (unused or OTHER_COLORS)[0]
    return colors


def family(name):
    """Family of a method for its color: the first word of its name ("Ward ρ² - bacteria, fitted-fixed" -> "Ward")."""
    return name.split(" ")[0]


def k_tag(ks):
    """File-name tag of a K grid.

    Args:
        ks: K values.

    Returns:
        '1-10' for a consecutive range, '10_20_50_75' otherwise.
    """
    if len(ks) > 1 and tuple(ks) == tuple(range(ks[0], ks[-1] + 1)):
        return f"{ks[0]}-{ks[-1]}"
    return "_".join(map(str, ks))


def dataset_panels(experiment):
    """One panel per dataset, four per row, with a shared y axis.

    Args:
        experiment: The Experiment.

    Returns:
        Figure, flat array of axes (unused ones hidden).
    """
    n = len(experiment.datasets)
    columns = min(4, n)
    rows = -(-n // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(max(12, 6 * columns), 4.5 * rows), squeeze=False, sharey=True)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def k_curves(ax, table, dataset, colors, ks, column, sd_column=None):
    """Draw one line per method: column against K, for one dataset.

    Args:
        ax: Axes to draw on.
        table: Table with dataset, method, requested_k and column.
        dataset: Dataset to draw.
        colors: Method name -> color.
        ks: K values to draw.
        column: Column on the y axis.
        sd_column: Optional column drawn as a ± band.
    """
    part = table[table.dataset.eq(dataset) & table.requested_k.isin(ks)]
    for name, color in colors.items():
        curve = part[part.method.eq(name)].sort_values("requested_k")
        ax.plot(curve.requested_k, curve[column], color=color, marker="o")
        if sd_column:
            ax.fill_between(curve.requested_k, curve[column] - curve[sd_column], curve[column] + curve[sd_column],
                            color=color, alpha=.08)
    ax.set(title=dataset.replace("_unique", ""), xlabel="K", xticks=list(ks))
    ax.grid(alpha=.2)


def method_bars(ax, table, dataset, colors, column, ylabel):
    """Draw one bar per method of column, for one dataset.

    Args:
        ax: Axes to draw on.
        table: Table with dataset, method and column.
        dataset: Dataset to draw.
        colors: Method name -> color.
        column: Column on the y axis.
        ylabel: Y axis label.
    """
    part = table[table.dataset.eq(dataset)].set_index("method")
    names = list(colors)
    values = [part.loc[name, column] if name in part.index else np.nan for name in names]
    ax.bar(range(len(names)), values, color=list(colors.values()))
    ax.set(title=dataset.replace("_unique", ""), xticks=range(len(names)), xlabel="Method", ylabel=ylabel)
    ax.set_xticklabels(names, fontsize=8, rotation=90 if len(names) > 6 else 0)
    ax.grid(axis="y", alpha=.2)


def save(fig, experiment, colors, filename, title):
    """Add title and method legend, then save into the experiment's figures folder.

    Args:
        fig: Figure.
        experiment: The Experiment.
        colors: Method name -> color (legend).
        filename: PNG file name.
        title: Figure title.
    """
    fig.suptitle(title)
    fig.legend(handles=[Line2D([], [], color=c, label=n) for n, c in colors.items()],
               loc="lower center", ncol=min(4, len(colors)))
    fig.tight_layout(rect=(0, .06, 1, .94))
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / filename, dpi=150)
    plt.close(fig)


def plot_comparison(experiment):
    """Draw the comparison figures: AUROC, AUROC with a held-out choice of K, Top-K redundancy, discoveries and
    shuffle p-values.

    Args:
        experiment: The Experiment whose tables are read.
    """
    colors = method_colors(experiment)
    plot_auc(experiment, pd.read_csv(experiment.tables / "prediction_summary.csv"), colors)
    plot_selected_k_auroc(experiment, pd.read_csv(experiment.tables / "predictions.csv.gz"), colors)
    plot_topk_redundancy(experiment, pd.read_csv(experiment.tables / "topk_redundancy.csv"), colors)
    plot_discoveries(experiment, pd.read_csv(experiment.tables / "discoveries.csv"), colors)


def plot_auc(experiment, summary, colors):
    """CV AUROC against K, averaged over datasets and per dataset, for both K grids.

    Args:
        experiment: The Experiment.
        summary: prediction_summary table.
        colors: Method name -> color.
    """
    limits = auc_limits(summary)
    for ks in (experiment.fine_k, experiment.coarse_k):
        # Average over datasets (equal weights)
        fig, ax = plt.subplots(figsize=(10, 6))
        average = summary.groupby(["method", "requested_k"]).auroc_cv_mean.mean().reset_index()
        k_curves(ax, average.assign(dataset="all"), "all", colors, ks, "auroc_cv_mean")
        ax.set(ylabel="Mean fold AUROC", ylim=limits, title="")
        save(fig, experiment, colors, f"AUC_average_k_{k_tag(ks)}.png",
             f"Average CV AUROC over {summary.dataset.nunique()} datasets (Top-K, no significance cutoff)")
        # One panel per dataset
        fig, axes = dataset_panels(experiment)
        for ax, dataset in zip(axes, experiment.datasets):
            k_curves(ax, summary, dataset, colors, ks, "auroc_cv_mean", "auroc_fold_sd")
            ax.set(ylabel="AUROC", ylim=limits)
        save(fig, experiment, colors, f"AUC_overview_k_{k_tag(ks)}.png",
             f"CV AUROC, mean ± fold SD over {experiment.n_folds} folds (Top-K, no significance cutoff)")


CANDIDATE_K = (2, 5, 10, 20, 50, 100)  # K grid of the held-out choice of K, about log-spaced (research log, E12)


def plot_selected_k_auroc(experiment, predictions, colors, reference="Identity"):
    """AUROC with K chosen on held-out folds, per dataset: its distribution per method, and its paired difference to
    a reference.

    Args:
        experiment: The Experiment.
        predictions: predictions table (out-of-fold probabilities).
        colors: Method name -> color.
        reference: Method subtracted in the right panel (left out if the experiment did not run it).
    """
    selected = held_out_k_auroc(predictions, CANDIDATE_K)
    best = selected.pivot(index="dataset", columns="method", values="auroc_selected_k")
    names = list(colors)
    panels = [(best[names], names, "Mean fold AUROC, K chosen on the other folds", False)]
    if reference in names:
        others = [name for name in names if name != reference]
        panels.append((best[others].sub(best[reference], axis=0), others, f"Difference to {reference}", True))
    # One fixed offset per dataset, so the grey lines join the same dataset across methods
    offsets = pd.Series(np.linspace(-.2, .2, len(best)), index=best.index)
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 7), squeeze=False)
    for ax, (table, columns, label, zero_line) in zip(axes.flat, panels):
        positions = np.arange(len(columns))
        ax.boxplot([table[name].dropna() for name in columns], positions=positions, widths=.6, showfliers=False,
                   medianprops=dict(color="black"))
        for dataset, row in table.iterrows():
            ax.plot(positions + offsets[dataset], row[columns], color="gray", linewidth=.6, alpha=.35, zorder=1)
        for position, name in enumerate(columns):
            ax.scatter(position + offsets, table[name], color=colors[name], s=18, zorder=3)
        if zero_line:
            ax.axhline(0, color="gray", linewidth=.8)
        ax.set(title=label, ylabel=label, xticks=positions)
        ax.set_xticklabels(columns, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    ks = sorted(set(CANDIDATE_K) & set(predictions.requested_k))
    save(fig, experiment, colors, "AUC_selected_k.png",
         f"CV AUROC, K ∈ {{{', '.join(map(str, ks))}}} chosen for each fold on the other folds "
         f"(dots: {len(best)} datasets, grey lines join a dataset, box: quartiles)")


REDUNDANCY_LABEL = "NNR (mean nearest-neighbour ρ²)"


def topk_redundancy_panel(ax, topk, dataset, colors, ks):
    """Draw Top-K NNR curves for one dataset, with the chance level (mean over methods) as a dotted line.

    Args:
        ax: Axes to draw on.
        topk: topk_redundancy table.
        dataset: Dataset to draw.
        colors: Method name -> color.
        ks: K values to draw.
    """
    k_curves(ax, topk, dataset, colors, ks, "redundancy")
    part = topk[topk.dataset.eq(dataset) & topk.requested_k.isin(ks)]
    chance = part.groupby("requested_k").redundancy_chance.mean()
    ax.plot(chance.index, chance.values, color="gray", linestyle=":")
    ax.set(ylabel=REDUNDANCY_LABEL, ylim=(0, 1))


def plot_topk_redundancy(experiment, topk, colors):
    """Top-K NNR against K in one panel: the median over datasets per method, its quartiles and the chance level.

    Args:
        experiment: The Experiment.
        topk: topk_redundancy table.
        colors: Method name -> color.
    """
    fig, ax = plt.subplots(figsize=(10, 7.5))
    quartiles = topk.groupby(["method", "requested_k"]).redundancy.quantile([.25, .5, .75]).unstack()
    for name, color in colors.items():
        curve = quartiles.loc[name]
        ax.plot(curve.index, curve[.5], color=color, marker="o", linewidth=2)
        ax.fill_between(curve.index, curve[.25], curve[.75], color=color, alpha=.12)
    # Chance: mean over methods per dataset, then the median over datasets
    chance = topk.groupby(["dataset", "requested_k"]).redundancy_chance.mean().groupby("requested_k").median()
    ax.plot(chance.index, chance.values, color="gray", linestyle=":")
    ax.set(xlabel="K (Top-K of the full-data ranking)", ylabel=REDUNDANCY_LABEL, ylim=(0, 1), xticks=list(chance.index))
    ax.grid(alpha=.2)
    save(fig, experiment, colors, "redundancy_nnr.png",
         f"Top-K nearest-neighbour redundancy over {topk.dataset.nunique()} datasets "
         "(line: median, band: quartiles, dotted: chance)")


def plot_discoveries(experiment, discoveries, colors):
    """Bar figures per dataset: shuffle p-value and discovery fraction.

    Args:
        experiment: The Experiment.
        discoveries: discoveries table.
        colors: Method name -> color.
    """
    discoveries = discoveries.assign(neg_log10_p=-np.log10(discoveries.shuffle_p_value),
                                     discovery_fraction=discoveries.real_discoveries / discoveries.tested_features)
    bar_figures = [
        ("negative_log10_p_overview.png", "neg_log10_p", "-log10 shuffle p-value",
         f"Discovery enrichment over the global null ({experiment.n_shuffles} label shuffles); dotted line p = 0.05"),
        ("real_discoveries_overview.png", "discovery_fraction", "Discoveries / tested features (log scale)",
         "Fraction of tested features discovered at level 0.10 (full data)"),
    ]
    for filename, column, ylabel, title in bar_figures:
        fig, axes = dataset_panels(experiment)
        for ax, dataset in zip(axes, experiment.datasets):
            method_bars(ax, discoveries, dataset, colors, column, ylabel)
            if column == "neg_log10_p":
                ax.axhline(-np.log10(.05), color="black", linestyle=":")
            if column == "discovery_fraction":
                ax.set_yscale("log")
        save(fig, experiment, colors, filename, title)


def auc_limits(summary):
    """Shared AUROC axis limits: the data range plus a 0.04 margin, within [0, 1].

    Args:
        summary: prediction_summary table.

    Returns:
        (lower, upper) limits.
    """
    return max(0, summary.auroc_cv_mean.min() - .04), min(1, summary.auroc_cv_mean.max() + .04)


def plot_join_filter(experiment):
    """Draw the join-filter figure: per dataset, AUROC on both K grids and Top-K redundancy.

    Args:
        experiment: The Experiment whose tables are read.
    """
    summary = pd.read_csv(experiment.tables / "prediction_summary.csv")
    topk = pd.read_csv(experiment.tables / "topk_redundancy.csv")
    colors = method_colors(experiment)
    limits = auc_limits(summary)
    fig, axes = plt.subplots(len(experiment.datasets), 3, figsize=(17, 4.5 * len(experiment.datasets)), squeeze=False)
    for row, dataset in zip(axes, experiment.datasets):
        for ax, ks in zip(row[:2], (experiment.fine_k, experiment.coarse_k)):
            k_curves(ax, summary, dataset, colors, ks, "auroc_cv_mean", "auroc_fold_sd")
            ax.set(ylabel="Mean fold AUROC", ylim=limits)
        topk_redundancy_panel(row[2], topk, dataset, colors, experiment.coarse_k)
    save(fig, experiment, colors, "join_correlation_filter_pilot.png",
         f"Join correlation filtering: CV AUROC (mean ± SD over {experiment.n_folds} folds) and Top-K redundancy")


LEVEL_MARKERS = ("o", "s", "^", "D")  # partition column: level 0-2 (coarse to fine) or the 4 Ward / PC1 rules
TRADEOFF_AGGREGATION = "medoid"  # the trade-off figures show one aggregation per procedure


def dataset_grid(n_datasets, width, height):
    """One panel per dataset, four per row, each with its own axes.

    Args:
        n_datasets: Number of panels.
        width, height: Size of one panel in inches.

    Returns:
        Figure, flat array of axes (unused ones hidden).
    """
    columns = min(4, n_datasets)
    rows = -(-n_datasets // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False)
    for ax in axes.flat[n_datasets:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_clustering(experiment, metrics=None, colors=None):
    """Draw the stage 1 exploration figures from the clustering_metrics tables.

    Args:
        experiment: The Experiment whose figures folder is written (and whose tables are read by default).
        metrics: Clustering metric rows to draw instead of the experiment's tables.
        colors: Procedure name -> color; tab10 by default.
    """
    if metrics is None:
        metrics = pd.concat([pd.read_csv(path) for path in sorted(experiment.tables.glob("clustering_metrics_*.csv"))])
    metrics = metrics.reset_index(drop=True)
    # A procedure with one level is labelled by its name alone
    several = metrics.groupby("procedure")["level"].transform("nunique").gt(1)
    metrics["partition"] = metrics.procedure.where(~several, metrics.procedure + " L" + metrics.level.astype(str))
    if colors is None:
        colors = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(dict.fromkeys(metrics.procedure))}
    datasets = list(dict.fromkeys(metrics.dataset))
    # One aggregation for the trade-off; Identity has only the mean, which equals the medoid for singletons
    tradeoff = metrics[metrics.aggregation.eq(TRADEOFF_AGGREGATION) | metrics.procedure.eq("Identity")]
    partitions = metrics.drop_duplicates(["dataset", "partition"])
    levels = sorted(metrics.level.unique())
    plot_tradeoff(experiment, tradeoff, datasets, colors, levels)
    plot_coherence(experiment, partitions, datasets, colors, "go_lift",
                   "GO lift: mean simGIC to cluster-mates / random feature pairs")
    plot_summary(experiment, tradeoff, partitions, colors, levels)


def level_handles(levels):
    """Legend handles for the markers of the drawn levels (only when there are several) and the RR reference lines."""
    handles = [Line2D([], [], color="gray", marker=LEVEL_MARKERS[level], linestyle="", label=f"Level {level}")
               for level in levels] if len(levels) > 1 else []
    handles.append(Line2D([], [], color="gray", linestyle="--", label="RR 0: no reduction (raw features)"))
    handles.append(Line2D([], [], color="gray", linestyle=":", label="RR 1: cluster features at chance level"))
    return handles


def plot_tradeoff(experiment, metrics, datasets, colors, levels):
    """Redundancy reduction against fidelity of every partition, per dataset (one aggregation).

    Args:
        experiment: The Experiment.
        metrics: Clustering metrics, one row per partition (TRADEOFF_AGGREGATION).
        datasets: Datasets to draw.
        colors: Procedure name -> color.
        levels: Levels drawn (for the marker legend).
    """
    fig, axes = dataset_grid(len(datasets), 8, 6)
    for ax, dataset in zip(axes, datasets):
        part = metrics[metrics.dataset.eq(dataset)]
        for row in part.itertuples():
            ax.scatter(row.fidelity, row.redundancy_reduction, color=colors[row.procedure],
                       marker=LEVEL_MARKERS[row.level], s=30 + 300 * row.compression, alpha=.8)
        ax.axhline(0, color="gray", linestyle="--")
        ax.axhline(1, color="gray", linestyle=":")
        ax.set(title=dataset, xlabel="Fidelity: mean rho^2 of each feature with its cluster feature (higher is better)",
               ylabel="Redundancy reduction: share of raw excess λ - 1 removed (higher is better)")
        ax.grid(alpha=.2)
    save_clustering(fig, experiment, colors, level_handles(levels), "clustering_tradeoff.png",
                    f"Stage 1 trade-off ({TRADEOFF_AGGREGATION} aggregation); color = procedure, "
                    + ("marker = level, " if len(levels) > 1 else "") + "size = clusters / features")


def mean_and_se(table, column):
    """Mean and standard error over datasets of one metric, per partition (NaN rows ignored).

    Args:
        table: One row per dataset and partition.
        column: Metric column.

    Returns:
        DataFrame indexed by partition with columns mean and se.
    """
    grouped = table.groupby("partition", sort=False)[column]
    return pd.DataFrame(dict(mean=grouped.mean(), se=grouped.std() / np.sqrt(grouped.count())))


def covariance_ellipse(ax, x, y, color, coverage=.95):
    """Draw the contour of a bivariate normal fitted to the points that holds `coverage` of its mass.

    Args:
        ax: Axes.
        x, y: Point coordinates (NaN pairs ignored).
        color: Edge and fill color.
        coverage: Probability mass inside the ellipse.
    """
    points = np.column_stack([x, y])
    points = points[~np.isnan(points).any(axis=1)]
    if len(points) < 3:
        return
    # Axes of the ellipse: eigenvectors of the covariance, half-lengths sqrt(chi2_2 quantile × eigenvalue)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    scale = np.sqrt(-2 * np.log(1 - coverage))  # chi-square quantile with 2 degrees of freedom
    width, height = 2 * scale * np.sqrt(np.clip(values[::-1], 0, None))
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    ax.add_patch(Ellipse(points.mean(axis=0), width, height, angle=angle, facecolor=to_rgba(color, .1),
                         edgecolor=to_rgba(color, .7), linewidth=1.2))


def plot_summary(experiment, tradeoff, partitions, colors, levels):
    """Scores over all datasets: the trade-off per dataset, compression and GO lift (mean ± SE).

    Args:
        experiment: The Experiment.
        tradeoff: One row per dataset and partition, TRADEOFF_AGGREGATION.
        partitions: One row per dataset and partition (partition-level metrics).
        colors: Procedure name -> color.
        levels: Levels drawn (for the marker legend).
    """
    n_datasets = partitions.dataset.nunique()
    procedure = partitions.drop_duplicates("partition").set_index("partition").procedure
    level = partitions.drop_duplicates("partition").set_index("partition").level
    fig, axes = plt.subplots(1, 3, figsize=(24, 9), gridspec_kw=dict(width_ratios=(3, 1, 1)))

    # Trade-off: every dataset as a small point with a 95% covariance ellipse, the mean ± SE on top
    rr, fid = mean_and_se(tradeoff, "redundancy_reduction"), mean_and_se(tradeoff, "fidelity")
    for name in rr.index:
        color, marker = colors[procedure[name]], LEVEL_MARKERS[level[name]]
        part = tradeoff[tradeoff.partition.eq(name)]
        axes[0].scatter(part.fidelity, part.redundancy_reduction, color=color, marker=marker, s=12, alpha=.4)
        covariance_ellipse(axes[0], part.fidelity, part.redundancy_reduction, color)
        axes[0].errorbar(fid.loc[name, "mean"], rr.loc[name, "mean"], xerr=fid.loc[name, "se"],
                         yerr=rr.loc[name, "se"], color=color, marker=marker, markersize=9, markeredgecolor="black",
                         linestyle="", elinewidth=1, capsize=2)
    axes[0].axhline(0, color="gray", linestyle="--")
    axes[0].axhline(1, color="gray", linestyle=":")
    axes[0].set(title=f"Trade-off ({TRADEOFF_AGGREGATION} aggregation)\nsmall points = datasets, "
                      "ellipse = 95% contour of a fitted normal, large point = mean ± SE",
                xlabel="Fidelity: mean rho^2 of each feature with its cluster feature (higher is better)",
                ylabel="Redundancy reduction (higher is better)")
    axes[0].grid(alpha=.2)

    # Partition-level metrics as horizontal bars, partitions in the same order in every panel
    bars = [("compression", "Compression: clusters / features (log scale)", None), ("go_lift", "GO lift", 1)]
    positions = np.arange(len(procedure))
    for ax, (column, xlabel, reference) in zip(axes[1:], bars):
        summary = mean_and_se(partitions, column).reindex(procedure.index)
        ax.barh(positions, summary["mean"], xerr=summary["se"], color=[colors[p] for p in procedure],
                capsize=2, error_kw=dict(elinewidth=1))
        if reference is not None:
            ax.axvline(reference, color="gray", linestyle="--")
        ax.set(xlabel=xlabel, yticks=positions, title=xlabel.split(":")[0].split(" (")[0])
        ax.set_yticklabels(procedure.index if ax is axes[1] else [], fontsize=8)
        ax.set_ylim(len(positions) - .5, -.5)  # the same rows in every panel, even where a metric is undefined
        ax.grid(axis="x", alpha=.2)
    axes[1].set_xscale("log")
    save_clustering(fig, experiment, colors, level_handles(levels), "clustering_summary.png",
                    f"Stage 1 scores over {n_datasets} datasets (bars: mean ± SE; missing bar: not defined)")


def plot_coherence(experiment, partitions, datasets, colors, column, ylabel):
    """One coherence metric (GO lift) of every partition, one panel per dataset.

    Args:
        experiment: The Experiment.
        partitions: One row per partition.
        datasets: Datasets to draw.
        colors: Procedure name -> color.
        column: Metric column.
        ylabel: Axis label of the metric.
    """
    fig, axes = dataset_grid(len(datasets), 7, 5)
    for ax, dataset in zip(axes, datasets):
        part = partitions[partitions.dataset.eq(dataset)]
        positions = np.arange(len(part))
        ax.bar(positions, part[column], color=[colors[p] for p in part.procedure])
        if column == "go_lift":
            ax.axhline(1, color="gray", linestyle="--")
        ax.set(title=dataset, xticks=positions, xlabel="Partition (procedure, level)", ylabel=ylabel)
        ax.set_xticklabels(part.partition, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    random = [Line2D([], [], color="gray", linestyle="--", label="Random partition (lift 1)")] \
        if column == "go_lift" else []
    save_clustering(fig, experiment, colors, random, f"clustering_{column}.png",
                    f"Stage 1 {ylabel.split(':')[0]} of non-singleton clusters (missing bar: not defined)")


def save_clustering(fig, experiment, colors, extra_handles, filename, title):
    """Add title and a legend to the right (procedures plus extra handles), then save into the figures folder.

    Args:
        fig: Figure.
        experiment: The Experiment.
        colors: Procedure name -> color.
        extra_handles: Additional legend handles.
        filename: PNG file name.
        title: Figure title.
    """
    fig.suptitle(title)
    handles = [Line2D([], [], color=c, linewidth=3, label=n) for n, c in colors.items()] + extra_handles
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1, .5), fontsize=9)
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


PIPELINE_PANELS = (("auroc_selected_k", "Mean fold AUROC, K chosen on other folds"),
                   ("discovery_fraction", "Discoveries / tested clusters (BY 0.10)"),
                   ("null_any_discovery_rate", "Share of label shuffles with ≥ 1 discovery"),
                   ("redundancy_reduction", "Redundancy reduction (full data, medoid)"),
                   ("fidelity", "Fidelity (full data, medoid)"))


def pipeline_table(experiment, stage1_tables):
    """Per cohort and method: AUROC at K = 10 and with K chosen on held-out folds, discoveries, shuffle statistics,
    and stage 1 RR and fidelity.

    Args:
        experiment: The Experiment whose tables are read.
        stage1_tables: Earlier folders of stage 1 metrics (E6: procedures without rules), besides the experiment's.

    Returns:
        DataFrame, one row per dataset and method.
    """
    summary = pd.read_csv(experiment.tables / "prediction_summary.csv")
    auroc = summary.loc[summary.requested_k.eq(10), ["dataset", "method", "auroc_cv_mean"]]
    predictions = pd.read_csv(experiment.tables / "predictions.csv.gz")
    auroc = auroc.merge(held_out_k_auroc(predictions, CANDIDATE_K), on=["dataset", "method"])
    discoveries = pd.read_csv(experiment.tables / "discoveries.csv")
    discoveries["discovery_fraction"] = discoveries.real_discoveries / discoveries.tested_features
    discoveries = discoveries[["dataset", "method", "real_discoveries", "discovery_fraction",
                               "null_any_discovery_rate", "shuffle_p_value"]]
    stage1 = pd.concat([pd.read_csv(path) for folder in (experiment.tables, *stage1_tables)
                        for path in sorted(folder.glob("clustering_metrics_*.csv"))])
    # The medoid row of each partition (Identity has only the mean row: every cluster is one feature)
    stage1 = stage1.sort_values("aggregation", key=lambda aggregation: aggregation.ne("medoid"), kind="stable")
    stage1 = stage1.drop_duplicates(["dataset", "procedure"]).rename(columns=dict(procedure="method"))
    stage1 = stage1[["dataset", "method", "redundancy_reduction", "fidelity"]]
    return auroc.merge(discoveries, on=["dataset", "method"]).merge(stage1, on=["dataset", "method"], how="left")


def plot_pipeline_summary(experiment, stage1_tables):
    """E9 figure: per-method summaries over cohorts; writes pipeline_summary.csv.

    Args:
        experiment: The Experiment whose tables are read.
        stage1_tables: Earlier folders of stage 1 metrics (E6: procedures without rules).
    """
    colors = method_colors(experiment)
    table = pipeline_table(experiment, stage1_tables)
    table.to_csv(experiment.tables / "pipeline_summary.csv", index=False)
    names = list(colors)
    jitter = np.random.default_rng(0)

    # Bars: mean ± SE over cohorts, dots: cohorts; last panel: share of cohorts with shuffle p ≤ 0.05
    fig, axes = plt.subplots(1, len(PIPELINE_PANELS) + 1, figsize=(5 * (len(PIPELINE_PANELS) + 1), 7))
    for ax, (column, label) in zip(axes, PIPELINE_PANELS):
        for position, name in enumerate(names):
            values = table.loc[table.method.eq(name), column].dropna()
            if values.empty:
                continue
            ax.bar(position, values.mean(), yerr=values.std() / np.sqrt(len(values)), color=colors[name],
                   alpha=.7, capsize=3)
            ax.scatter(position + jitter.uniform(-.25, .25, len(values)), values, color="black", s=6, zorder=3)
        if column == "discovery_fraction":
            ax.set_yscale("symlog", linthresh=1e-4)
        if column == "null_any_discovery_rate":
            ax.axhline(.10, color="black", linestyle=":")
            ax.axhline(.10 + 2 * np.sqrt(.1 * .9 / experiment.n_shuffles), color="black", linestyle="--", alpha=.5)
        ax.set(title=label, ylabel=label, xticks=range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=8)
        ax.grid(axis="y", alpha=.2)
    significant = table.assign(significant=table.shuffle_p_value.le(.05)).groupby("method").significant.mean()
    axes[-1].bar(range(len(names)), [significant.get(name, np.nan) for name in names], color=list(colors.values()))
    axes[-1].set(title="Cohorts with shuffle p ≤ 0.05", ylabel="Share of cohorts", ylim=(0, 1), xticks=range(len(names)))
    axes[-1].set_xticklabels(names, rotation=90, fontsize=8)
    axes[-1].grid(axis="y", alpha=.2)
    save(fig, experiment, colors, "pipeline_summary.png",
         f"Stages 2-4 over {table.dataset.nunique()} cohorts (bars: mean ± SE, dots: cohorts; "
         "dotted line 0.10, dashed 0.10 + 2 SE)")


def plot_tradeoff_curves(experiment, curves, colors, marked):
    """Top-50 NNR against fidelity per cohort, for each criterion across merge levels (full data).

    Args:
        experiment: The Experiment.
        curves: tradeoff_curves table (dataset, criterion, r, marked, fidelity, nnr_top50, nnr_top50_chance).
        colors: Criterion -> color.
        marked: Criterion -> description of its ringed point (the level the experiment evaluates).
    """
    fig, axes = dataset_panels(experiment)
    for ax, dataset in zip(axes, experiment.datasets):
        part = curves[curves.dataset.eq(dataset)]
        for criterion, color in colors.items():
            curve = part[part.criterion.eq(criterion)].sort_values("r")
            ax.plot(curve.fidelity, curve.nnr_top50, color=color, linewidth=2, marker="o", markersize=4)
            ring = curve[curve.marked]
            ax.scatter(ring.fidelity, ring.nnr_top50, s=110, facecolors="none", edgecolors=color, linewidths=2, zorder=3)
            for _, point in curve[curve.r.round(3).isin((.3, .5, .7, .9))].iterrows():
                ax.annotate(f"{point.r:.1f}", (point.fidelity, point.nnr_top50), textcoords="offset points",
                            xytext=(4, 4), fontsize=7, color="#444444")
        ax.axhline(part.nnr_top50_chance.mean(), color="#9c9c9c", linestyle=":", linewidth=1)
        ax.set(title=dataset.replace("_unique", ""), xlabel="Fidelity (mean ρ² with own cluster feature)",
               ylabel="Top-50 NNR", ylim=(0, 1))
        ax.grid(alpha=.2)
    handles = [Line2D([], [], color=color, linewidth=2, marker="o", label=f"{criterion} across r (ring: {marked[criterion]})")
               for criterion, color in colors.items()]
    handles.append(Line2D([], [], color="#9c9c9c", linestyle=":", label="NNR chance level"))
    fig.suptitle("Merge level trade-off on the full data: Top-50 NNR against fidelity (numbers on points: r)")
    fig.legend(handles=handles, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .05, 1, .95))
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / "tradeoff_curves.png", dpi=150)
    plt.close(fig)


def plot_marginal_summaries(experiment, summaries, agreement, histograms):
    """E13 figures: distribution of the per-feature effects, median concentration curves, and agreement between
    statistics.

    Args:
        experiment: The Experiment.
        summaries: Rows of tables/set_summaries.csv.
        agreement: Rows of tables/statistic_agreement.csv.
        histograms: Rows of tables/effect_histograms.csv.gz.
    """
    from evaluation.selection import MARGINAL_STATISTICS  # display names
    colors = method_colors(experiment)
    statistics = list(MARGINAL_STATISTICS)
    reference = list(colors)[-1]  # the default method (Average linkage)
    plot_effect_distributions(experiment, histograms, colors, statistics, MARGINAL_STATISTICS)

    # Concentration: median over cohorts of the share of the total excess in the top q of columns
    qs = sorted(float(column.removeprefix("concentration_")) for column in summaries if column.startswith("concentration_"))
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), squeeze=False)
    for ax, statistic in zip(axes.flat, statistics):
        part = summaries[summaries.statistic.eq(statistic)]
        for name, color in colors.items():
            rows = part[part.method.eq(name)]
            medians = [rows[f"concentration_{q:g}"].median() for q in qs] + [1.]
            ax.plot(qs + [1.], medians, color=color, marker="o")
        ax.set(title=MARGINAL_STATISTICS[statistic], xscale="log", ylim=(-.05, 1.05),
               xlabel="Top fraction of columns q", ylabel="Median share of the total excess, C(q)")
        ax.grid(alpha=.2)
    save(fig, experiment, colors, "concentration.png",
         "Concentration of the signal (median over cohorts with signal above 2 null SD)")

    # Agreement between statistics: median per-feature Spearman over cohorts, reference method
    part = agreement[agreement.method.eq(reference)].groupby(["first", "second"]).spearman.median()
    matrix = pd.DataFrame(np.eye(len(statistics)), index=statistics, columns=statistics)
    for (first, second), value in part.items():
        matrix.loc[first, second] = matrix.loc[second, first] = value
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    for i in range(len(statistics)):
        for j in range(len(statistics)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    labels = [MARGINAL_STATISTICS[name] for name in statistics]
    ax.set(xticks=range(len(statistics)), yticks=range(len(statistics)),
           title=f"Per-feature Spearman between statistics (median over cohorts)\n{reference}")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.colorbar(image, ax=ax, label="Spearman correlation")
    fig.tight_layout()
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / "agreement.png", dpi=150)
    plt.close(fig)


def plot_effect_distributions(experiment, histograms, colors, statistics, names):
    """Share of features with an effect of at least t, against t, per method: all features of all cohorts, each cohort
    weighted equally; solid on the real labels, dashed on label permutations (the null).

    Args:
        experiment: The Experiment.
        histograms: Rows of tables/effect_histograms.csv.gz (dataset, method, statistic, labels, bin, bin_low, count).
        colors: Method name -> color.
        statistics: Statistic keys, one panel each.
        names: Statistic key -> display name.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), squeeze=False)
    for ax, statistic in zip(axes.flat, statistics):
        part = histograms[histograms.statistic.eq(statistic)]
        left = np.inf  # x axis starts where the first curve drops below 0.95
        for name, color in colors.items():
            for labels, style, width in (("real", "-", 1.8), ("permuted", "--", 1.)):
                rows = part[part.method.eq(name) & part.labels.eq(labels)]
                if rows.empty:
                    continue
                # Each cohort's histogram as shares, averaged over cohorts (equal weights)
                shares = rows.pivot_table(index="bin", columns="dataset", values="count", fill_value=0)
                pooled = (shares / shares.sum()).mean(axis=1).sort_index()
                at_least = pooled[::-1].cumsum()[::-1]  # share with effect >= the bin's lower edge
                low = rows.drop_duplicates("bin").set_index("bin").bin_low.reindex(at_least.index)
                keep = low > 0
                ax.step(low[keep], at_least[keep], where="post", color=color, ls=style, lw=width)
                left = min(left, low[keep & (at_least < .95)].min())
        ax.set(title=names[statistic], xscale="log", yscale="log", ylim=(1e-6, 1.5), xlim=(left / 2, None),
               xlabel="Effect t", ylabel="Share of features with effect ≥ t")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # short log ranges label minor ticks
        ax.grid(alpha=.2)
    handles = ([Line2D([], [], color=c, label=n) for n, c in colors.items()]
               + [Line2D([], [], color="black", ls="-", label="real labels"),
                  Line2D([], [], color="black", ls="--", label="permuted labels (null)")])
    fig.suptitle("Distribution of the per-feature effects: all features of all 16 cohorts, each cohort weighted equally")
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, .07, 1, .95))
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / "effect_distributions.png", dpi=150)
    plt.close(fig)


def plot_representation_gain(experiment, gains, suffix=""):
    """E14 figures: relative representation gain per method and aggregation, cohorts as points (gain.png), and the
    same by cluster size (gain_by_size.png). Only cohorts whose own excess is above 2 null SD have a relative gain.

    Args:
        experiment: The Experiment.
        gains: Rows of tables/representation_gain.csv with a relative_gain column (one weighting).
        suffix: Added to the file names (e.g. "_per_cluster").
    """
    methods = [method.name for method in experiment.methods[1:]]
    names = {"auroc": "AUROC effect", "information": "Balanced information"}
    styles = {"medoid": ("tab:gray", -.15), "mean": ("tab:blue", .15)}

    def panel(ax, part, title):
        """Cohort points and medians per method, medoid and mean side by side."""
        for aggregation, (color, offset) in styles.items():
            for x, method in enumerate(methods):
                values = part[part.method.eq(method) & part.aggregation.eq(aggregation)].relative_gain.dropna()
                ax.scatter(np.full(len(values), x + offset), values, color=color, s=14, alpha=.6)
                if len(values):
                    ax.hlines(values.median(), x + offset - .12, x + offset + .12, color=color, lw=2.5)
        ax.axhline(0, color="black", lw=.8)
        ax.set(title=title, xticks=range(len(methods)), ylabel="Relative gain (represented / own − 1)")
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)

    def finish(fig, filename, title):
        """Legend, title and save."""
        fig.legend(handles=[Line2D([], [], color=c, marker="o", ls="none", label=f"{a} (line: median)")
                            for a, (c, _) in styles.items()], loc="lower center", ncol=2)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, .06, 1, .95))
        experiment.figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(experiment.figures / filename, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), squeeze=False)
    for ax, statistic in zip(axes.flat, names):
        panel(ax, gains[gains.statistic.eq(statistic) & gains.cluster_size.eq("all")], names[statistic])
    finish(fig, f"gain{suffix}.png", f"Representation gain{suffix.replace('_', ' ')}, clusters of ≥ 2 (one point per cohort)")

    sizes = ["2-20", "21-1000", ">1000"]
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), squeeze=False)
    for row, statistic in enumerate(names):
        for ax, size in zip(axes[row], sizes):
            panel(ax, gains[gains.statistic.eq(statistic) & gains.cluster_size.eq(size)],
                  f"{names[statistic]}, clusters of {size}")
    finish(fig, f"gain_by_size{suffix}.png", f"Representation gain{suffix.replace('_', ' ')} by cluster size (one point per cohort)")


def cohort_boxes(ax, values, positions, colors, width, jitter, rng):
    """The project's boxplot (E15 style): a Tukey box per method (median in black, whiskers to the furthest cohort
    within 1.5 IQR) filled in the method's colour, with every cohort as a jittered dot instead of fliers.

    Args:
        ax: Axes.
        values: One array of cohort values per box.
        positions: x position of each box.
        colors: Colour of each box.
        width: Box width.
        jitter: Largest horizontal offset of a dot from its box's centre.
        rng: Random generator of the jitter.
    """
    boxes = ax.boxplot(values, positions=positions, widths=width, showfliers=False, patch_artist=True,
                       medianprops=dict(color="black"))
    for patch, color in zip(boxes["boxes"], colors):
        patch.set(facecolor=to_rgba(color, .25), edgecolor=color)
    for x, points, color in zip(positions, values, colors):
        ax.scatter(x + rng.uniform(-jitter, jitter, len(points)), points, s=10, color=color, zorder=3)


def cohort_ranges(ax, values, positions, colors, jitter, rng, marker="o"):
    """Point-range per method: every cohort as a small jittered dot, the median as a larger dot with a black edge and
    the interquartile range as a thin bar (E19; lighter than cohort_boxes).

    Args:
        ax: Axes.
        values: One array of cohort values per method.
        positions: x position of each method.
        colors: Colour of each method.
        jitter: Largest horizontal offset of a dot from its position.
        rng: Random generator of the jitter.
        marker: Marker of the dots and the median.
    """
    for x, points, color in zip(positions, values, colors):
        if len(points) == 0:
            continue
        ax.scatter(x + rng.uniform(-jitter, jitter, len(points)), points, s=9, color=color, alpha=.75, linewidth=0,
                   zorder=2, marker=marker)
        low, median, high = np.percentile(points, [25, 50, 75])
        ax.vlines(x, low, high, color=color, linewidth=2.5, zorder=3)
        ax.scatter(x, median, s=30, color=color, edgecolor="black", linewidth=.8, zorder=4, marker=marker)


def plot_feature_target_measures(experiment, measures, agreement, metrics, groups, reference_lines):
    """E15 figures: one boxplot panel per metric (methods on x, cohorts as points), the same as paired differences to
    Identity, and the metric agreement heatmap.

    Args:
        experiment: The Experiment.
        measures: Rows of tables/measures.csv (one per cohort and method).
        agreement: Rows of tables/agreement.csv (Spearman per cohort and metric pair).
        metrics: Metric column -> display name.
        groups: Group name -> metric columns, one figure row each.
        reference_lines: Metric column -> y value drawn dashed (no signal, or calibrated).
    """
    colors = method_colors(experiment)
    methods = list(colors)
    short = [name.split(",")[0].replace(" - bacteria", "").replace(" ρ²", "") for name in methods]
    wide = {metric: measures.pivot(index="dataset", columns="method", values=metric) for metric in metrics}

    def boxplot_grid(values_of, title, filename, line_of):
        """One panel per metric, one row per group; values_of(metric) -> one array of cohort values per method."""
        rng = np.random.default_rng(0)
        width = max(len(columns) for columns in groups.values())
        fig, axes = plt.subplots(len(groups), width, figsize=(4.6 * width, 4.4 * len(groups)), squeeze=False)
        for row, (group, columns) in enumerate(groups.items()):
            for ax in axes[row, len(columns):]:
                ax.set_visible(False)
            for ax, metric in zip(axes[row], columns):
                cohort_boxes(ax, values_of(metric), range(len(methods)), list(colors.values()), .55, .15, rng)
                if line_of(metric) is not None:
                    ax.axhline(line_of(metric), color="gray", lw=.8, ls="--")
                ax.set_title(f"{group}: {metrics[metric]}", fontsize=9)
                ax.set_xticks(range(len(methods)))
                ax.set_xticklabels(short, rotation=30, ha="right", fontsize=7)
                ax.grid(axis="y", alpha=.2)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, .97))
        experiment.figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(experiment.figures / filename, dpi=130)
        plt.close(fig)

    boxplot_grid(lambda metric: [wide[metric][name].dropna().to_numpy() for name in methods],
                 f"{len(metrics)} feature-target metrics per feature set (one point per cohort; dashed: no signal, "
                 "or 1 for calibration)", "metrics_boxplots.png", reference_lines.get)
    boxplot_grid(lambda metric: [(wide[metric][name] - wide[metric]["Identity"]).dropna().to_numpy()
                                 for name in methods],
                 "Paired difference to Identity per cohort (above 0: higher than Identity)",
                 "metrics_differences.png", lambda metric: 0)

    # Agreement: median over cohorts of the Spearman between two metrics across the methods
    names = list(metrics)
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for (first, second), value in agreement.groupby(["first", "second"]).spearman.median().items():
        matrix.loc[first, second] = matrix.loc[second, first] = value
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    labels = [metrics[name] for name in names]
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           title="Agreement between metrics: Spearman over the six methods, median over cohorts")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.colorbar(image, ax=ax, label="Spearman correlation")
    fig.tight_layout()
    fig.savefig(experiment.figures / "metric_agreement.png", dpi=150)
    plt.close(fig)


def plot_nested_prediction(experiment, summary, folds, methods):
    """E17 figures: per pipeline, the paired outer-AUROC difference to Identity per cohort (methods on x, cohorts as
    points, median bar); and the chosen C (and K) per method and pipeline.

    Args:
        experiment: The Experiment.
        summary: Rows of tables/cohort_summary.csv.
        folds: Rows of tables/fold_results.csv.
        methods: Method names in display order (Identity first).
    """
    pipelines = ["whole set", "Top-K", "whole set, C = 1"]
    others = methods[1:]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(pipelines), figsize=(5.5 * len(pipelines), 5), squeeze=False, sharey=True)
    for ax, pipeline in zip(axes[0], pipelines):
        part = summary[summary.pipeline.eq(pipeline)]
        values = [part.loc[part.method.eq(name), "difference"].dropna().to_numpy() for name in others]
        cohort_boxes(ax, values, range(len(others)), [METHOD_COLORS[name] for name in others], .5, .12, rng)
        ax.axhline(0, color="gray", ls="--", lw=.8)
        ax.set(title=pipeline, xticks=range(len(others)), ylabel="Outer AUROC minus Identity (per cohort)")
        ax.set_xticklabels(others, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Nested CV: paired AUROC difference to Identity (one point per cohort)")
    fig.tight_layout(rect=(0, 0, 1, .94))
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / "auroc_differences.png", dpi=150)
    plt.close(fig)

    tuned = folds[folds.pipeline.isin(["whole set", "Top-K"])]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (pipeline, column) in zip(axes, [("whole set", "C"), ("Top-K", "C"), ("Top-K", "K")]):
        part = tuned[tuned.pipeline.eq(pipeline)]
        table = part.groupby(["method", column]).size().unstack(fill_value=0).reindex(methods)
        table.plot.bar(ax=ax, rot=20)
        ax.set(title=f"{pipeline}: chosen {column}", xlabel="", ylabel="Outer folds")
        ax.legend(title=column, fontsize=7)
    fig.tight_layout()
    fig.savefig(experiment.figures / "chosen_settings.png", dpi=150)
    plt.close(fig)


# E18 feature sets in display order: colours from METHOD_COLORS, and a marker shape per set as a second cue
SET_MARKERS = ("o", "^", "s", "o", "D")
COHORT_LINE = "#c8c8c8"


def cohort_dots(ax, wide, colors, markers):
    """One dot per cohort and category, each cohort's dots joined by a thin line across the categories.

    Args:
        ax: Axes.
        wide: Cohorts × categories table of values.
        colors, markers: Style per category.
    """
    # A fixed small offset per cohort keeps its line straight and separates overlapping dots
    offsets = np.linspace(-.15, .15, len(wide))
    positions = np.arange(wide.shape[1])
    for offset, (_, row) in zip(offsets, wide.iterrows()):
        ax.plot(positions + offset, row.to_numpy(), color=COHORT_LINE, lw=.8, zorder=1)
    for position, column in enumerate(wide.columns):
        ax.scatter(position + offsets, wide[column], s=26, color=colors[position], marker=markers[position],
                   edgecolor="white", linewidth=.6, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([wrap(name) for name in wide.columns], fontsize=8)
    ax.grid(axis="y", alpha=.25)


def wrap(name, width=15):
    """A long display name broken into lines.

    Args:
        name: Name.
        width: Largest line length.

    Returns:
        Text with line breaks.
    """
    return "\n".join(textwrap.wrap(name, width))


def style_handles(methods):
    """Legend handles of the E18 feature sets.

    Args:
        methods: Set names in display order.

    Returns:
        List of Line2D handles.
    """
    return [Line2D([], [], ls="", marker=marker, color=METHOD_COLORS[name], markeredgecolor="white", markersize=7,
                   label=name) for name, marker in zip(methods, SET_MARKERS)]


def save_figure(fig, experiment, filename):
    """Save a figure into the experiment's figure folder and close it.

    Args:
        fig: The figure.
        experiment: The Experiment.
        filename: File name.
    """
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_nested_pipelines(experiment, summary, folds, k_curve, replication, decision, methods, pipelines):
    """E18 figures; every cohort is its own dot or line, nothing is summarized across cohorts.

    difference_to_identity.png: per pipeline, the AUROC difference to Identity per cohort and set (adjusted p of the
    two clusterings above their columns). auroc_by_cohort.png: per pipeline, the outer AUROC of every set per cohort,
    with Identity's fold AUROCs behind. pipelines_by_set.png: per set, the AUROC per cohort across pipelines.
    k_profiles.png: per clustering and ordering, the difference to Identity against K, one line per cohort.
    replication.png: pi1 per cohort and set.

    Args:
        experiment: The Experiment.
        summary: Rows of tables/cohort_summary.csv.
        folds: Rows of tables/fold_results.csv.
        k_curve: Rows of tables/k_curve.csv.
        replication: Rows of tables/replication.csv.
        decision: Rows of tables/decision.csv, or None (fewer than 5 cohorts).
        methods: Set names in display order (Identity first, then the collapses, then the two clusterings).
        pipelines: Pipeline names in display order.
    """
    colors, markers = [METHOD_COLORS[name] for name in methods], list(SET_MARKERS)
    others = methods[1:]

    # Difference to Identity, one panel per pipeline
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), sharey=True)
    for ax, pipeline in zip(axes.ravel(), pipelines):
        part = summary[summary.pipeline.eq(pipeline)]
        cohort_dots(ax, part.pivot(index="dataset", columns="method", values="difference")[others], colors[1:],
                    markers[1:])
        ax.axhline(0, color="#191919", lw=.8)
        if decision is not None:
            rows = decision[decision.rule.eq("prediction") & decision.pipeline.eq(pipeline)].set_index("method")
            for position, method in enumerate(others):
                if method in rows.index:
                    ax.text(position, 1.01, f"adj. p {rows.adjusted_p[method]:.2g}", fontsize=7, ha="center",
                            va="bottom", transform=ax.get_xaxis_transform())
        ax.set_title(pipeline, pad=14)
    for ax in axes[:, 0]:
        ax.set_ylabel("Outer AUROC minus Identity")
    fig.suptitle("AUROC difference to Identity per cohort\n(adjusted p: Westfall-Young over the 12 clustering tests)")
    fig.tight_layout()
    save_figure(fig, experiment, "difference_to_identity.png")

    # AUROC per cohort, one row per pipeline; cohorts ordered by Identity's whole-set AUROC
    identity_whole = summary[summary.method.eq("Identity") & summary.pipeline.eq(pipelines[0])]
    cohorts = identity_whole.sort_values("auroc").dataset.tolist()
    offsets = np.linspace(-.24, .24, len(methods))
    fig, axes = plt.subplots(len(pipelines), 1, figsize=(13, 2.3 * len(pipelines)), sharex=True, sharey=True)
    for ax, pipeline in zip(axes, pipelines):
        part = summary[summary.pipeline.eq(pipeline)].pivot(index="dataset", columns="method", values="auroc")
        part = part.reindex(index=cohorts, columns=methods)
        identity_folds = folds[folds.method.eq("Identity") & folds.pipeline.eq(pipeline)]
        for x, cohort in enumerate(cohorts):
            values = identity_folds.loc[identity_folds.dataset.eq(cohort), "auroc"]
            ax.scatter(np.full(len(values), x + offsets[0]), values, marker="_", s=60, color="#b0b0b0", lw=.8,
                       zorder=1)
            ax.plot(x + offsets, part.loc[cohort].to_numpy(), color=COHORT_LINE, lw=.8, zorder=2)
        for offset, method, color, marker in zip(offsets, methods, colors, markers):
            ax.scatter(np.arange(len(cohorts)) + offset, part[method], s=24, color=color, marker=marker,
                       edgecolor="white", linewidth=.5, zorder=3)
        ax.set_title(pipeline, fontsize=10, loc="left")
        ax.set_ylabel("Outer AUROC")
        ax.grid(axis="y", alpha=.25)
    axes[-1].set_xticks(range(len(cohorts)))
    axes[-1].set_xticklabels(cohorts, rotation=30, ha="right", fontsize=8)
    axes[-1].set_xlabel("Cohort (ordered by Identity's whole-set AUROC)")
    fold_handle = Line2D([], [], ls="", marker="_", markersize=10, color="#b0b0b0", label="Identity, one outer fold")
    fig.legend(handles=style_handles(methods) + [fold_handle], loc="upper center", ncol=6, fontsize=8,
               bbox_to_anchor=(.5, 1.0), frameon=False)
    fig.suptitle("Outer AUROC per cohort and feature set (mean of the outer folds)", y=1.02)
    fig.tight_layout(rect=(0, 0, 1, .98))
    save_figure(fig, experiment, "auroc_by_cohort.png")

    # Pipelines per set
    fig, axes = plt.subplots(1, len(methods), figsize=(3.4 * len(methods), 4.8), sharey=True)
    for ax, method, color, marker in zip(axes, methods, colors, markers):
        wide = summary[summary.method.eq(method)].pivot(index="dataset", columns="pipeline", values="auroc")
        cohort_dots(ax, wide[pipelines], [color] * len(pipelines), [marker] * len(pipelines))
        ax.set_title(method, fontsize=10)
    axes[0].set_ylabel("Outer AUROC")
    fig.suptitle("Outer AUROC per cohort across pipelines, for each feature set")
    fig.tight_layout()
    save_figure(fig, experiment, "pipelines_by_set.png")

    # Difference to Identity against K, one line per cohort coloured by its size
    sizes = folds.groupby("dataset").n_samples.first()
    norm = matplotlib.colors.Normalize(sizes.min(), sizes.max())
    shades = matplotlib.colors.LinearSegmentedColormap.from_list("cohort size", ["#a9c9f0", "#0b3d7a"])
    clusterings, orderings = methods[-2:], pipelines[1:]
    fig, axes = plt.subplots(len(clusterings), len(orderings), figsize=(3.2 * len(orderings), 3.3 * len(clusterings)),
                             sharex=True, sharey=True, squeeze=False)
    for row, method in enumerate(clusterings):
        for ax, ordering in zip(axes[row], orderings):
            part = k_curve[k_curve.method.eq(method) & k_curve.pipeline.eq(ordering)]
            for cohort, lines in part.groupby("dataset"):
                lines = lines.sort_values("K")
                ax.plot(lines.K, lines.difference, color=shades(norm(sizes[cohort])), lw=1)
            ax.axhline(0, color="#191919", lw=.8)
            ax.set_xscale("log")
            ax.grid(alpha=.25)
            ax.set_title(f"{method}\n{ordering}" if row == 0 else ordering, fontsize=8)
        axes[row, 0].set_ylabel(f"AUROC minus Identity\n({method})", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("K (columns kept)")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm, shades), ax=axes, label="Cohort size n", shrink=.6)
    fig.suptitle("AUROC difference to Identity at each K (C tuned per K), one line per cohort")
    save_figure(fig, experiment, "k_profiles.png")

    # Held-out replication of discoveries
    fig, ax = plt.subplots(figsize=(7.5, 4))
    cohort_dots(ax, replication.pivot(index="dataset", columns="method", values="pi1")[methods], colors, markers)
    ax.set_xlabel("Feature set")
    ax.set_ylabel("π̂1 of held-out p-values")
    ax.set_title("Held-out replication of discoveries (Mann-Whitney + BY on the outer training rows)", fontsize=10)
    fig.tight_layout()
    save_figure(fig, experiment, "replication.png")


def plot_metric_boxes(experiment, summary, column, ylabel, metrics, methods, ks, filename, title, limits=None,
                      null=None):
    """One panel per metric with the cohorts' values at a few K: per feature set a point-range (cohort_ranges)
    in the set's METHOD_COLORS colour, the sets side by side within each K group.

    Args:
        experiment: The Experiment.
        summary: One row per cohort, set, metric and K, with the plotted column.
        column: Column drawn on the y-axis (e.g. cv_score or inflation).
        ylabel: What the column is, shown under each metric's name.
        metrics: Metric key -> display name.
        methods: Set names in display order.
        ks: K values shown, one group each.
        filename: Figure file name.
        title: Figure title.
        limits: Optional metric -> (low, high) y-limits, to share the axes with another figure.
        null: Optional rows like summary with permuted labels; their mean over cohorts is marked with a black bar
            on each box (the value under no signal, when it is not 0).
    """
    slot = .8 / len(methods)  # width of one set inside a K group
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * slot
    colors = [METHOD_COLORS[method] for method in methods]
    rng = np.random.default_rng(0)  # jitter of the cohort dots
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 5))
    for ax, (metric, name) in zip(axes, metrics.items()):
        part = summary[summary.metric.eq(metric)]
        for group, k in enumerate(ks):
            values = [part.loc[part.method.eq(method) & part.K.eq(k), column].dropna().to_numpy()
                      for method in methods]
            cohort_ranges(ax, values, group + offsets, colors, .25 * slot, rng)
            if null is not None:
                means = [null.loc[null.metric.eq(metric) & null.method.eq(method) & null.K.eq(k), column].mean()
                         for method in methods]
                ax.scatter(group + offsets, means, marker="_", s=150, color="black", linewidths=2, zorder=4)
        # Zero line and light separators between the K groups
        ax.axhline(0, color="gray", lw=.8, ls="--")
        for boundary in np.arange(.5, len(ks) - .5):
            ax.axvline(boundary, color="#e0e0e0", lw=.8, zorder=0)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"K = {k}" for k in ks])
        ax.set_xlim(-.5, len(ks) - .5)
        if limits is not None:
            ax.set_ylim(limits[metric])
        ax.set(title=name, xlabel="Top-K size", ylabel=f"{name}\n{ylabel}")
        ax.grid(axis="y", alpha=.2)
    handles = [Line2D([], [], ls="", marker="o", markersize=6, color=color, markeredgecolor="black",
                      markeredgewidth=.8, label=method) for method, color in zip(methods, colors)]
    fig.legend(handles=handles, loc="lower center", ncol=len(methods), frameon=False, bbox_to_anchor=(.5, 0))
    reference = "; black bar: mean with permuted labels" if null is not None else ""
    fig.suptitle(f"{title}\nsmall dots: cohorts; large dot and bar: median and quartiles{reference}", fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, 1))
    save_figure(fig, experiment, filename)


def method_panel(ax, table, methods, label, rng):
    """One metric, methods on x: every cohort as a dot, with the median and quartiles (cohort_ranges), and the number of
    cohorts above each method (E22).

    Args:
        ax: Axes.
        table: Rows with method and value (one per cohort).
        methods: Method name -> tick label, in display order.
        label: y-axis label.
        rng: Random generator of the jitter.
    """
    positions = np.arange(len(methods))
    values = [table.value[table.method.eq(name)].dropna().to_numpy() for name in methods]
    cohort_ranges(ax, values, positions, [METHOD_COLORS[name] for name in methods], .12, rng)
    for x, cohorts in zip(positions, values):
        ax.text(x, 1.01, f"n={len(cohorts)}", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
    ax.set_xticks(positions, methods.values(), fontsize=8)
    ax.set_xlabel("Clustering method", fontsize=9)
    ax.set_ylabel(label, fontsize=9)
    ax.grid(axis="y", alpha=.2)


def plot_discovery_redundancy(experiment, table, metrics, methods, k):
    """E22 main figure 1: redundancy of the Top-K lead genes minus the cohort's null mean; a row per test, a column per
    metric.

    Args:
        experiment: The Experiment.
        table: Rows with test, metric, method and difference (one per cohort).
        metrics: Metric -> axis label, in display order.
        methods: Method name -> tick label, in display order.
        k: Number of lead genes.
    """
    tests = table.test.unique()
    rng = np.random.default_rng(0)  # jitter of the cohort dots
    fig, axes = plt.subplots(len(tests), len(metrics), figsize=(4.6 * len(metrics), 4.2 * len(tests)), sharey=True)
    for row, test in zip(axes, tests):
        for ax, (metric, label) in zip(row, metrics.items()):
            ax.axhline(0, color="black", ls="--", lw=1.1, zorder=1)
            part = table[table.test.eq(test) & table.metric.eq(metric)].assign(value=lambda t: t.difference)
            method_panel(ax, part, methods, f"{test}: redundancy minus null", rng)
            ax.set_title(label, fontsize=10, pad=14)
    fig.suptitle(f"Redundancy of the Top-{k} discoveries (one lead gene per discovered cluster), minus the cohort's null\n"
                 f"Dashed line: the null, the mean over 999 label shuffles of the Top-{k} genes. Higher = more redundant. "
                 "Dots: cohorts with enough discoveries; large dot and bar: median and quartiles.", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, "discovery_redundancy.png")


def test_slug(test):
    """File-name form of a test name ("Mann-Whitney" -> "mann_whitney")."""
    return test.lower().replace("-", "_").replace(" ", "_")


def method_handles(methods):
    """Legend handles of the feature sets or groupings: a dot in the METHOD_COLORS colour of each.

    Args:
        methods: Names in display order.

    Returns:
        List of Line2D handles.
    """
    return [Line2D([], [], ls="", marker="o", markersize=6, color=METHOD_COLORS[method], markeredgecolor="black",
                   markeredgewidth=.8, label=method) for method in methods]


def plot_global_null(experiment, rates, methods, alpha):
    """E20a and E20b figure, one file per test: per pipeline, the error rate under the global null, P(R >= 1) (cohort
    point-ranges, one group per correction in the table).

    Args:
        experiment: The Experiment.
        rates: One row per cohort and pipeline (method, test, correction, rate; n_columns if there is a BY group).
        methods: Set names in display order.
        alpha: The FDR level q.
    """
    corrections = list(dict.fromkeys(rates.correction))
    slot = .8 / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * slot
    colors = [METHOD_COLORS[method] for method in methods]
    for test in dict.fromkeys(rates.test):
        rng = np.random.default_rng(0)  # jitter of the cohort dots
        fig, ax = plt.subplots(figsize=(10, 5))
        for group, correction in enumerate(corrections):
            part = rates[rates.test.eq(test) & rates.correction.eq(correction)]
            values = [part.loc[part.method.eq(method), "rate"].to_numpy() for method in methods]
            cohort_ranges(ax, values, group + offsets, colors, .25 * slot, rng)
            if correction == "BY":
                # BY's level under the global null: q / H_m, at each set's median column count
                for x, method in zip(group + offsets, methods):
                    m = part.loc[part.method.eq(method), "n_columns"].median()
                    if np.isfinite(m):
                        ax.scatter(x, alpha / np.sum(1 / np.arange(1, m + 1)), marker="_", s=150, color="black",
                                   linewidths=2, zorder=4)
        ax.axhline(alpha, color="black", lw=1, ls="--")
        for boundary in np.arange(.5, len(corrections) - .5):
            ax.axvline(boundary, color="#e0e0e0", lw=.8, zorder=0)
        ax.set_xticks(range(len(corrections)))
        ax.set_xticklabels(corrections)
        ax.set_xlim(-.5, len(corrections) - .5)
        ax.set_ylim(0, 1.1 * max(alpha, rates.rate[rates.test.eq(test)].max()))
        ax.set(xlabel="Procedure", ylabel="Share of shuffles with a false discovery",
               title=f"{test}: error rate under shuffled labels, {rates.dataset.nunique()} cohorts")
        ax.grid(axis="y", alpha=.2)
        handles = method_handles(methods)
        handles += [Line2D([], [], color="black", lw=1, ls="--", label=f"q = {alpha}")]
        if "BY" in corrections:
            handles.append(Line2D([], [], ls="", marker="_", markersize=11, color="black", label="level of BY, q / H_m"))
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, 0))
        fig.tight_layout(rect=(0, .1, 1, 1))
        save_figure(fig, experiment, f"null_rate_by_pipeline_{test_slug(test)}.png")


def plot_tail_calibration(experiment, calibration, methods):
    """E20a figure, one file per test: the pooled tail calibration κ(t), one panel per prevalence stratum, one line per
    feature set.

    Args:
        experiment: The Experiment.
        calibration: Pooled kappa per method, test, stratum and threshold.
        methods: Set names in display order.
    """
    strata = list(dict.fromkeys(calibration.stratum))
    for test in dict.fromkeys(calibration.test):
        fig, axes = plt.subplots(1, len(strata), figsize=(5 * len(strata), 4), sharey=True)
        for ax, stratum in zip(axes, strata):
            for method in methods:
                part = calibration[calibration.method.eq(method) & calibration.test.eq(test)
                                   & calibration.stratum.eq(stratum)].sort_values("threshold")
                ax.plot(part.threshold, part.kappa, marker="o", color=METHOD_COLORS[method], label=method)
            ax.axhline(1, color="black", lw=.8, ls="--")
            ax.set_xscale("log")
            ax.set(title=f"Columns non-zero in {stratum} of samples", xlabel="Threshold t",
                   ylabel="κ(t) (observed / expected)")
            ax.grid(alpha=.2)
        fig.legend(handles=method_handles(methods), loc="lower center", ncol=len(methods), frameon=False,
                   bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}: tail calibration under the global null, p-values at or below t over the uniform "
                     "expectation, pooled over cohorts\n(1 = calibrated; above 1 = too many small p-values)",
                     fontsize=11)
        fig.tight_layout(rect=(0, .08, 1, 1))
        save_figure(fig, experiment, f"tail_calibration_{test_slug(test)}.png")


def plot_false_rejection_tail(experiment, shares, methods, procedure=""):
    """E20a and E20b figure, one file per test: survival curves of the false discoveries as a share of the hypotheses
    under the global null, P(share >= x) on log-log axes over 0 < x <= 1, two panels per row, one curve per feature set
    or grouping, pooled over cohorts (each cohort's shuffles weigh the same, since every cohort has the same number). A
    curve is flat at P(R >= 1) left of its smallest value and drops to 0 after its largest.

    Args:
        experiment: The Experiment.
        shares: One row per cohort, method, test, panel and shuffle, with the share of false discoveries.
        methods: Set names in display order.
        procedure: Text shown after the test in the title (e.g. " + BH"), if all panels share one procedure.
    """
    panels = list(dict.fromkeys(shares.panel))
    x_left = 1e-7
    y_floor = .5 / (shares.dataset.nunique() * shares.shuffle.nunique())  # half the smallest probability shown
    n_rows = -(-len(panels) // 2)
    for test in dict.fromkeys(shares.test):
        fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4.2 * n_rows + .6), squeeze=False)
        for ax, panel in zip(axes.ravel(), panels):
            for method in methods:
                values = shares.share[shares.test.eq(test) & shares.panel.eq(panel)
                                      & shares.method.eq(method)].to_numpy()
                if not len(values) or not np.any(values > 0):
                    continue
                # P(share >= x) is left-continuous: on (u_(i-1), u_i] it equals its value at u_i
                positive = np.unique(values[values > 0])
                survival = (len(values) - np.searchsorted(np.sort(values), positive, side="left")) / len(values)
                x = np.r_[x_left, positive, positive[-1]]
                y = np.r_[survival[0], survival, y_floor]
                ax.step(x, y, where="pre", color=METHOD_COLORS[method])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(x_left, 1)
            ax.set_ylim(y_floor, .2)
            ax.set(title=panel, xlabel="x (false discoveries / hypotheses)", ylabel="P(false discoveries ≥ x)")
            ax.grid(alpha=.2, which="both")
        for ax in axes.ravel()[len(panels):]:
            ax.set_visible(False)
        handles = [Line2D([], [], color=METHOD_COLORS[method], label=method) for method in methods]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}{procedure}: how large are the false discoveries under shuffled labels? "
                     f"{shares.dataset.nunique()} cohorts × 999 shuffles\neach curve is P(any false discovery) left of "
                     "its smallest value and drops to 0 after its largest", fontsize=11)
        fig.tight_layout(rect=(0, .1 / n_rows, 1, 1))
        save_figure(fig, experiment, f"false_rejection_tail_{test_slug(test)}.png")


BURST_EDGES = (0, 1, 10, 100, 1000, np.inf)  # classes of the number of false discoveries in one shuffle
BURST_LABELS = ("1", "2–10", "11–100", "101–1,000", "more than 1,000")
BURST_SHADES = ("#c6dbef", "#9ecae1", "#4292c6", "#08519c", "#08264d")  # one hue, light to dark: a size, not a method


def plot_burst_size(experiment, counts, methods):
    """E20b figure, one file per test: how often and how large the false gene discoveries are under shuffled labels. One
    panel per procedure, one stacked bar per grouping: its length is the share of shuffles with any false discovery
    (pooled over cohorts) and its colours split it by their number, from few to many. The number on the bar is the mean
    over these shuffles, drawn where it falls in the bar, which is sorted by the number of false discoveries.

    Args:
        experiment: The Experiment.
        counts: One row per cohort, grouping, test, procedure and shuffle, gene level, with V.
        methods: Grouping names in display order; a grouping without one of the procedures has no bar in its panel.
    """
    procedures = list(dict.fromkeys(counts.procedure))
    for test in dict.fromkeys(counts.test):
        fig, axes = plt.subplots(1, len(procedures), figsize=(4.6 * len(procedures) + 3.8, 4.8), sharex=True,
                                 sharey=True)
        for ax, procedure in zip(axes, procedures):
            for position, method in enumerate(methods):
                V = counts.V[counts.test.eq(test) & counts.procedure.eq(procedure) & counts.method.eq(method)]
                if not len(V):
                    continue
                shares = 100 * pd.cut(V[V > 0], BURST_EDGES).value_counts(sort=False).to_numpy() / len(V)
                ax.barh(position, shares, left=np.r_[0, np.cumsum(shares)[:-1]], color=BURST_SHADES, height=.65,
                        edgecolor="white", linewidth=.6)
                mean = V[V > 0].mean()
                ax.text(100 * np.sum((V > 0) & (V <= mean)) / len(V), position,
                        f"{mean:,.1f}" if mean < 10 else f"{mean:,.0f}", ha="center", va="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor="black", linewidth=.8))
            ax.axvline(10, color="black", lw=1, ls="--")
            ax.set(yticks=range(len(methods)), yticklabels=methods, title=f"{procedure}, genes",
                   xlabel="Shuffles with a false discovery, % (FDR)")
            ax.grid(axis="x", alpha=.2)
        axes[0].invert_yaxis()
        axes[0].set_ylabel("Grouping")
        handles = [plt.Rectangle((0, 0), 1, 1, color=shade, label=label)
                   for shade, label in zip(BURST_SHADES, BURST_LABELS)]
        handles.append(Line2D([], [], color="black", lw=1, ls="--", label="q = 10%"))
        fig.legend(handles=handles, title="False discoveries in one shuffle (number on the bar: mean)",
                   loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}: size of the false discoveries under shuffled labels, {counts.dataset.nunique()} cohorts")
        fig.tight_layout(rect=(0, .13, 1, 1))
        save_figure(fig, experiment, f"burst_size_{test_slug(test)}.png")


def plot_false_discovery_density(experiment, counts, methods, procedure="TreeBH", suffix=""):
    """E20b figure, one file per test: distribution of the number of false gene discoveries in one shuffle,
    given at least one, pooled over cohorts, one row per grouping. The x-axis is logarithmic and every bin doubles the
    number (1, 2-3, 4-7, ...), so all bins have the same width. The heights of a row add up to 1.
    Rows are ordered by the mean, smallest on top. Dotted lines: the 50%, 90% and 95% quantiles. Both given at
    least one.
    Next to the name: the share of shuffles with a false discovery (the FDR, as every discovery is false).

    Args:
        experiment: The Experiment.
        counts: One row per cohort, grouping, test and shuffle, gene level of one procedure per grouping, with V.
        methods: Grouping names.
        procedure: Name of the procedure, for the title.
        suffix: Added to the file name.
    """
    edges = 2 ** np.arange(int(np.log2(counts.V.max())) + 2)
    for test in dict.fromkeys(counts.test):
        fig, axes = plt.subplots(len(methods), 1, figsize=(8.5, 1.25 * len(methods) + 1.2), sharex=True, sharey=True)
        means = counts[counts.test.eq(test) & counts.V.gt(0)].groupby("method").V.mean()
        for ax, method in zip(axes, means[methods].sort_values().index):
            V = counts.V[counts.test.eq(test) & counts.method.eq(method)]
            ax.stairs(np.histogram(V, edges)[0] / np.sum(V > 0), edges, fill=True, color=METHOD_COLORS[method])
            # Quantiles as lines; their values and the mean are listed to the right of the row
            values = [f"mean: {means[method]:,.0f}"]
            for level, value in V[V > 0].quantile([.5, .9, .95]).items():
                ax.axvline(value, color="black", lw=1.2, ls=":", clip_on=False)
                ax.text(value, 1.02, f"{level:.0%}", transform=ax.get_xaxis_transform(), fontsize=7.5,
                        ha="right" if level == .9 else "center")  # the 90% and 95% lines can be close
                values.append(f"{level:.0%}: {value:,.0f}")
            ax.text(1.02, .5, "\n".join(values), transform=ax.transAxes, va="center", fontsize=8.5)
            ax.set(xscale="log", xlim=(1, edges[-1]))
            ax.set_ylabel(f"{wrap(method)}\n({100 * np.mean(V > 0):.1f}%)", rotation=0, ha="right", va="center")
            ax.grid(alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].xaxis.set_major_formatter("{x:,.0f}")
        axes[-1].set_xlabel("False discoveries in one shuffle")
        fig.supylabel("Probability, given at least one false discovery", fontsize=10)
        fig.suptitle(f"{test}, {procedure}: false discoveries under shuffled labels, {counts.dataset.nunique()} cohorts\n"
                     "(%): shuffles with a false discovery (FDR)", fontsize=11)
        fig.tight_layout()
        save_figure(fig, experiment, f"false_discovery_density{suffix}_{test_slug(test)}.png")


def plot_qq(experiment, qq, methods, tested="columns of each feature set", suffix=""):
    """E20a and E20b figure, one file per test: QQ-plot of the null p-values against the uniform distribution, one panel per
    cohort, one line per feature set, on -log10 axes. Each point pairs a threshold t (observed quantile) with the
    share of null p-values at or below it (the uniform quantile with that probability); uniform p-values lie on the
    diagonal, too many small p-values lie above it.

    Args:
        experiment: The Experiment.
        qq: One row per cohort, set, test and threshold (edge, at_or_below, total), pooled over shuffles.
        methods: Set names in display order.
        tested: What the p-values test, for the title.
        suffix: Added to the file name.
    """
    datasets = list(dict.fromkeys(qq.dataset))
    n_columns = 5
    n_rows = -(-len(datasets) // n_columns)
    for test in dict.fromkeys(qq.test):
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(3.2 * n_columns, 3.1 * n_rows), sharex=True,
                                 sharey=True, squeeze=False)
        for ax, dataset in zip(axes.ravel(), datasets):
            for method in methods:
                part = qq[qq.dataset.eq(dataset) & qq.test.eq(test) & qq.method.eq(method) & (qq.at_or_below > 0)]
                ax.plot(-np.log10(part.at_or_below / part.total), -np.log10(part.edge), color=METHOD_COLORS[method],
                        lw=1.2)
            limit = 8
            ax.plot([0, limit], [0, limit], color="black", lw=.8, ls="--")
            ax.set(xlim=(0, limit), ylim=(0, limit), title=dataset)
            ax.title.set_fontsize(9)
            ax.grid(alpha=.2)
        for ax in axes.ravel()[len(datasets):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Expected -log10 p (uniform)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed -log10 p")
        handles = [Line2D([], [], color=METHOD_COLORS[method], label=method) for method in methods]
        fig.legend(handles=handles, loc="lower center", ncol=len(methods), frameon=False, bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}: QQ-plot of the null p-values against the uniform distribution, all {tested} pooled over "
                     "999 label permutations\nabove the dashed diagonal: more small p-values than uniform "
                     "(anti-conservative); below: conservative", fontsize=11)
        fig.tight_layout(rect=(0, .04, 1, 1))
        save_figure(fig, experiment, f"qq{suffix}_{test_slug(test)}.png")


def plot_topk_redundancy_curves(experiment, nnr, methods, procedure):
    """E21 figure, one file per test: Top-K NNR of the discoveries on the real labels against K, one panel per cohort, one
    line per grouping. A line ends at the last K with that many discoveries. Dotted: the chance level (median over the
    groupings).

    Args:
        experiment: The Experiment.
        nnr: One row per cohort, test, grouping and K, with value and chance.
        methods: Grouping names in display order.
        procedure: Name of the procedure, for the title.
    """
    datasets = list(experiment.datasets)
    n_columns = min(5, len(datasets))
    n_rows = -(-len(datasets) // n_columns)
    for test in dict.fromkeys(nnr.test):
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(3.2 * n_columns, 2.9 * n_rows + .8), sharex=True, sharey=True,
                                 squeeze=False)
        for ax, dataset in zip(axes.ravel(), datasets):
            part = nnr[nnr.dataset.eq(dataset) & nnr.test.eq(test)]
            for method in methods:
                line = part[part.method.eq(method)].sort_values("K")
                # Identity is wider, since Gene collapse often covers it
                ax.plot(line.K, line.value, marker="o", markersize=3.5, lw=4 if method == "Identity" else 1.4,
                        color=METHOD_COLORS[method])
            chance = part.groupby("K").chance.median()
            ax.plot(chance.index, chance, color="black", lw=1, ls=":")
            ax.set(xscale="log", ylim=(0, 1))
            ax.set_title(dataset, fontsize=9)
            ax.grid(alpha=.2)
            if part.empty:
                ax.text(.5, .5, "fewer than 10 discoveries", transform=ax.transAxes, ha="center", fontsize=8)
        for ax in axes.ravel()[len(datasets):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("K (most significant discoveries)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Top-K NNR")
        handles = [Line2D([], [], color=METHOD_COLORS[method], marker="o", markersize=3.5, label=method)
                   for method in methods]
        handles.append(Line2D([], [], color="black", lw=1, ls=":", label="chance level"))
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}, {procedure}: redundancy of the Top-K discoveries on the real labels (lower is better)",
                     fontsize=11)
        fig.tight_layout(rect=(0, .25 / (n_rows + 1), 1, 1))
        save_figure(fig, experiment, f"topk_redundancy_{test_slug(test)}.png")


def plot_redundancy_summary(experiment, lists, methods, procedures, k):
    """E21 figure, one file per test: redundancy of the discovery lists on the real labels, cohort point-ranges per
    procedure and grouping. Left: Top-K NNR. Right: redundancy reduction of the whole list against plain BH's list.

    Args:
        experiment: The Experiment.
        lists: One row per cohort, test, grouping and procedure, with nnr and reduction.
        methods: Grouping names in display order.
        procedures: Procedure names in display order.
        k: The K of nnr.
    """
    slot = .8 / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * slot
    colors = [METHOD_COLORS[method] for method in methods]
    panels = [("nnr", f"Top-{k} NNR (lower is better)", "Near-copies among the most significant discoveries"),
              ("reduction", "Redundancy reduction (higher is better)", "Whole list, against plain BH's list (= 0)")]
    for test in dict.fromkeys(lists.test):
        rng = np.random.default_rng(0)  # jitter of the cohort dots
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (column, label, title) in zip(axes, panels):
            for group, procedure in enumerate(procedures):
                part = lists[lists.test.eq(test) & lists.procedure.eq(procedure)]
                values = [part.loc[part.method.eq(method), column].dropna().to_numpy() for method in methods]
                cohort_ranges(ax, values, group + offsets, colors, .25 * slot, rng)
            for boundary in np.arange(.5, len(procedures) - .5):
                ax.axvline(boundary, color="#e0e0e0", lw=.8, zorder=0)
            ax.set_xticks(range(len(procedures)))
            ax.set_xticklabels(procedures)
            ax.set(xlim=(-.5, len(procedures) - .5), xlabel="Procedure", ylabel=label, title=title)
            ax.grid(axis="y", alpha=.2)
        axes[0].set_ylim(0, 1)
        axes[1].axhline(0, color="gray", lw=.8, ls="--")
        fig.legend(handles=method_handles(methods), loc="lower center", ncol=len(methods), frameon=False,
                   bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}: redundancy of the discoveries on the real labels\nsmall dots: cohorts; large dot and bar: "
                     "median and quartiles", fontsize=11)
        fig.tight_layout(rect=(0, .06, 1, 1))
        save_figure(fig, experiment, f"redundancy_summary_{test_slug(test)}.png")


def plot_p_density(experiment, qq, methods):
    """E20a figure, one file per test: density of the null p-values on [0, 1], one panel per cohort, one line per
    feature set. Uniform p-values have density 1. The bins end at the saved thresholds nearest to multiples of 0.05.

    Args:
        experiment: The Experiment.
        qq: One row per cohort, set, test and threshold (edge, at_or_below, total), pooled over shuffles.
        methods: Set names in display order.
    """
    edges = np.sort(qq.edge.unique())
    kept = np.unique(np.abs(edges[:, None] - np.arange(.05, 1.01, .05)).argmin(axis=0))
    bins = np.r_[0, edges[kept]]
    datasets = list(dict.fromkeys(qq.dataset))
    n_columns = 5
    n_rows = -(-len(datasets) // n_columns)
    for test in dict.fromkeys(qq.test):
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(3.2 * n_columns, 2.8 * n_rows), sharex=True,
                                 sharey=True, squeeze=False)
        for ax, dataset in zip(axes.ravel(), datasets):
            for method in methods:
                part = qq[qq.dataset.eq(dataset) & qq.test.eq(test) & qq.method.eq(method)].sort_values("edge")
                # Share of the p-values in each bin over the bin's width
                share = np.diff(np.r_[0, part.at_or_below.to_numpy()[kept]]) / part.total.iloc[0]
                ax.stairs(share / np.diff(bins), bins, baseline=None, color=METHOD_COLORS[method], lw=1.3)
            ax.axhline(1, color="black", lw=.8, ls="--")
            ax.set(xlim=(0, 1), ylim=(.6, 1.4))  # the same range for every test
            ax.set_title(dataset, fontsize=9)
            ax.grid(alpha=.2)
        for ax in axes.ravel()[len(datasets):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Null p-value")
        for ax in axes[:, 0]:
            ax.set_ylabel("Density")
        handles = [Line2D([], [], color=METHOD_COLORS[method], label=method) for method in methods]
        handles.append(Line2D([], [], color="black", lw=.8, ls="--", label="uniform"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(.5, 0))
        fig.suptitle(f"{test}: density of the null p-values, all columns of each feature set pooled over 999 label "
                     "permutations\n(y-axis from 0.6 to 1.4; the far tail is in the QQ-plot)", fontsize=11)
        fig.tight_layout(rect=(0, .04, 1, 1))
        save_figure(fig, experiment, f"p_density_{test_slug(test)}.png")


def plot_power(experiment, scores, methods):
    """E23 figure 1: recall of the true genes relative to BH, one row per test. Left: BH at the same q. Right (where
    computed): the BH ranking cut at the method's own number of discoveries.

    Args:
        experiment: The Experiment.
        scores: Rows of one true list and q, with dataset, test, method, recall and recall_same_length.
        methods: Method name -> tick label, in display order (Identity, the baseline, first).
    """
    tests = list(dict.fromkeys(scores.test))
    panels = {(test, column): title for test in tests for column, title in
              (("same_q", "against BH at the same q"), ("same_length", "against a BH list of the same length"))}
    panels = {key: title for key, title in panels.items() if key != ("two-part", "same_length")}
    rng = np.random.default_rng(0)  # jitter of the cohort dots
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 4.6), sharey=True)
    compared = {name: label for name, label in methods.items() if name != "Identity"}
    for ax, ((test, column), title) in zip(axes, panels.items()):
        part = scores[scores.test.eq(test)]
        bh = part[part.method.eq("Identity")].set_index("dataset").recall
        reference = part.dataset.map(bh) if column == "same_q" else part.recall_same_length
        ax.axhline(1, color="black", ls="--", lw=1.1, zorder=1)
        method_panel(ax, part.assign(value=part.recall / reference), compared, "Recall / recall of BH", rng)
        ax.set_title(f"{test}, {title}", fontsize=10, pad=14)
    fig.suptitle("Power relative to BH, one dot per left-out cohort (dashed line: BH)\n"
                 "Large dot and bar: median and quartiles.", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, "power_relative_to_bh.png")


def plot_power_error_curve(experiment, scores, methods):
    """E23 figure 2: mean recall against mean FDP over the left-out cohorts, one curve over q per method, one panel per
    test. Higher and further left is better.

    Args:
        experiment: The Experiment.
        scores: Rows of one true list, with test, q, method, dataset, recall and fdp.
        methods: Method name -> tick label, in display order.
    """
    tests = list(dict.fromkeys(scores.test))
    fig, axes = plt.subplots(1, len(tests), figsize=(5.4 * len(tests), 4.8), sharey=True)
    for ax, test in zip(axes, tests):
        part = scores[scores.test.eq(test)]
        # Cohorts with a discovery by every method at every q, so that all points average the same cohorts
        complete = part.groupby("dataset").fdp.apply(lambda fdp: fdp.notna().all())
        part = part[part.dataset.map(complete)]
        means = part.groupby(["method", "q"])[["fdp", "recall"]].mean()
        for name, label in methods.items():
            curve = means.loc[name]
            ax.plot(curve.fdp, curve.recall, color=METHOD_COLORS[name], marker="o", ms=5, lw=1.6,
                    label=label.replace("\n", " "))
        for q, point in means.loc["Identity"].iterrows():
            ax.annotate(f"q = {q:g}", (point.fdp, point.recall), textcoords="offset points", xytext=(6, -4), fontsize=7)
        ax.margins(x=.12)
        ax.set(xlabel="FDP (share of discoveries not on the true list)", ylabel="Recall of the true genes",
               title=f"{test}, mean of {complete.sum()} cohorts")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Power against error, q from 0.01 to 0.20", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, "power_against_error.png")


def plot_power_against_burst(experiment, scores, burst, methods):
    """E23 figure 3: mean recall over the left-out cohorts against the mean number of false genes in a shuffle that has
    any (E20b), one point per method, one panel per test. Higher and further left is better.

    Args:
        experiment: The Experiment.
        scores: Rows of one true list and q, with test, method and recall.
        burst: Mean number of false genes, indexed by (test, method).
        methods: Method name -> tick label, in display order.
    """
    recall = scores.groupby(["test", "method"]).recall.mean()
    tests = list(dict.fromkeys(scores.test))
    fig, axes = plt.subplots(1, len(tests), figsize=(5.4 * len(tests), 4.6), sharey=True)
    for ax, test in zip(axes, tests):
        for name, label in methods.items():
            ax.scatter(burst[test, name], recall[test, name], s=70, color=METHOD_COLORS[name], edgecolor="black",
                       linewidth=.8, zorder=3, label=label.replace("\n", " "))
        ax.set(xscale="log", xlabel="Mean number of false genes in a shuffle with any (E20b, 15 cohorts)",
               ylabel="Recall of the true genes (mean over cohorts)", title=test)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 3)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(.12)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Power against burst size at q = 0.10", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, "power_against_burst.png")


def plot_power_by_definition(experiment, results, units, methods):
    """E24 extension: recall relative to BH and FDP difference to BH for every definition of a discovery.

    Args:
        experiment: The Experiment.
        results: One row per unit and method, with recall_ratio, low, high and fdp_difference.
        units: Unit name -> tick label, in display order.
        methods: Method name -> label, in display order (Identity, the baseline, is not drawn).
    """
    compared = [name for name in methods if name != "Identity"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, name in enumerate(compared):
        part = results[results.method.eq(name)].set_index("unit").loc[list(units)]
        x = np.arange(len(units)) + (i - (len(compared) - 1) / 2) * .14
        style = dict(color=METHOD_COLORS[name], marker="o", ms=6, ls="none", label=methods[name].replace("\n", " "))
        axes[0].errorbar(x, part.recall_ratio, yerr=[part.recall_ratio - part.low, part.high - part.recall_ratio], lw=1.4, **style)
        axes[1].plot(x, part.fdp_difference, **style)
    for ax, line, title, label in ((axes[0], 1, "Power relative to BH (bars: 90% bootstrap interval)", "Mean recall / mean recall of BH"),
                                   (axes[1], 0, "Error relative to BH", "Mean FDP minus FDP of BH")):
        ax.axhline(line, color="black", ls="--", lw=1.1, zorder=1)
        ax.set_xticks(np.arange(len(units)), units.values())
        ax.set(xlabel="What counts as one discovery", ylabel=label)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"The same discoveries counted in four units, {results.n_cohorts.max()} left-out cohorts (dashed line: BH)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, "power_by_definition.png")


def plot_error_by_level(experiment, summary, settings, levels, methods, q, columns=None, n_cohorts=5, filename="error_by_level.png", root_scale=False):
    """E25, E26: counted FDR at every level, one panel per design; the mean over the cohorts, with the range of the cohorts.

    Args:
        experiment: The Experiment.
        summary: One row per setting (column "setting" or "cell"), method and level: fdr (mean over cohorts), lowest and
            highest cohort.
        settings: Setting name -> panel title, in display order.
        levels: Level name -> tick label, from fine to coarse.
        methods: Method name -> marker, in drawing order.
        q: Nominal level.
        columns: Panels per row (default: one row).
        n_cohorts: Cohorts behind a mean, for the title.
        filename: Name of the figure.
        root_scale: Square-root axis, which spreads the errors around q.
    """
    columns = columns or len(settings)
    rows = -(-len(settings) // columns)
    panel_of = summary["setting" if "setting" in summary else "cell"]
    fig, axes = plt.subplots(rows, columns, figsize=(3.9 * columns, 4.4 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    for ax, (setting, title) in zip(axes.flat, settings.items()):
        for k, (method, marker) in enumerate(methods.items()):
            part = summary[panel_of.eq(setting) & summary.method.eq(method)].set_index("level").loc[list(levels)]
            x = np.arange(len(levels)) + (k - (len(methods) - 1) / 2) * .09
            ax.vlines(x, part.lowest, part.highest, color=METHOD_COLORS[method], lw=1.2, alpha=.5, zorder=2)
            ax.plot(x, part.fdr, color=METHOD_COLORS[method], marker=marker, ms=7, lw=2, mec="white", mew=.8, label=method, zorder=3)
        ax.axhline(q, color="black", ls="--", lw=1.1, zorder=1)
        ax.set_xticks(np.arange(len(levels)), levels.values(), fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("What counts as one discovery")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Counted FDR ({'square-root scale' if root_scale else 'share of false units'})")
    if root_scale:
        axes[0, 0].set_yscale("function", functions=(lambda v: np.sqrt(np.maximum(v, 0)), np.square))
        axes[0, 0].set_yticks([0, .01, .05, .1, .2, .4, .6, .8, 1])
    axes[0, 0].set_ylim(0, 1)
    last = axes.flat[len(settings) - 1]
    last.text(.02, q + .012, f"nominal {q:.2f}", fontsize=8, transform=last.get_yaxis_transform())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), frameon=False, bbox_to_anchor=(.5, -.06 / rows))
    fig.suptitle(f"Error of the same gene lists, counted in units of growing size (mean of {n_cohorts} cohorts; bars: range of the cohorts)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_recall_by_cell(experiment, recall, cells, methods, filename):
    """E26: gene recall per cell of data, one point-range per method (cohort dots, median and quartiles).

    Args:
        experiment: The Experiment.
        recall: DataFrame (cell, method) × cohorts, mean recall over the lists.
        cells: Cell name -> tick label, in display order.
        methods: Method names, in drawing order.
        filename: Name of the figure.
    """
    fig, ax = plt.subplots(figsize=(1.9 * len(cells) + 2, 4.6))
    rng, width = np.random.default_rng(0), .8 / len(methods)
    for k, method in enumerate(methods):
        values = [recall.loc[(cell, method)].dropna().to_numpy() for cell in cells]
        positions = np.arange(len(cells)) + (k - (len(methods) - 1) / 2) * width
        cohort_ranges(ax, values, positions, [METHOD_COLORS[method]] * len(cells), .15 * width, rng)
        ax.scatter([], [], color=METHOD_COLORS[method], label=method)
    ax.set_xticks(np.arange(len(cells)), [title.replace(", ", ",\n") for title in cells.values()], fontsize=9)
    ax.set_ylabel("Gene recall (share of the true genes found)")
    ax.set_xlabel("Data with known truth (A: real signal; B: planted signal)")
    ax.set_title(f"Power of each method at nominal FDR 0.10 (dots: {recall.shape[1]} cohorts; large dot: median; bar: quartiles)", fontsize=11)
    ax.set_ylim(0, None)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


# ---------- E27: one combined comparison ----------

METHOD_MARKERS = ("o", "s", "D", "^", "v", "P", "X")  # second cue besides the colour, in the order of the methods


def method_legend(fig, methods, extra=()):
    """One legend below the figure: marker and colour of every method, plus other handles.

    Args:
        fig: The figure.
        methods: Method name -> display name.
        extra: Further legend handles.
    """
    handles = [Line2D([], [], color=METHOD_COLORS[name], marker=marker, ls="", ms=8, mec="black", mew=.6, label=label)
               for (name, label), marker in zip(methods.items(), METHOD_MARKERS)]
    fig.legend(handles=[*handles, *extra], loc="upper center", ncol=len(handles) + len(extra), frameon=False, bbox_to_anchor=(.5, 0))


def tidy_axes(ax, grid="y"):
    """Light grid, no box."""
    ax.grid(axis=grid, alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def shared_range(axes, axis="y"):
    """Give panels that show the same measure one range: from the smallest to the largest value drawn in any of them.

    Args:
        axes: Panels of one measure, on the same type of scale, with everything drawn.
        axis: "x" or "y".
    """
    drawn = np.array([getattr(ax.dataLim, f"interval{axis}") for ax in axes])
    scale = getattr(axes[0], f"{axis}axis").get_transform()
    low, high = scale.transform(np.array([drawn.min(), drawn.max()]))
    margin = .05 * (high - low) or .05  # 5% on the axis scale (linear or log), so that no marker is cut
    for ax in axes:
        getattr(ax, f"set_{axis}lim")(scale.inverted().transform(np.array([low - margin, high + margin])))


def plot_unit_shares(experiment, rows, levels, methods, filename):
    """E27, figure 1: what the reported units of an average planted list are, at every level.

    Args:
        experiment: The Experiment.
        rows: Planted cells at one q: reported, false and found units per cohort, cell and method.
        levels: Level name -> display name.
        methods: Method name -> display name.
        filename: Name of the figure.
    """
    totals = rows.groupby(["dataset", "level", "method"])[["reported", "false", "found"]].mean()
    shares = totals[["false", "found"]].div(totals.reported, axis=0).groupby(["level", "method"]).mean()
    counts = totals.reported.groupby(["level", "method"]).mean()
    fig, axes = plt.subplots(1, len(levels), figsize=(3.4 * len(levels), 4.2), sharey=True)
    x = np.arange(len(methods))
    for ax, (level, label) in zip(axes, levels.items()):
        part = shares.loc[level].loc[list(methods)]
        colors = [METHOD_COLORS[name] for name in methods]
        rest = 1 - part.found - part.false
        ax.bar(x, part.found, .62, color=colors, edgecolor="white", lw=1.5)
        ax.bar(x, rest, .62, bottom=part.found, color=[to_rgba(color, .35) for color in colors], edgecolor="white", lw=1.5)
        ax.bar(x, part.false, .62, bottom=1 - part.false, color="white", edgecolor="black", hatch="////", lw=.8)
        for position, name in enumerate(methods):
            ax.text(position, 1.02, f"{counts.loc[(level, name)]:,.0f}", ha="center", fontsize=8.5)
            ax.text(position, 1 - part.false[name] / 2, f"{part.false[name]:.0%}", ha="center", va="center", fontsize=8.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1)) if part.false[name] > .06 else None
        ax.set_xticks(x, [label.replace(" + ", "\n+ ") for label in methods.values()], fontsize=8.5)
        ax.set_title(label, fontsize=10, pad=16)
        ax.set_xlabel("Method")
        tidy_axes(ax)
    axes[0].set_ylabel("Share of the reported units")
    axes[0].set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="dimgray", label="true, and a true gene was reported"),
               plt.Rectangle((0, 0), 1, 1, facecolor=to_rgba("dimgray", .35), label="true, but only other genes were reported"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch="////", label="false: no true gene in the unit")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 0))
    fig.suptitle(f"The same lists counted as genes and as species\n(planted signal, mean of {rows.dataset.nunique()} cohorts; on top: reported units)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_planted_tradeoff(experiment, rows, kinds, methods, q, title, filename):
    """E27 and E28: power against the counted FDR, both on linear axes, one panel per kind of planted signal.

    Args:
        experiment: The Experiment.
        rows: One row per cohort, kind and method, with fdr and power.
        kinds: Kind of planted signal -> display name.
        methods: Method name -> display name.
        q: Nominal level.
        title: Title of the figure.
        filename: Name of the figure.
    """
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.7 * len(kinds), 4.6))
    for ax, (kind, label) in zip(axes, kinds.items()):
        for method, marker in zip(methods, METHOD_MARKERS):
            part, color = rows[(rows.kind == kind) & (rows.method == method)], METHOD_COLORS[method]
            covariance_ellipse(ax, part.fdr, part.power, color, coverage=.5)
            ax.scatter(part.fdr, part.power, color=color, marker=marker, s=16, alpha=.6, lw=0)
            ax.scatter(part.fdr.median(), part.power.median(), color=color, marker=marker, s=90, edgecolor="black", zorder=5)
        ax.axvline(q, color="dimgray", ls="--", lw=1.2)
        ax.set_title(f"Planted scenario: {label}", fontsize=11)
        ax.set_xlabel("FDR")
        tidy_axes(ax, "both")
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Power")
    shared_range(axes)
    shared_range(axes, "x")
    method_legend(fig, methods, [Line2D([], [], color="dimgray", ls="--", lw=1.2, label=f"nominal level q = {q:.2f}")])
    fig.suptitle(f"{title}\n(small dots: {rows.dataset.nunique()} cohorts; large marker: median; ellipse: central half of a fitted normal)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_level_measures(experiment, rows, measures, levels, methods, title, filename, q=None, size=(1.9, 2.9)):
    """E29: one row of panels per measure, one column per discovery level, all methods side by side in every scenario.

    Args:
        experiment: The Experiment.
        rows: One row per level, scenario, method and cohort, with a column per measure. The scenarios keep the order of the rows.
        measures: Column -> name of the y axis.
        levels: Level name -> display name.
        methods: Method name -> display name.
        title: Title of the figure.
        filename: Name of the figure.
        q: Nominal level, drawn in the panels of the measures whose name contains FDR.
        size: Width per scenario and height per measure.
    """
    scenarios = {level: list(dict.fromkeys(rows[rows.level == level].scenario)) for level in levels}
    fig, axes = plt.subplots(len(measures), len(levels), figsize=(size[0] * sum(map(len, scenarios.values())) + 1, size[1] * len(measures)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[len(names) for names in scenarios.values()]))
    rng, offsets = np.random.default_rng(0), np.linspace(-.33, .33, len(methods))
    for row_axes, (column, label) in zip(axes, measures.items()):
        for ax, (level, level_label) in zip(row_axes, levels.items()):
            part = rows[rows.level == level]
            for k, (method, offset, marker) in enumerate(zip(methods, offsets, METHOD_MARKERS)):
                one = part[part.method == method]
                values = [one[one.scenario == name][column].dropna().to_numpy() for name in scenarios[level]]
                cohort_ranges(ax, values, np.arange(len(values)) + offset, [METHOD_COLORS[method]] * len(values), .02, rng, marker)
            if q is not None and "FDR" in label:
                ax.axhline(q, color="dimgray", ls="--", lw=1.1, zorder=1)
            for x in range(1, len(scenarios[level])):
                ax.axvline(x - .5, color="lightgray", lw=.8, zorder=0)
            ax.set_xticks(range(len(scenarios[level])), [name.replace(", ", "\n").replace(" species", "\nspecies").replace("Replicated ", "Replicated\n").replace("linked units", "linked\nunits") for name in scenarios[level]], fontsize=8.5)
            ax.set_xlim(-.5, len(scenarios[level]) - .5)
            tidy_axes(ax)
            if ax in axes[0]:
                ax.set_title(level_label, fontsize=11)
            if ax in axes[-1]:
                ax.set_xlabel("Scenario")
            if ax is not row_axes[0]:
                ax.tick_params(labelleft=False)
        row_axes[0].set_ylabel(label)
        shared_range(row_axes)
    n = rows.dataset.nunique()
    method_legend(fig, methods, [Line2D([], [], color="dimgray", ls="--", lw=1.1, label=f"nominal level q = {q:.2f}")] if q is not None else [])
    fig.suptitle(title + (f"\n(one cohort: {rows.dataset.iloc[0]})" if n == 1 else f"\n(small dots: {n} cohorts; large marker: median; bar: quartiles)"), fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_replicated_curves(experiment, rows, methods, title, filename):
    """E27, figure 4: power (solid) and unconfirmed share (dashed) among the k best genes, one panel per cohort.

    Every panel ends at the shortest list, so all methods always have the same number of genes.

    Args:
        experiment: The Experiment.
        rows: One row per cohort, method and k, with power and unconfirmed.
        methods: Method name -> display name.
        title: Title of the figure.
        filename: Name of the figure.
    """
    cohorts, dashes = rows.dataset.unique(), (0, (4, 1.5))
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.5 * len(cohorts), 4.3))
    for ax, cohort in zip(axes, cohorts):
        part = rows[rows.dataset == cohort]
        for method, marker, width in zip(methods, METHOD_MARKERS, (4.5, 3.2, 2.2, 2)):  # the first lines are wider, so that equal lines stay visible
            line, color = part[part.method == method], METHOD_COLORS[method]
            ax.plot(line.k, line.power, color=color, lw=width, alpha=.85)
            ax.plot(line.k, line.unconfirmed, color=color, lw=.6 * width, ls=dashes, alpha=.9)
            ax.scatter(line.k.iloc[-1], line.power.iloc[-1], color=color, marker=marker, s=70, edgecolor="black", zorder=8)
            ax.scatter(line.k.iloc[-1], line.unconfirmed.iloc[-1], facecolor="white", edgecolor=color, marker=marker, s=55, lw=1.8, zorder=8)
        ax.set_xscale("log")
        ax.set_title(f"{cohort}\nup to {part.k.max():,} genes", fontsize=10)
        ax.set_xlabel("Best genes found")
        tidy_axes(ax, "both")
        shared_range([ax], "x")  # every cohort has its own shortest list
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Share")
    shared_range(axes)
    method_legend(fig, methods, [Line2D([], [], color="black", lw=2.2, label=r"solid: power $= \dfrac{\mathrm{replicated\ genes\ found}}{\mathrm{all\ replicated\ genes}}$"),
                                 Line2D([], [], color="black", lw=1.6, ls=dashes, label=r"dashed: unconfirmed share $= 1 - \dfrac{\mathrm{replicated\ genes\ found}}{\mathrm{genes\ found}}$ (lower is better)")])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_replicated_panels(experiment, rows, methods, title, filename):
    """E28: power (top) and unconfirmed share (bottom) among the k best genes, one column per cohort. Every line ends at the end of its list.

    Args:
        experiment: The Experiment.
        rows: One row per cohort, method and k, with power and unconfirmed.
        methods: Method name -> display name.
        title: Title of the figure.
        filename: Name of the figure.
    """
    cohorts = rows.dataset.unique()
    fig, axes = plt.subplots(2, len(cohorts), figsize=(3.3 * len(cohorts), 7), squeeze=False)
    for column, cohort in zip(axes.T, cohorts):
        for ax, measure in zip(column, ("power", "unconfirmed")):
            for method, marker in zip(methods, METHOD_MARKERS):
                line, color = rows[(rows.dataset == cohort) & (rows.method == method)], METHOD_COLORS[method]
                if len(line):  # an empty list has no line
                    ax.plot(line.k, line[measure], color=color, lw=1.8, alpha=.85)
                    ax.scatter(line.k.iloc[-1], line[measure].iloc[-1], color=color, marker=marker, s=60, edgecolor="black", zorder=8)
            ax.set_xscale("log")
            tidy_axes(ax, "both")
            if ax not in axes[:, 0]:
                ax.tick_params(labelleft=False)
        column[0].set_title(cohort, fontsize=10)
        column[1].set_xlabel("Best genes found")
    for row, name in zip(axes, ("Power (higher is better)", "Unconfirmed share (lower is better)")):
        row[0].set_ylabel(name)
        shared_range(row)
        shared_range(row, "x")
    method_legend(fig, methods)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_real_against_shuffled(experiment, rows, levels, methods, betas, rsp, filename):
    """E27, figure 3: positives with real and with shuffled labels, RSP over the tolerated error, and RP - SP.

    Args:
        experiment: The Experiment.
        rows: Real labels at one q: RP, SP and discoveries per cohort, method and level.
        levels: Level name -> display name.
        methods: Method name -> display name.
        betas: Values of beta.
        rsp: Function (RP, SP, beta) -> RSP.
        filename: Name of the figure.
    """
    fig, axes = plt.subplots(3, len(levels), figsize=(max(3.7, .85 * len(methods)) * len(levels), 10.2), sharey="row")
    rng, x = np.random.default_rng(0), np.arange(len(methods))
    for column, (level, label) in zip(axes.T, levels.items()):
        part = rows[rows.level == level]
        for k, (method, marker) in enumerate(zip(methods, METHOD_MARKERS)):
            one, color = part[part.method == method], METHOD_COLORS[method]
            cohort_ranges(column[0], [one.RP.to_numpy()], [k - .17], [color], .06, rng, marker)
            cohort_ranges(column[0], [one.SP.to_numpy()], [k + .17], ["black"], .06, rng, marker)
            values = np.array([np.nanmedian(rsp(one.RP, one.SP, beta)) for beta in betas])
            column[1].plot(betas, values, color=color, lw=2, marker=marker, markevery=4, ms=6, mec="black", mew=.5)
            cohort_ranges(column[2], [one.discoveries.to_numpy()], [k], [color], .1, rng, marker)
        column[0].set_title(label, fontsize=10)
        column[1].set_xlabel("Tolerated error β")
        column[2].axhline(0, color="dimgray", ls="--", lw=1.3, zorder=1)
        for ax in column[[0, 2]]:
            ax.set_xticks(x, [name.replace(" + ", "\n+ ") for name in methods.values()], fontsize=8.5)
            ax.set_xlabel("Method")
            ax.set_yscale("symlog", linthresh=1)
            ax.set_xlim(-.6, len(methods) - .4)
        for ax in column:
            tidy_axes(ax)
    for ax, name in zip(axes[:, 0], ("Reported units (symlog scale)", "RSP(β), median over the cohorts", "Real minus shuffled positives\nRP − SP (symlog scale)")):
        ax.set_ylabel(name)
    method_legend(fig, methods, [Line2D([], [], color="black", marker="o", ls="", ms=8, label="black: shuffled labels, SP (coloured: real labels, RP)")])
    fig.suptitle(f"B. Real against shuffled labels, each tested alone\n(small dots: {rows.dataset.nunique()} cohorts; large marker: median; bar: quartiles)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_power_against_error(experiment, scenarios, levels, methods, q, filename):
    """E27, figure 5: power against error when the nominal q changes, one row per scenario and one column per level.

    Args:
        experiment: The Experiment.
        scenarios: Row title -> (rows with level, method, q, error, power and n_cohorts, x label, y label, axes on a log scale: "", "x" or "xy").
        levels: Level name -> display name.
        methods: Method name -> display name.
        q: The nominal level that gets the large marker.
        filename: Name of the figure.
    """
    fig, axes = plt.subplots(len(scenarios), len(levels), figsize=(3.6 * len(levels), 3.5 * len(scenarios)), squeeze=False)
    for row_axes, (title, (rows, xlabel, ylabel, log)) in zip(axes, scenarios.items()):
        for ax, (level, label) in zip(row_axes, levels.items()):
            one = rows[rows.level == level]
            for method, marker in zip(methods, METHOD_MARKERS):
                part = one[one.method == method].sort_values("q").set_index("q")
                part = part.assign(error=part.error.where(part.error > 0)) if "x" in log else part  # no place for an error of 0 on a log axis
                ax.plot(part.error, part.power, color=METHOD_COLORS[method], lw=2, marker=marker, ms=4, zorder=2)
                ax.scatter(part.error[q], part.power[q], s=85, color=METHOD_COLORS[method], marker=marker, edgecolor="black", lw=.9, zorder=3)
            if "FDR" in xlabel:
                ax.axvline(q, color="dimgray", ls="--", lw=1.3, zorder=1)
            ax.set_title(f"{title[0]}. {label}\n{one.n_cohorts.max()} cohorts", fontsize=10)
            ax.set_xlabel(xlabel)
            if "x" in log:
                ax.set_xscale("log")
            if "y" in log:
                ax.set_yscale("log")
            tidy_axes(ax, "both")
        shared_range(row_axes, "x")
        shared_range(row_axes, "y")
        row_axes[0].set_ylabel(f"{title}\n{ylabel} , q from {rows.q.min():g}".replace(" ,", ","))
    method_legend(fig, methods, [Line2D([], [], color="dimgray", ls="--", lw=1.3, label=f"FDR = {q:.2f}")])
    fig.suptitle(f"Power against error when the nominal q grows to 0.50\n(large marker: q = {q:.2f}; up and left is better)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)


def plot_redundancy_curves(experiment, redundancy, lists, levels, methods, reference, top_k, filename):
    """E27, figure 6: correlation inside the Top-K items against K, and the genes per reported unit over the whole list.

    Args:
        experiment: The Experiment.
        redundancy: Rows per cohort, method (and the reference), level and K: mean_abs and nnr_abs.
        lists: Rows per cohort, method and level with genes_per_unit.
        levels: Level with a Top-K -> display name.
        methods: Method name -> display name.
        reference: Name of the reference line in the method column.
        top_k: Level -> K of the summary table (thin line).
        filename: Name of the figure.
    """
    fig, axes = plt.subplots(2, len(levels) + 1, figsize=(3.8 * (len(levels) + 1), 7.4))
    for row_axes, (metric, name) in zip(axes, (("mean_abs", "Mean |ρ| over all pairs"), ("nnr_abs", "Mean |ρ| with the nearest neighbour"))):
        for ax, (level, label) in zip(row_axes, levels.items()):
            wide = redundancy[redundancy.level == level].pivot(index=["K", "dataset"], columns="method", values=metric).dropna()
            means, n_cohorts = wide.groupby("K").mean(), wide.groupby("K").size()
            for method, marker in zip(methods, METHOD_MARKERS):
                ax.plot(means.index, means[method], color=METHOD_COLORS[method], marker=marker, lw=2, ms=6, mec="black", mew=.5)
            ax.plot(means.index, means[reference], color="black", ls=":", lw=1.8)
            ax.axvline(top_k[level], color="lightgray", lw=1, zorder=0)
            ax.set_xscale("log")
            ax.set_xticks(means.index, [f"{K}\n({n})" for K, n in n_cohorts.items()], fontsize=8)
            ax.minorticks_off()
            ax.set(xlabel="K best items (number of cohorts)", ylabel=name if ax is row_axes[0] else "")
            ax.set_title(label, fontsize=10)
            tidy_axes(ax)
        shared_range(row_axes[:len(levels)])
    rng = np.random.default_rng(0)
    ax, part = axes[0, -1], lists[lists.level == "species"]
    for k, (method, marker) in enumerate(zip(methods, METHOD_MARKERS)):
        cohort_ranges(ax, [part[part.method == method].genes_per_unit.dropna().to_numpy()], [k], [METHOD_COLORS[method]], .1, rng, marker)
    ax.set_xticks(range(len(methods)), [label.replace(" + ", "\n+ ") for label in methods.values()], fontsize=8.5)
    ax.set(xlabel="Method", ylabel="Reported genes per species", yscale="log")
    ax.set_title("Whole list", fontsize=10)
    tidy_axes(ax)
    axes[1, -1].set_visible(False)
    method_legend(fig, methods, [Line2D([], [], color="black", ls=":", lw=1.8, label="best genes with shuffled labels")])
    fig.suptitle("Redundancy of the lists with the real labels\n(left: mean over the cohorts in which every method has K items; right: one dot per cohort)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, experiment, filename)
