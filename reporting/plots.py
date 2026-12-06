"""Figures drawn from saved experiment tables only (never fits a method)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

from evaluation.selection import held_out_k_auroc

PALETTE = {"Bacteria-collapsed": "tab:orange", "Gene-collapsed": "tab:green", "Bernoulli-join": "tab:blue"}


# One hue per family of procedures with rules or variants (family: the first word of the name)
RULE_SHADES = {"Ward": "Purples", "PC1": "Reds", "PC1-corr": "Reds"}
OTHER_COLORS = ("tab:gray", "tab:orange", "tab:green", "tab:brown", "tab:cyan", "tab:olive", "tab:pink")


def method_colors(experiment):
    """Color of each method: fixed for the E3 baselines, shades of one hue for the rules of one procedure
    ("<procedure>, <rule>"), distinct colors for the others.

    Args:
        experiment: The Experiment.

    Returns:
        Dict method name -> color, in method order.
    """
    colors = {}
    for method in experiment.methods:
        if method.name in PALETTE:
            colors[method.name] = PALETTE[method.name]
        elif family(method.name) in RULE_SHADES and ", " in method.name:
            hue = RULE_SHADES[family(method.name)]
            shade = sum(", " in name and RULE_SHADES.get(family(name)) == hue for name in colors)
            colors[method.name] = plt.get_cmap(hue)(.4 + .18 * shade)
        else:
            colors[method.name] = OTHER_COLORS[sum(color in OTHER_COLORS for color in colors.values())
                                               % len(OTHER_COLORS)]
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
                values = values_of(metric)
                boxes = ax.boxplot(values, positions=range(len(methods)), widths=.55, showfliers=False,
                                   patch_artist=True, medianprops=dict(color="black"))
                for patch, color in zip(boxes["boxes"], colors.values()):
                    patch.set(facecolor=to_rgba(color, .25), edgecolor=color)
                for x, (points, color) in enumerate(zip(values, colors.values())):
                    ax.scatter(x + rng.uniform(-.15, .15, len(points)), points, s=10, color=color, zorder=3)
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
