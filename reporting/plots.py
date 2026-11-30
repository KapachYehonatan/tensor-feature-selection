"""Figures drawn from saved experiment tables only (never fits a method)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

PALETTE = {"Bacteria-collapsed": "tab:orange", "Gene-collapsed": "tab:green", "Bernoulli-join": "tab:blue"}


def method_colors(experiment):
    """Color of each method: fixed for the baselines, tab10 for the others.

    Args:
        experiment: The Experiment.

    Returns:
        Dict method name -> color, in method order.
    """
    return {m.name: PALETTE.get(m.name, plt.get_cmap("tab10")(i % 10)) for i, m in enumerate(experiment.methods)}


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
    ax.set_xticklabels(names, fontsize=8)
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
    """Draw the comparison figures: AUROC, redundancy, discoveries and shuffle p-values.

    Args:
        experiment: The Experiment whose tables are read.
    """
    colors = method_colors(experiment)
    plot_auc(experiment, pd.read_csv(experiment.tables / "prediction_summary.csv"), colors)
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


def plot_topk_redundancy(experiment, topk, colors):
    """Redundancy of the Top-K ranked features against K, per dataset.

    Args:
        experiment: The Experiment.
        topk: topk_redundancy table.
        colors: Method name -> color.
    """
    fig, axes = dataset_panels(experiment)
    for ax, dataset in zip(axes, experiment.datasets):
        k_curves(ax, topk, dataset, colors, experiment.coarse_k, "redundancy")
        ax.set(ylabel="Mean pairwise |correlation|", ylim=(0, 1.01))
    save(fig, experiment, colors, f"average_pairwise_absolute_correlation_k_{k_tag(experiment.coarse_k)}.png",
         "Redundancy of the Top-K ranked features (full data)")


def plot_discoveries(experiment, discoveries, colors):
    """Bar figures per dataset: redundancy of the discoveries, shuffle p-value and discovery fraction.

    Args:
        experiment: The Experiment.
        discoveries: discoveries table.
        colors: Method name -> color.
    """
    discoveries = discoveries.assign(neg_log10_p=-np.log10(discoveries.shuffle_p_value),
                                     discovery_fraction=discoveries.real_discoveries / discoveries.tested_features)
    bar_figures = [
        ("average_pairwise_absolute_correlation_overview.png", "redundancy", "Mean pairwise |correlation|",
         "Redundancy of the discovered features (full data)"),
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
        k_curves(row[2], topk, dataset, colors, experiment.coarse_k, "redundancy")
        row[2].set(ylabel="Mean pairwise |correlation|", ylim=(0, 1.01))
    save(fig, experiment, colors, "join_correlation_filter_pilot.png",
         f"Join correlation filtering: CV AUROC (mean ± SD over {experiment.n_folds} folds) and Top-K redundancy")


LEVEL_MARKERS = ("o", "s", "^")  # level 0 (coarsest) to 2 (finest)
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


def plot_clustering(experiment):
    """Draw the stage 1 exploration figures from the clustering_metrics tables.

    Args:
        experiment: The Experiment whose tables are read.
    """
    metrics = pd.concat([pd.read_csv(path) for path in sorted(experiment.tables.glob("clustering_metrics_*.csv"))])
    metrics["partition"] = metrics.procedure + " L" + metrics.level.astype(str)
    colors = {name: plt.get_cmap("tab10")(i % 10) for i, name in enumerate(dict.fromkeys(metrics.procedure))}
    datasets = list(dict.fromkeys(metrics.dataset))
    # One aggregation for the trade-off; Identity has only the mean, which equals the medoid for singletons
    tradeoff = metrics[metrics.aggregation.eq(TRADEOFF_AGGREGATION) | metrics.procedure.eq("Identity")]
    partitions = metrics.drop_duplicates(["dataset", "partition"])
    plot_tradeoff(experiment, tradeoff, datasets, colors)
    plot_coherence(experiment, partitions, datasets, colors, "genus_purity",
                   "Genus purity: share of members in one-genus clusters")
    plot_coherence(experiment, partitions, datasets, colors, "go_lift", "GO lift: GO coherence / random feature pairs")
    plot_summary(experiment, tradeoff, partitions, colors)


def level_handles():
    """Legend handles for the level markers and the redundancy reduction reference lines."""
    handles = [Line2D([], [], color="gray", marker=marker, linestyle="", label=f"Level {level}")
               for level, marker in enumerate(LEVEL_MARKERS)]
    handles.append(Line2D([], [], color="gray", linestyle="--", label="RR 0: no reduction (raw features)"))
    handles.append(Line2D([], [], color="gray", linestyle=":", label="RR 1: cluster features at chance level"))
    return handles


def plot_tradeoff(experiment, metrics, datasets, colors):
    """Redundancy reduction against fidelity of every partition, per dataset (one aggregation).

    Args:
        experiment: The Experiment.
        metrics: Clustering metrics, one row per partition (TRADEOFF_AGGREGATION).
        datasets: Datasets to draw.
        colors: Procedure name -> color.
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
    save_clustering(fig, experiment, colors, level_handles(), "clustering_tradeoff.png",
                    f"Stage 1 trade-off ({TRADEOFF_AGGREGATION} aggregation); color = procedure, "
                    "marker = level, size = clusters / features")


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


def plot_summary(experiment, tradeoff, partitions, colors):
    """Scores over all datasets: the trade-off per dataset, compression, genus purity and GO lift (mean ± SE).

    Args:
        experiment: The Experiment.
        tradeoff: One row per dataset and partition, TRADEOFF_AGGREGATION.
        partitions: One row per dataset and partition (partition-level metrics).
        colors: Procedure name -> color.
    """
    n_datasets = partitions.dataset.nunique()
    procedure = partitions.drop_duplicates("partition").set_index("partition").procedure
    level = partitions.drop_duplicates("partition").set_index("partition").level
    fig, axes = plt.subplots(1, 4, figsize=(30, 9), gridspec_kw=dict(width_ratios=(3, 1, 1, 1)))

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
    bars = [("compression", "Compression: clusters / features (log scale)", None),
            ("genus_purity", "Genus purity", None), ("go_lift", "GO lift", 1)]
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
    save_clustering(fig, experiment, colors, level_handles(), "clustering_summary.png",
                    f"Stage 1 scores over {n_datasets} datasets (bars: mean ± SE; missing bar: not defined)")


def plot_coherence(experiment, partitions, datasets, colors, column, ylabel):
    """One coherence metric (genus purity or GO lift) of every partition, one panel per dataset.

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


RULE_COLORS = {"Fixed 0.5": "tab:blue", "z-scale": "tab:orange", "Fitted-fixed 0.05": "tab:green",
               "Fitted-fixed 0.01": "tab:olive", "Adaptive 0.05": "tab:red", "Adaptive 0.01": "tab:purple"}


def plot_threshold_choice(experiment):
    """E8 figures: RR and fidelity against r per cohort with each rule's choice, and the RR peak against n.

    Args:
        experiment: The Experiment whose tables (clustering metrics and rule_choice) are read.
    """
    metrics = pd.concat([pd.read_csv(path) for path in sorted(experiment.tables.glob("clustering_metrics_*.csv"))])
    rules = pd.read_csv(experiment.tables / "rule_choice.csv")
    datasets = list(dict.fromkeys(metrics.dataset))
    curves = [Line2D([], [], color="black", label="RR on the grid"),
              Line2D([], [], color="gray", linestyle="--", label="Fidelity on the grid")]

    # Per cohort: the grid curves, each rule at its r (adaptive at the r with the same fidelity)
    fig, axes = dataset_grid(len(datasets), 6, 4.5)
    for ax, dataset in zip(axes, datasets):
        grid = metrics[metrics.dataset.eq(dataset) & metrics.procedure.eq("Grid")].sort_values("r")
        ax.plot(grid.r, grid.redundancy_reduction, color="black")
        ax.plot(grid.r, grid.fidelity, color="gray", linestyle="--")
        for row in rules[rules.dataset.eq(dataset)].itertuples():
            ax.scatter(row.r_equivalent, row.redundancy_reduction, color=RULE_COLORS[row.rule], s=40, zorder=3)
        n = rules.loc[rules.dataset.eq(dataset), "n"].iloc[0]
        ax.set(title=f"{dataset} (n = {n})", xlabel="Merge level r (|rho| at which two single features merge)",
               ylabel="RR (solid) and fidelity (dashed)")
        ax.grid(alpha=.2)
    save_clustering(fig, experiment, RULE_COLORS, curves, "rr_vs_r.png",
                    "Ward ρ² - bacteria: redundancy reduction and fidelity against r (medoid); dots = rules")

    # RR peak against n, with c / sqrt(n - 1) for the median c over all cohorts
    peaks = rules.drop_duplicates("dataset")
    c = np.median(peaks.r_peak * np.sqrt(peaks.n - 1))
    n_values = np.linspace(peaks.n.min(), peaks.n.max(), 200)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(peaks.n, peaks.r_peak, color="black")
    ax.vlines(peaks.n, peaks.near_peak_low, peaks.near_peak_high, color="gray", alpha=.5)
    ax.plot(n_values, c / np.sqrt(n_values - 1), color="tab:orange")
    ax.set(xlabel="Samples n", ylabel="r at the RR peak (bar: levels within 0.01 of the peak RR)",
           title=f"RR peak against cohort size; curve = {c:.2f} / sqrt(n - 1)")
    ax.grid(alpha=.2)
    experiment.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(experiment.figures / "peak_vs_n.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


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
