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
    """Redundancy of the Top-K ranked features against K, per dataset.

    Args:
        experiment: The Experiment.
        topk: topk_redundancy table.
        colors: Method name -> color.
    """
    fig, axes = dataset_panels(experiment)
    for ax, dataset in zip(axes, experiment.datasets):
        topk_redundancy_panel(ax, topk, dataset, colors, experiment.coarse_k)
    save(fig, experiment, colors, f"redundancy_nnr_k_{k_tag(experiment.coarse_k)}.png",
         "Nearest-neighbour redundancy of the Top-K ranked features (full data; dotted line: chance)")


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
        ("redundancy_nnr_overview.png", "redundancy", REDUNDANCY_LABEL,
         "Nearest-neighbour redundancy of the discovered features (full data; sampled above 10,000; "
         "black tick: chance)"),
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
            if column == "redundancy":
                chance_ticks(ax, discoveries, dataset, colors)
        save(fig, experiment, colors, filename, title)


def chance_ticks(ax, discoveries, dataset, colors):
    """Mark each method's chance-level NNR as a black tick on its bar.

    Args:
        ax: Axes with the method bars.
        discoveries: discoveries table.
        dataset: Dataset drawn.
        colors: Method name -> color (bar order).
    """
    part = discoveries[discoveries.dataset.eq(dataset)].set_index("method")
    chance = [part.loc[name, "redundancy_chance"] if name in part.index else np.nan for name in colors]
    ax.scatter(range(len(chance)), chance, marker="_", s=200, color="black", zorder=3)
    ax.set_ylim(0, 1)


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
    plot_coherence(experiment, partitions, datasets, colors, "genus_purity",
                   "Genus purity: share of members in one-genus clusters")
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
    """Scores over all datasets: the trade-off per dataset, compression, genus purity and GO lift (mean ± SE).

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
    save_clustering(fig, experiment, colors, level_handles(levels), "clustering_summary.png",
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


PIPELINE_PANELS = (("auroc_cv_mean", "Mean fold AUROC, Top-10"),
                   ("discovery_fraction", "Discoveries / tested clusters (BY 0.10)"),
                   ("null_any_discovery_rate", "Share of label shuffles with ≥ 1 discovery"),
                   ("redundancy_reduction", "Redundancy reduction (full data, medoid)"),
                   ("fidelity", "Fidelity (full data, medoid)"))


def pipeline_table(experiment, stage1_tables):
    """Per cohort and method: AUROC at K = 10, discoveries, shuffle statistics, and stage 1 RR and fidelity.

    Args:
        experiment: The Experiment whose tables are read.
        stage1_tables: Earlier folders of stage 1 metrics (E6: procedures without rules), besides the experiment's.

    Returns:
        DataFrame, one row per dataset and method.
    """
    summary = pd.read_csv(experiment.tables / "prediction_summary.csv")
    auroc = summary.loc[summary.requested_k.eq(10), ["dataset", "method", "auroc_cv_mean"]]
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


def plot_pipeline_summary(experiment, stage1_tables, pairs=None, pairs_title="Rule minus fixed 0.5 (same procedure)"):
    """E9 figures: per-method summaries over cohorts, and per-cohort AUROC differences; writes pipeline_summary.csv.

    Args:
        experiment: The Experiment whose tables are read.
        stage1_tables: Earlier folders of stage 1 metrics (E6: procedures without rules).
        pairs: (method, reference) pairs of the left difference panel; default each rule against fixed 0.5.
        pairs_title: Title of that panel.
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

    # Per-cohort AUROC differences: each rule against fixed 0.5, each procedure against Identity
    wide = table.pivot(index="dataset", columns="method", values="auroc_cv_mean")
    rule_pairs = pairs or [(name, name.partition(", ")[0] + ", fixed 0.5") for name in names
                           if ", " in name and family(name) in RULE_SHADES and not name.endswith("fixed 0.5")]
    identity_pairs = [(name, "Identity") for name in names if name != "Identity"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=dict(width_ratios=(len(rule_pairs) + 1,
                                                                                    len(identity_pairs) + 1)))
    for ax, pairs, title in ((axes[0], rule_pairs, pairs_title), (axes[1], identity_pairs, "Method minus Identity")):
        pairs = [(name, reference) for name, reference in pairs if name in wide and reference in wide]
        for position, (name, reference) in enumerate(pairs):
            difference = (wide[name] - wide[reference]).dropna()
            ax.scatter(position + jitter.uniform(-.2, .2, len(difference)), difference, color=colors[name], s=15)
            ax.hlines(difference.median(), position - .3, position + .3, color="black")
        ax.axhline(0, color="gray", linewidth=.8)
        ax.set(title=title, ylabel="Difference in mean fold AUROC at K = 10 (per cohort)",
               xticks=range(len(pairs)))
        ax.set_xticklabels([name for name, _ in pairs], rotation=90, fontsize=8)
        ax.grid(axis="y", alpha=.2)
    save(fig, experiment, colors, "pipeline_auroc_differences.png",
         "Per-cohort AUROC differences at K = 10 (dots: cohorts, black line: median)")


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
