# Robust feature selection in ultra-high-dimensional sparse data

Feature selection and multiple testing for sparse, strongly dependent features with a
tensor structure. The current data are microbiome gene abundances: every feature is a
(bacterium, gene) cell of a tensor, with a binary target (disease vs control, 16 cohorts).
Methods should generalize beyond these datasets.

## The pipeline: four stages

| Stage | Question | Code | Current options |
|---|---|---|---|
| 0. Preprocessing | Which features are observed often enough? | `methods/preprocessing.py` | prevalence filter |
| 1. Clustering | How do we reduce the dimension, and how is a cluster turned into one feature? | `methods/clustering/` | partitions: `Identity`, `AxisCollapse`, `BernoulliJoin`, `BacteriumJoin`, `SignedBacteriumJoin` (E18), `BlockCoClustering`, `SquaredWard`, `AverageLinkage`, `SignedAverageLinkage` (default, r = 0.7, E16), `LatentComponentJoin`, `RandomControl`; aggregations: `mean` (default, E14), `detected_fraction`, `medoid` |
| 2. Selection | In what order, and which features, do we select? | `methods/selection.py` | `flat`, `correlation_filter`; orderings for nested CV (E18): `pooled_t_order`, `mrmr_order` (max or mean redundancy), `l1_entry_order` |
| 3. Test | What is the evidence of association with the target? | `methods/statistical_tests.py` | `mann_whitney` (p), `bins_evalue` (e) |
| 4. MMC | Which features are discoveries under multiple testing? | `methods/correction.py` | `by`, `ebh` |

Stage 1 clusterings return nested partitions (features × levels, coarse to fine) and may
use a `FeatureContext`: the (bacterium, gene) axes, the taxonomy and a cached φ graph.
Annotations come from `datasets/annotations.py`: the taxonomy from the MetaPhlAn database
and GO terms from the direct HUMAnN UniRef90 map, propagated to their ancestors with the GO ontology
(`cache/annotations/go-basic.obo`, release 2026-07-26; download it with
`curl -L -o cache/annotations/go-basic.obo https://current.geneontology.org/ontology/go-basic.obo`). All stage 1
fitting is label-free. `experiments/clustering_exploration.py` scores every procedure
and aggregation (E5); methods and metrics are defined in `docs/stages/1_clustering.md`.

A method picks one option per stage (`methods/method.py`), and optionally an
aggregation and a level:

```python
Method("Bernoulli-join", BernoulliJoin(), mann_whitney, partial(by, alpha=.10))
Method("Join + filter 0.8", BernoulliJoin(), mann_whitney, partial(by, alpha=.10),
       selection=partial(correlation_filter, threshold=.8))
```

Data passed between stages:
- **Dataset** (`datasets/loading.py`): `X` samples × features (sparse, raw values), `y`,
  and `feature_axes` (features × 2: the bacterium and gene index of every feature).
- **Stage 1**: `clustering.fit(X_train, feature_axes) -> labels, info`, then
  `represent(X, labels, train) -> Z, ids`: cluster means for all samples, keeping columns
  that vary in training.
- **Stage 3**: `test(Z_train)` prepares once and returns `f(Y) -> evidence` (batch × columns),
  reused for every label shuffle.
- **Stages 2 + 4**: `selection(Z_train, order, evidence, correct, rank_limit) -> ranking, discoveries`,
  where `correct(evidence) -> mask` is the stage 4 correction over the full family.

## Evaluation per stage (`evaluation/`)

| Stage | Module | Metrics |
|---|---|---|
| 1. Clustering | `clustering.py` | compression; redundancy reduction (share of the raw features' excess λ − 1 removed, where λ = mean (n − 1)ρ² over pairs, 1 = chance); fidelity (mean ρ² of every feature with its cluster feature, singletons included); GO lift (mean simGIC of a feature to its cluster-mates over propagated BP + MF terms, against random feature pairs) with its GO coverage |
| 2. Selection | `selection.py` | CV Top-K AUROC (fold mean ± SD; pooled out-of-fold AUROC, precision, recall and F1 stay in the tables but are not reported); the same with K chosen for each fold on the other folds (one number per method and cohort); nearest-neighbour redundancy (NNR) of the Top-K: the mean over the chosen features of the largest Spearman ρ² with another chosen feature (0 = none related, 1 = every one has a duplicate), with its chance level (the same statistic after shuffling each column's samples independently) |
| 3. Test | `correction.py` | held-out replication (E18): BY discoveries on the outer training rows, their one-sided held-out Mann-Whitney p-values on the outer test rows, and per cohort $\hat\pi_1 = 1 - \hat\pi_0$ (Storey) of the pooled p-values, a lower bound on the share that replicates (`docs/stages/3_test.md`) |
| 4. MMC | `correction.py` | discoveries; their NNR and its chance level (above 10,000 discoveries, the mean over 10,000 random ones, each against all); shuffle p-value; global-null rate of ≥ 1 discovery |

No metric yet measures FDR or power: that needs data with a known truth (see `docs/research_log.md`).

## Project structure

```
datasets/      loading.py, catalog.py; acquisition/ (one-off cohort download and export)
methods/       the four stages (see above) and method.py
evaluation/    one module per evaluated stage
experiments/   runner.py, cache.py, run_limited.py and one short file per experiment
reporting/     plots.py: figures from saved tables only; METHOD_COLORS: one fixed colour per method
scripts/       one-off utilities (extract_old_partitions.py)
tests/         one test file per stage, plus datasets and an end-to-end toy run
outputs/       <stage>/<step>/{tables,figures,logs}, <stage>/looks/<date>_<topic> (git-ignored; FOLDERS in runner.py)
               archive/pre_refactor_2026-11/: results of E3 and E4 before the refactor
cache/         inputs/ (exported cohorts), clustering/, graphs/ and shuffles/ (git-ignored)
```

## Running

```bash
.venv/bin/python -m experiments.main_comparison --plot-only      # redraw figures from tables
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover tests
setsid nohup .venv/bin/python -m experiments.run_limited experiments.main_comparison > /dev/null 2>&1 < /dev/null &
```

`run_limited` runs the experiment in a systemd scope with `MemoryMax=200G` and no swap,
and logs to `outputs/<stage>/<step>/logs/`. Every step uses `Experiment.workers` threads
(default 24, or `--workers N`); datasets run one after the other.

**Parallel runs.** With `--processes N` (main_comparison style experiments, and
`experiments.pipeline_comparison`, E9), `experiments/parallel.py` runs the same work as independent
tasks in fresh processes: stage 1 fits per (dataset, scope, clustering), shuffle counts per
(dataset, method group), then evaluation per (dataset, scope). A task starts only while the
reserved peak memory fits in 180 GB, and the tables equal the serial run's. Always launch it
through `run_limited`: the 200 GB scope is the hard limit if an estimate is too low.

```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.pipeline_comparison --processes 24 > /dev/null 2>&1 < /dev/null &
```
`experiments.merge_criterion` (E11) runs only its four size-consistent variants the same way, then copies
the E9 rows of the methods it compares against into its tables and writes `decision.csv`:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.merge_criterion --processes 24 > /dev/null 2>&1 < /dev/null &
```
`experiments.average_linkage` (E11b) runs average linkage at r = 0.7 the same way, copies the E9 baselines, and
adds `decision.csv` and the full-data trade-off curves (`tradeoff_curves.csv`):
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.average_linkage --processes 24 > /dev/null 2>&1 < /dev/null &
```
`experiments.method_shortlist` (E12) copies the six shortlisted methods' rows of the E11b tables and redraws the
figures, with no fitting (`.venv/bin/python -m experiments.method_shortlist`). Its prediction summary is the CV
AUROC with K ∈ {2, 5, 10, 20, 50, 100} chosen for each fold on the other folds (`evaluation/selection.py:
held_out_k_auroc`).

`experiments.nested_pipelines` (E18) runs nested CV (5 repeats × 5 outer folds, 10 inner folds) for five feature
sets and six pipelines with one kernel L2 logistic model (`docs/stages/2_selection.md`), plus the held-out
replication of BY discoveries (`docs/stages/3_test.md`). Finished folds are kept in `tables/parts/`, so a stopped run
resumes. `--member-check` fits (or loads) the signed Bernoulli-join partitions and checks them with E16's rule; run it
first, 6 at once (a fit is single-threaded but needs up to about 30 GB), then the folds, 12 at once with 4 threads
each. `--plot-only` redraws from the saved tables:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.nested_pipelines --cpus 48 --member-check --processes 6 --workers 8 > /dev/null 2>&1 < /dev/null &
```
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.nested_pipelines --cpus 48 > /dev/null 2>&1 < /dev/null &
```

`experiments.heldout_top_k` (E19, descriptive) reuses E18's outer folds and cached partitions. For each feature set
it ranks the columns on the training rows by three metrics (AUROC deviation, Pearson correlation, balanced
information centred on its exact permutation mean). It then scores each Top-K with the same metric on the test rows
(`docs/stages/2_selection.md`, "Held-out Top-K metrics"), for the real labels and one permutation (the null check).
It runs 12 folds at once with 4 threads each, about 40 min, and finished folds are kept in `tables/parts/`. Then it
runs an all-samples pass (no CV: partition, Top-K and metric on all samples, as in E15), 4 cohorts at once
(`--fit-processes`; a partition fitted on all samples can need tens of GB), kept in `tables/all_samples_parts/`.
`--pilot` writes to `pilot/` and `--plot-only` redraws:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.heldout_top_k --cpus 48 > /dev/null 2>&1 < /dev/null &
```

`experiments.discovery_redundancy` (E22, descriptive) measures the redundancy of the discoveries against shuffled labels and
writes one figure, `discovery_redundancy.png`. Finished cohorts are kept in `tables/parts/`; `--pilot` writes to `pilot/` and `--plot-only` redraws:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.discovery_redundancy --cpus 48 > /dev/null 2>&1 < /dev/null &
```

`experiments.cohort_power` (E24; E23 is the same with AdaFilter's list of true genes) compares the power of BH and TreeBH across cohorts of one disease (`POWER_COHORTS` in `datasets/catalog.py`): each cohort is left out in turn and
scored against the genes that replicate in the others. Tables: `final_results.csv` (verdicts), `decisions.csv` (every sensitivity check), `scores.csv` (per cohort):
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.cohort_power --cpus 48 --processes 3 > /dev/null 2>&1 < /dev/null &
```

`experiments.power_by_unit` (E24 extension, about 1 minute, needs E24's tables) scores the same discoveries as gene families, protein domains and species.

`experiments.level_errors` (E25, needs E24's cache) counts the error of 11 methods as genes, correlation units and species on two designs with known truth, for the five cohorts of goal 1 (`docs/problem_definition.md`).
`experiments.reference_units` fits the units once per reference cohort, `experiments.level_definitions` runs the toy checks of the definitions. One process per cohort, then the tables and the figure:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.reference_units --cpus 8 --processes 8 > /dev/null 2>&1 < /dev/null &
setsid nohup .venv/bin/python -m experiments.run_limited experiments.level_errors --cpus 9 --datasets JoS_2022 --processes 9 > /dev/null 2>&1 < /dev/null &
.venv/bin/python -m experiments.level_errors --summarize
```

`experiments.level_methods` (E26, needs E24's cache) scores the baselines and new methods on the same two designs, with a second, stronger planted signal and 200 lists per cohort and cell; brief: `docs/goal_signal_level_error.md`.
The planted lists are built once (`cache/planted_lists/`, `--build`), then checked (`--checks`) and scored (`--run <name> --methods ...`). The new methods also need the loadings of the genes on their species (`--factors`, `cache/species_factors/`).
`experiments.level_summary` writes the tables, applies the decision rule and draws the two figures; `scripts.check_planted_null` checks the null distributions of the new methods:
```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.level_methods --cpus 48 --build --datasets JoS_2022 --processes 45 > /dev/null 2>&1 < /dev/null &
.venv/bin/python -m experiments.level_methods --checks --datasets JoS_2022
setsid nohup .venv/bin/python -m experiments.run_limited experiments.level_methods --cpus 48 --run baselines --datasets JoS_2022 --processes 45 > /dev/null 2>&1 < /dev/null &
.venv/bin/python -m experiments.level_summary development
```

`experiments.full_comparison` (E27, needs E24's and E26's caches) compares BH, the 10% filter, TreeBH and TreeBH + SAL in three scenarios (planted signal, real against shuffled labels, leave one cohort out), counted as genes, genomic windows, protein domains and species.
Every step reads only the files of the step before, so a later change restarts at the step it touches; finished files are skipped, so a stopped run can be started again with the same command:

| Step | Command | Saved in |
|---|---|---|
| 1, 2 | `experiments.full_comparison_data --p-values --plant` | `cache/label_p/`, `cache/planted_lists/` |
| 3 to 6 | `experiments.full_comparison --step maps lists scores redundancy` | `cache/level_maps/`, `cache/gene_lists/`, `outputs/3_test/E27_full_comparison/tables/parts/` |
| tables, figures | `experiments.full_comparison_summary` | `outputs/3_test/E27_full_comparison/` |

```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.full_comparison_data --cpus 24 --processes 24 --p-values --plant --datasets JoS_2022 > /dev/null 2>&1 < /dev/null &
setsid nohup .venv/bin/python -m experiments.run_limited experiments.full_comparison --cpus 48 --processes 46 --step maps lists scores redundancy --datasets JoS_2022 > /dev/null 2>&1 < /dev/null &
.venv/bin/python -m scripts.check_full_comparison --datasets JoS_2022
.venv/bin/python -m experiments.full_comparison_summary
```

`experiments.pathway_comparison` (E28, needs E24's caches and E27's p-values and maps) repeats the comparison on overlapping groups, MetaCyc pathway → SAL cluster → gene, with Focused BH and DAGGER.
Its steps are `maps plant lists scores` (`cache/pathways/`, `cache/pathway_planted/`, `cache/pathway_lists/`, `outputs/3_test/E28_pathway_comparison/tables/parts/`); finished files are skipped. The full run took 8 h 19 min on 48 cores.

```bash
setsid nohup .venv/bin/python -m experiments.run_limited experiments.pathway_comparison --cpus 48 --processes 48 > /dev/null 2>&1 < /dev/null &
.venv/bin/python -m experiments.pathway_comparison_summary
```

An experiment writes all its tables after each dataset:
`clustering.csv`, `predictions.csv.gz`, `prediction_summary.csv`, `topk_redundancy.csv` and
`discoveries.csv`.

**Cache.** Only the expensive results are cached: join labels
(`cache/clustering/<dataset>/<scope>/`), the exact φ graphs at 0.7
(`cache/graphs/<dataset>/<scope>/`) and shuffled discovery counts
(`cache/shuffles/<dataset>/full/`). Each folder is keyed by a hash of its settings
(`settings.json`), the training rows and the prevalence settings, **not by code**:
delete the matching folder after changing a method's code. The pre-refactor stage cache
(`cache/stages/`, 972 GB) is no longer read by the pipeline.

## Scientific protocol

- **Values.** Supplied raw relative abundances are used unchanged: no normalization, log
  or square root.
- **Prevalence.** Keep features detected in at least `max(5, ceil(.05 n))` training samples.
- **Clustering means.** Cluster membership and means come from the training rows; columns
  constant in training are dropped after aggregation.
- **Prediction (CV).** Seed-42 stratified 5-fold CV; K = 1–10 and {10, 20, 50, 75} (E9: K = 1–10 and 20, 30, …, 100). The
  Top-K of the training ranking has no significance cutoff. Scaled, class-balanced L2
  logistic regression (C = 1), fitted on training rows only.
- **Discoveries (full data).** Fitted on all samples and never used in CV prediction.
  MW + BY at 0.10 over the eligible clusters. Bins e-value + e-BH at 0.10 over the full
  supplied raw-pair catalog, with filtered pairs counted as zero evidence.
- **Correlation filter.** Greedy |Pearson r| filter in evidence order; discoveries use
  masked-p BY over the full family, prediction uses the filtered ranking.
- **Shuffle test.** 999 class-preserving label shuffles, the same for every method of a
  dataset. p = (1 + #shuffles with ≥ the real discovery count) / 1000. This tests discovery
  enrichment over the global null. It is not an estimate of the false discovery proportion.
- **Bernoulli-join.** Exact graph of |φ| ≥ 0.70 between training detection patterns, with
  weight |φ|. The threshold is raised in steps of 0.05 only if the graph exceeds 500 M
  edges (Leiden memory). Leiden modularity runs per connected component (resolution 1,
  seed 17729 + component rank). Features without edges are singletons.
