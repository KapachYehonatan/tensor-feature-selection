# Research log

This is the record of what was tested, what came out, and what was decided. Read it before
proposing a new step, and append to it after each experiment (see the `experiment-step`
skill). The technical protocol lives in `README.md`; this file records the reasoning.

Entries E1–E4 were reconstructed on 2026-11-23 from git history and the saved tables in
`outputs/archive/pre_refactor_2026-11/*/tables/`. Their numbers were recomputed from those tables; their questions and
decisions are inferred and should be corrected where wrong.

## Current state (2026-12-02)
- **Pipeline:** four stages, clustering → selection → test → correction (refactor of
  2026-11-23). Stage 1 (clustering) is the current focus; stages 2–4 have no stage doc yet.
- **Stage 1 procedures** (E5 decision, E7b, E9; see `docs/stages/1_clustering.md`): Identity,
  Bacteria collapse, Gene collapse, Bernoulli-join, Bernoulli-join - bacteria, Block
  co-clustering, Ward ρ² - bacteria and PC1 ρ² - bacteria (one partition per merge-level rule:
  fixed 0.5, fitted-fixed, adaptive, adaptive-floor), Random control. Aggregations kept: mean and
  medoid (E10 decision); **mean is the default** from 2026-12-06 (E14).
- **Stage 1 metrics:** redundancy reduction (RR, from λ), fidelity, compression, genus
  purity, GO lift with its GO coverage (revised 2026-12-01: simGIC on propagated BP + MF terms,
  feature weighting). RR and fidelity are threshold-free and compare across cohorts.
- **Stage 1 status:** E6 (stage 1 only) and E9 (stages 2–4 with fixed choices) ran on 16 cohorts;
  prediction does not separate the procedures (E9). Selected features stay redundant within a bacterium
  (Top-K and discovery NNR); Ward and PC1 merge costs grow with cluster size (2026-12-01). E11 (size-consistent
  merging) was stopped: at the fitted-fixed level a size-consistent criterion collapses most of a large bacterium.
  E11b: average linkage at the fixed level r = 0.7 beats Ward and PC1 fitted-fixed on Top-50 NNR (median −0.20,
  14/14 cohorts) with fidelity and AUROC kept. Adopted as the default on 2026-12-03; the focus moves to stages 2–3.
  E14: with the mean, a cluster's column is 37–130% more strongly associated with y than its raw features (medoid
  6–77%); the mean is the default aggregation from 2026-12-06. E16: the signed average linkage
  (`SignedAverageLinkage`, distance 1 − ρ|ρ|) is the default from 2026-12-07; it differs from the unsigned partitions in
  7 features of 2 cohorts, and no member moves against its cluster's mean.

The rest of this section describes the pre-refactor comparison (E1–E4):
- **Data:** 16 cMD/ASAP cohorts, binary disease-vs-control. Features are (bacterium, gene)
  pairs, roughly 0.1–2.3M raw pairs per cohort, with n ≈ 65–1,800 participants. Values are
  raw relative abundances.
- **Methods compared:**
  - Bacteria-collapsed and Gene-collapsed: mean per bacterium or per gene, then MW/BY.
  - Bernoulli-join: φ-graph + Leiden clusters, cluster means, then MW/BY.
  - Bins e-value: raw pairs, then e-BH.
  - Join + Pearson filter.
- **Metrics** (real data only, no ground truth):
  - CV AUROC of Top-K + logistic regression (prediction).
  - Full-data discoveries at level 0.10.
  - Mean pairwise |corr| of the discoveries (redundancy).
  - Shuffled-FDP permutation p (a global-null enrichment test, *not* an FDR estimate).
- **Missing:** no simulation with known truth, so FDR and power are not measured anywhere.

## Output folders (rearranged 2026-12-06)
Outputs follow the research steps, `outputs/<stage>/<step>/`; the paths in the entries below were rewritten to
match. Old → new:
- `main_comparison` (the post-refactor rerun of E3) → `0_refactor_check/E03_main_comparison_rerun`
- `clustering_exploration` → `1_clustering/E05_clustering_exploration`; `clustering_comparison` →
  `1_clustering/E06_clustering_comparison`; `ward_variants` → `1_clustering/E07_ward_variants`
- `pipeline_comparison` → `1_clustering/E09_pipeline_comparison` (pilot in `pilot/`);
  `aggregation_comparison` → `1_clustering/E10_aggregation_comparison` (pilot in `pilot/`); `merge_criterion` →
  `1_clustering/E11_merge_criterion`; `average_linkage` → `1_clustering/E11b_average_linkage`; `method_shortlist` →
  `1_clustering/E12_method_shortlist`
- `marginal_summaries` → `2_selection/E13_marginal_summaries`; `representation_gain` →
  `2_selection/E14_representation_gain` (E14 and E14b)
- `scratch/<topic>` → `<stage>/looks/<date>_<topic>`; launch notes moved into each experiment's `logs/`.

## Entries

## 2026-09-01 → 2026-10-13 E1: Early design and tuning phase  [decision, reconstructed]
- Question: Can tensor-structured co-clustering of bacteria × genes plus residual pair tests
  select better features?
- Spec:
  - Unit-mass normalization followed by a square-root transform.
  - Jaccard/correlation co-clustering.
  - MW/BH on marginal features, then pair tests on logistic-regression residuals.
  - Synthetic block generator and an 80/20 holdout.
  - Many penalty-tuning batches on QinJ.
- Result: Penalty batches were tuned adaptively against the holdout; the old README itself
  calls them "adaptive exploratory results, not independent validation".
- Conclusion: No confirmatory claim survives from this phase.
- Limitations: Forking paths: many tuned variants were evaluated on the same holdout.
- Decision:
  - 2026-10-13 refactor dropped the co-clustering, transforms, synthetic pipeline and
    test-free selectors (MI, L1/L2/elastic-net).
  - Moved to raw values, 5-fold CV and dependence-robust error control.

## 2026-10-20 → 2026-10-26 E2: e-value branch narrowed to Bins  [decision, reconstructed]
- Question: Which e-value construction gives valid, useful discoveries on raw pairs?
- Spec: SHOE (honest-split e-values), MW→e-BH, Hurdle-product/-average→e-BH, and Bins, all
  compared with the collapsed MW/BY baselines.
- Result: Not saved. The tables were deleted in the 2026-10-26 redesign.
- Conclusion: Unknown from the records.
- Limitations: The reason for keeping only Bins is not recorded.
  The reason for dropping SHOE, MW→e-BH and Hurdle was not recorded. On 2026-11-23 they
  were declared out of scope for the four-stage redesign; they are not in the code.
- Decision: Keep Bins e-value (zero/low/high bins, λ=1, exact conditional normalization,
  e-BH). Theory notes are recoverable from git:
  - `git show 966614c~1:docs/SHOE_theory.md`
  - `git show 966614c~1:docs/evalue_feature_selection_methods.md`

## 2026-11-01 E3: main_comparison over 16 cohorts  [experiment, reconstructed]
- Question: How do four feature representations compare on prediction, discoveries and
  redundancy under dependence?
- Spec:
  - Code: `experiments/main_comparison.py`.
  - Fixed protocol (README): seed-42 5-fold CV, K=1–10 and {10,20,50,75}, balanced L2
    logistic regression (C=1), MW/BY or e-BH at 0.10, 999 shuffles.
  - Baseline: Bacteria-collapsed (the coarsest representation).
  - No pre-specified decision rule.
- Result: Mean over 16 cohorts of the fold-mean CV AUROC (pooled-OOF AUROC in brackets):

  | Method | K=1 | K=10 | K=50 | K=75 |
  |---|---|---|---|---|
  | Bacteria-collapsed | 0.652 (0.638) | 0.719 (0.713) | 0.705 (0.703) | 0.696 (0.700) |
  | Gene-collapsed | 0.713 (0.695) | 0.741 (0.719) | 0.731 (0.731) | 0.722 (0.722) |
  | Bernoulli-join | 0.693 (0.675) | 0.726 (0.720) | 0.725 (0.727) | 0.738 (0.734) |
  | Bins e-value | 0.656 (0.648) | 0.701 (0.689) | 0.706 (0.706) | 0.716 (0.718) |

  The mean fold SD of AUROC at K=10 is 0.071–0.089. At K=10, the best method per cohort is
  Gene-collapsed in 8 cohorts, Bacteria-collapsed in 4 and Bernoulli-join in 4.

  Full-data statistics:

  | Method | Median discoveries | Cohorts with 0 | Shuffle p ≤ 0.05 | Median mean \|corr\| of discoveries |
  |---|---|---|---|---|
  | Bacteria-collapsed | 9 | 3 | 13/16 | 0.119 |
  | Gene-collapsed | 1933 | 2 | 14/16 | 0.404 |
  | Bernoulli-join | 272.5 | 2 | 14/16 | 0.164 |
  | Bins e-value | 697.5 | 4 | 12/16 | 0.305 |

  No method finds anything on KarlssonFH_2013 or YeZ_2018.

  Correction (2026-12-01): the redundancy of a discovery set with more than 10,000 discoveries was left
  undefined (NaN) in 14 of the 64 rows (Gene-collapsed 6, Bins e-value 5, Bernoulli-join 3). The medians
  above leave out exactly the largest sets, so they understate the redundancy of those methods' discoveries.

  On HMP and LiJ, Gene-collapsed has a mean shuffled discovery count larger than the real
  count:
  - HMP: real = 2, shuffled mean = 5.6, p = 0.016.
  - LiJ: p = 0.025.

  So the null count distribution is heavy-tailed. The Normal reference p disagrees strongly
  with the permutation p.
- Conclusion:
  - Prediction differences between representations (≤ 0.04 AUROC) are smaller than the
    fold SD, so there is no clear winner on prediction.
  - The representations differ mostly in discovery count and redundancy. Join gives
    moderate, low-redundancy sets; Gene-collapsed and Bins give large, redundant sets.
- Limitations:
  - There is no ground truth, so discovery counts cannot be read as power or validity.
  - Cross-cohort comparison rests on means, with no paired test.
  - The cohorts have been seen before (exploratory).
- Decision: None recorded. The join filter (E4) ran in parallel on the extended cohorts; dates come from table timestamps.

## 2026-10-30 E4: join_correlation_filter on 10 cohorts  [experiment, reconstructed]
- Question: Does a greedy Pearson filter on join clusters reduce redundancy without hurting
  prediction?
- Spec:
  - Code: `experiments/join_correlation_filter.py`.
  - Methods: Bernoulli-join alone vs Join + filter at cutoffs 0.8 and 0.7.
  - Discoveries use masked-family BY. Prediction uses the training-fitted filter.
- Result:
  - Discoveries drop 1–21× (e.g. QinJ 395 → 63 → 33, JoS 418 → 73 → 20, YachidaS
    unchanged at 2).
  - Median |corr| of discoveries goes 0.182 → 0.128 (0.8) → 0.118 (0.7).
  - Mean fold-mean CV AUROC at K=10 goes 0.728 → 0.735 (0.8) → 0.737 (0.7). At K=75 it
    goes 0.739 → 0.727 → 0.723.
  - The shuffle p ≤ 0.05 holds in 8/10 cohorts for all three methods.
- Conclusion: The filter clearly reduces discovery count and redundancy. Its effect on
  AUROC is within noise and changes sign with K.
- Limitations:
  - AUROC changes are below the fold SD (about 0.07).
  - Fewer discoveries is not shown to mean fewer false discoveries.
- Decision: None recorded yet.

## 2026-11-23 Refactor into four pipeline stages  [engineering]
- Change:
  - Code reorganized as clustering → selection → test → MMC (`methods/`), with one
    evaluation module per stage (`evaluation/`).
  - The Bernoulli-join engine was rewritten (exact φ graph in memory, Leiden per component).
  - The strict code-hash stage cache was replaced by a settings-keyed cache.
  - Old code: git tag `pre-refactor`. Old results: `outputs/archive/pre_refactor_2026-11/`.
  - The 96 old Leiden partitions were migrated into `cache/clustering/`.
- Verification (no scientific change intended):
  - Downstream, using the migrated labels, these runs match the archive exactly (difference
    0): main_comparison on HMP_2019 and JoS_2022 (all 4 methods), and join_correlation_filter
    on QinJ_2012. Discoveries, all 999 shuffle counts, redundancy and AUROC per K all match.
  - Join graph: identical edge sets and float32 φ to the old engine on JoS_2022 fold_0
    (269 M edges) and QinJ_2012 fold_0 (724 M edges). Build time fell from 37 to 8.5 min on
    QinJ, with peak 64 GiB when Leiden is included.
  - Leiden labels:
    - JoS_2022 fold_0: identical to the old code rerun on the same graph.
    - The saved old labels differ from that rerun in 2 of 7,600 components (ARI 0.9993),
      so the old partitions were not exactly reproducible.
    - QinJ_2012 fold_0: ARI 0.9993 against the saved labels; the same fallback threshold
      (0.75), edge count and component count.
- Changes in reported metrics:
  - The Normal reference p-value is dropped, as unreliable (open question 3).
  - `null_any_discovery_rate` = P(≥ 1 discovery) over shuffles is new; it answers open
    question 2.
- Decision: The pipeline is the refactored code from now on. Rerun main_comparison and
  join_correlation_filter in full to regenerate the tables in the new format.

## 2026-11-23 → 2026-11-24 E5: Stage 1 clustering exploration, JoS_2022 pilot  [exploratory]
- Question: Which clustering procedures and aggregations reduce the dependence between
  tested features while staying faithful to their members and biologically coherent?
  Label-free, so it makes no claims and creates no forking paths on y.
- Pilot: 11 procedures, 22 partitions and 5 aggregations on JoS_2022, full data, scored by
  6 metric groups (about 45 columns). Archived in `outputs/archive/clustering_pilot_2026-11-23/`.
- Findings (mean aggregation unless stated):
  - **The dependence is within genomes.** 89% of the 305M |φ| ≥ 0.7 edges join two genes of
    the same bacterium. The same gene in different bacteria is almost never co-detected:
    the gene-constrained join found only 30k edges.
  - **Gene-axis procedures do not reduce redundancy.** Gene collapse, taxonomy × gene and
    the gene-constrained join leave the median max |Spearman| to another cluster at the raw
    level (0.90).
  - **The bacterium-constrained join matches the Bernoulli-join.**
    - Bacterium-constrained: compression 0.19, redundancy median 0.61, representativeness
      0.65, GO Jaccard 0.20.
    - Bernoulli-join: 0.18, 0.60, 0.63, 0.21.
    - The constrained join is pure in bacterium; the Bernoulli-join is only 45% genus-pure.
  - **Leiden matters for representativeness, not redundancy.** φ components at 0.7 give the
    same redundancy, but one component holds 257k features (representativeness 0.39).
  - **Taxonomic collapses** (63–277 clusters) have the lowest redundancy (0.35–0.41) but poor
    representativeness (0.21–0.60) and GO coherence near random (0.06 vs 0.05).
  - **Aggregations.** Maximum is the worst; the first principal component equals the mean.
    The medoid has the highest representativeness, but it was sampled in large clusters.
- Decisions (2026-11-24, with the user):
  - **Five metrics** replace the 45 columns:
    - compression m / p;
    - redundancy, the mean number of cluster features with |Spearman| ≥ 0.7;
    - fidelity, the mean |Spearman| between each member and its cluster feature;
    - genus purity;
    - GO lift, GO coherence over a size-matched random partition.
  - **Exact computation.** Redundancy, fidelity and the medoid are exact. A raw Spearman
    graph cached once per cohort is reused for all singleton pairs, and the φ graph for
    detected-fraction singletons. Only GO lift keeps sampling (50 pairs per cluster),
    because its error is about ±0.003.
  - **Medoid kept in fidelity.** Its self term weighs only about 2% of the members.
  - **Dropped procedures:**
    - taxonomy hierarchy (bacteria collapse is its species level);
    - taxonomy × gene hierarchy;
    - gene-constrained join;
    - φ components;
    - the standalone Bernoulli-join (it is hierarchical join level 0);
    - block co-clustering levels 0.7 and 0.5.
  - **Dropped aggregations:** maximum and first principal component.
  - **Remaining:** identity, bacteria collapse, gene collapse, hierarchical join
    (0.7/0.8/0.9), bacterium join, and block co-clustering (0.3); each with mean, detected
    fraction and medoid.
- Next: rescore JoS_2022 with the five metrics, then QinJ_2012.

## 2026-11-24 → 2026-11-25 E5 (cont.): threshold-free metrics and GO lift checks  [exploratory]
- Question: Can redundancy and fidelity drop the fixed 0.7 threshold, and is GO lift stable?
  Definitions are in `docs/stages/1_clustering.md`; the analysis is in
  `notebooks/01_clustering_metric_validation.ipynb`.
- **λ and fidelity (proposed, not yet in code).**
  - λ is the mean of (n − 1)ρ² over pairs of cluster features (1 = chance). It is exact through
    the n × n Gram matrix, so it needs no threshold, sampling or pair graph.
  - Fidelity is the mean ρ² of each feature with its own cluster feature, singletons included.
  - On JoS_2022, λ ranks the partitions exactly as the thresholded mean degree did.
  - **Synthetic blocks.** Both metrics behave as expected:
    - the null gives λ = 1;
    - the oracle partition is best;
    - both are monotone under label corruption;
    - λ catches under-merging and fidelity catches over-merging.
  - **Two scale caveats.** λ − 1 grows with n and shrinks with the number of independent
    units, so raw λ is compared only within a dataset.
  - **One failure.** Under a strong global factor (γ = 0.3), averaging amplifies the shared
    factor, and the oracle scores worse than Identity. Projecting out the top principal
    components is the open fix to test.
- **Genus purity stays members-only.** With singletons counted as pure it equals
  s + (1 − s) × purity, where s is the singleton share. Gene collapse would then pass
  Hierarchical join L0 (0.77 vs 0.53) only because it merges less.
- **GO lift changes (decision, implemented 2026-11-25).**
  - **No UniRef50 fallback.** Annotated features drop from 66% to 61%. Lift rises by 1–5%,
    within noise, and the order is unchanged. The fallback adds generic, inherited terms.
  - **Null from 10⁶ random feature pairs,** once per dataset, instead of one size-matched random
    partition.
    - The random-partition null varied by 3% between seeds, whatever the number of pairs
      (50, 200 or 1,000), because most clusters hold only 1–3 possible pairs.
    - The pair-sample null has the same mean (0.0486) and varies by 0.26%.
    - The four best partitions (Hierarchical join L0 4.21, Bacterium join 4.14, Block
      co-clustering 4.10, Hierarchical join L1 3.95) are now separable; before, all four were
      within noise.
    - The earlier "±0.003" error estimate was wrong.
  - **200 pairs per cluster** instead of 50.

## 2026-11-25 E5 (cont.): final stage 1 methods and metrics for the main run  [decision]
- **Method list (with the user).**
  - Kept: Identity, Bacteria collapse, Gene collapse, Bernoulli-join (t = 0.7) and Block
    co-clustering.
  - Renamed: Bacterium join → "Bernoulli-join - bacteria". The class is still `BacteriumJoin`,
    so its cache stays valid.
  - Removed: the Hierarchical join. Only its level 0 (the Bernoulli-join) is kept, and the
    class is deleted.
  - Added: Random control, the Bernoulli-join labels shuffled across features (seed 42). It
    has the same cluster sizes and random members.
- **Metrics in code.**
  - λ and fidelity (ρ², singletons included) replace the thresholded redundancy and
    member-only |ρ| fidelity.
  - The Spearman pair graph and the degree table are no longer built.
  - λ ships with the global-factor caveat (S6). It is compared within one dataset only; the
    top-PC projection fix is open.
- **Ideas checked and not adopted** (exploratory, JoS_2022, full data):
  - **HSIC** (Gaussian kernel on ranks) instead of Spearman, on 10⁵ random and 10⁵
    same-bacterium pairs. At α = 0.001, HSIC-only dependence was 1.1% of random and 0.6%
    of same-bacterium pairs, and weak (median ρ² 0.03, CKA 0.04). Spearman-only was 2.0%
    and 38%. Only 553 of the 305M |φ| ≥ 0.7 edges are negative. Dropped: rank
    correlation captures the dependence that matters.
  - **Latent rank per bacterium.** Effective dimension (participation ratio of the Gram
    eigenvalues) of one bacterium's gene features: median 2.3 (10–90%: 1.3–6.0), against 67
    for size-matched random feature sets. The top axis carries 66% of the variance. Reading:
    the dependence is low-rank within genomes, plausibly species presence plus a few
    strains. A per-bacterium NMF "strain partition" was proposed and parked.
  - **Bernoulli-join singletons.** 92k of the 101k clusters (91.5%) are singletons, holding
    16% of the features; 1,130 clusters of size ≥ 10 hold 80%. Their median prevalence
    (0.19) is not low. Their best ρ² with any non-singleton cluster feature has median 0.25
    (|ρ| ≈ 0.5); 5% reach 0.5. So coarsening the communities cannot bring m below about
    92k. Attaching singletons to the nearest cluster (threshold on ρ²) was proposed and
    parked.

## 2026-11-25 → 2026-11-26 E6: stage 1 on all 16 cohorts  [exploratory]
- Run: `experiments/clustering_comparison.py`, the 7 procedures × 3 aggregations of the E5
  decision, five metrics on the full data of every cohort. It took 5.1 h, with no errors.
  Launched without a pre-specified decision rule, at the user's request.
- Checks: every cohort has 19 rows; Random control GO lift 0.94–1.07, genus purity ≤ 0.006;
  Identity fidelity 1. Raw-feature λ ranges from 1.62 to 6.36 across cohorts, so raw λ is
  not comparable between them.
- **Metric decision (with the user, 2026-11-26).** Redundancy is now reported as the
  **redundancy reduction** RR = 1 − (λ − 1)/(λ_Identity − 1): the share of the cohort's raw
  excess squared correlation that the clustering removes. The n − 1 scale cancels, so it
  compares across cohorts. The E5 and E6 tables got the column from their saved λ, with no rerun.
- A decision rule was agreed: dominance in RR (by ≥ 0.05) and fidelity (by ≥ 0.02) in at least
  12 of 16 cohorts. The analysis is not done yet: the method list is still growing, so E6
  stays exploratory and makes no claims.

## 2026-11-26 E7: Ward on squared correlations vs ClustOfVar-like variants, small scale  [experiment]
- Question: on one bacterium's features, does the ClustOfVar (CLV) criterion (merge loss of
  the top eigenvalue μ1) give different partitions from Ward on squared correlations (W)?
  And is a scalable CLV shortcut faithful to exact CLV (C0)?
- Spec:
  - Changed: the algorithm. W; C0 (brute force); CA (the W tree cut by CLV loss); CB (CLV
    greedy over the 10 nearest neighbours, each cluster summarized by PC1, with the merge
    loss as an upper bound); CB_all (CB over all pairs, a diagnostic).
  - Fixed: Spearman ranks; levels calibrated so that two single features merge iff
    |ρ| ≥ 0.5, 0.7 or 0.9; mean and medoid aggregation.
  - Comparisons: at the calibrated levels, and at C0's number of clusters.
  - Data: synthetic sets of about 340 features (S1 base, S2 sign flips, S3 nested,
    S4 null; 5 seeds), and JoS_2022 bacteria with 360, 467 and 848 features.
  - Decision rule: "agree" means ARI ≥ 0.9, |Δ fidelity| ≤ 0.01 (mean and medoid) and
    |Δ compression| ≤ 0.02, at every level.
  - Code: a prototype, `scripts/ward_variants.py` (copied from the scratchpad on
    2026-11-29, unchanged). Outputs in `outputs/1_clustering/E07_ward_variants/`.
- Result:
  - **Checks:** all four correctness checks passed before the run (CB with exact eigenvalues
    reproduces C0; the upper bound holds; the cut calibration is right; every variant
    ignores sign).
  - **Shortcuts vs C0, calibrated levels:** CA agrees in 18 of 21 cells, CB in 18 of 21 and
    CB_all in 21 of 21. Every failure is on the real 360- and 848-feature bacteria at
    |ρ| 0.5 or 0.7, with ARI 0.82–0.85.
  - **W vs C0 at matched m:** W agrees in 18 of 21 cells. It fails on the real bacteria at
    |ρ| 0.5 and 0.7, with ARI 0.82–0.90. Fidelity stays within 0.006, and the redundancy
    reduction is up to 0.08 lower for W.
  - **Synthetic data barely discriminated.** At r = 0.7 almost nothing merges at the 0.7 and
    0.9 levels (C0 compression 0.86–1.0), and S4 is all singletons at every level. At the 0.5
    level all variants recover the blocks similarly: ARI with the truth 0.56 for C0 vs 0.52
    for W on S1, and 0.60 vs 0.55 on S3.
  - **S2:** sign flips cut mean-aggregation fidelity (0.72 → 0.59) but not medoid fidelity
    (0.62 → 0.64), as expected. On the real bacteria, 0% of the pairs with |ρ| ≥ 0.5 are
    negative.
  - **Runtime at 20k features:** W about 11.6 s for one tree (the logged 34.8 s built it three
    times, a timing bug), with a 2.2 GB peak; CA 12.2 s including the tree; CB 7.5 s, 1.3 GB.
    C0 takes 1–5 s at d ≤ 848.
  - **Within one bacterium the redundancy reduction is small or negative** (−0.07 to 0.28 for
    C0). The bacterium's shared presence factor plays the role of the S6 global factor.
- Conclusion (by the rule):
  - Neither shortcut agrees with exact CLV, so there is no CLV procedure for now.
  - CLV's partitions differ from W's on real bacteria, but with nearly equal fidelity, so
    they are different clusters rather than better ones.
  - The diagnostic CB_all agrees everywhere: the PC1 summary is faithful, and CB's failure
    comes from restricting candidates to 10 neighbours.
- Limitations:
  - The synthetic setting (r = 0.7) was too weak to separate the variants, so the evidence
    rests on 3 real bacteria of one cohort.
  - ARI ≥ 0.9 is strict when several partitions are nearly equivalent.
  - Within-bacterium redundancy reduction is dominated by the presence factor.
- Decision (user): test CB with wider candidate sets first (E7b).

## 2026-11-26 E7b: scaled ClustOfVar with wider candidate sets  [experiment]
- Question: which candidate set makes CB agree with exact CLV (C0), while staying feasible on
  an 85k-feature bacterium?
- Spec:
  - Changed: CB's candidate set. k nearest neighbours by ρ², with k = 10, 25, 50, 100; or all
    pairs with |ρ| ≥ 0.4 or 0.3.
  - Fixed: the data, levels and agreement rule of E7.
  - Decision rule, fixed before running: take the smallest set that agrees with C0 in all 21
    cells and needs ≤ 30 min and ≤ 100 GB when extrapolated from a 20k slice to 85k.
  - Code: `scripts/ward_variants_cb.py` (copied from the scratchpad on 2026-11-29, unchanged). Tables: `outputs/1_clustering/E07_ward_variants/tables/candidates*.csv`.
- Result:
  - **Agreement (cells out of 21):** k = 10: 18; k = 25: 20; k = 50: 21; k = 100: 21;
    |ρ| ≥ 0.4: 21; |ρ| ≥ 0.3: 21.
  - **Worst real-bacterium ARI with C0:** 0.82 at k = 10, 0.89 at k = 25, 0.97 at k = 50.
  - **Cost on the 20k slice:**
    - k = 50: 0.8M candidate pairs, 24 s, 1.4 GB peak. Extrapolated to 85k with quadratic
      growth: about 7 min and about 6 GB.
    - k = 100: 53 s, 1.6 GB.
    - The threshold sets already have 110–145M pairs at 20k (d² growth), so they are not
      feasible in this implementation.
- Conclusion: **CB with 50 nearest neighbours** is the scalable ClustOfVar procedure. Since W
  disagreed with C0 in E7, both W and CB (k = 50) are implemented.
- Limitations:
  - Agreement is shown on 3 real bacteria of up to 848 features. Whether 50 neighbours
    suffice in 85k-feature bacteria is not tested; only the cost is extrapolated.
  - The runtime extrapolation assumes quadratic growth; the measured growth was below that.
- Decision (user, 2026-11-26): implement both as stage 1 procedures,
  `SquaredWard` ("Ward ρ² - bacteria") and `LatentComponentJoin` ("Latent component -
  bacteria", 50 neighbours; display name changed to "PC1 ρ² - bacteria" on 2026-11-29), in `methods/clustering/agglomerative.py`, with levels at
  |ρ| 0.5 / 0.7 / 0.9. Both are added to the E6 procedure list.
- Pilot (JoS_2022, 2026-11-26):
  - **Fit times** for all bacteria: Ward 2.6 min, latent component 8.5 min. The whole cohort
    run took 17 min, and the existing rows were unchanged (difference ≤ 2·10⁻¹⁶).
  - **Largest bacterium (53k features):**
    - Ward: 1.6 min, 22.7 GB peak; identical to the cache and to the E7 prototype.
    - Latent component: 1.7 min, 4.4 GB; identical to the cache, but differs slightly from
      the prototype.
  - **The latent-component difference is rounding-level tie-breaking.** Re-normalizing the unit
    vectors (a change of about 10⁻¹⁶) changes the partitions by ARI 0.9997 at |ρ| 0.5 and by
    less than 10⁻⁴ at 0.7 and 0.9. The method is deterministic but not bit-stable under rounding.
  - The 16-cohort E6 rerun was launched with both procedures.

## 2026-11-29 E7c: coarser levels (|ρ| 0.4, 0.3) for the within-bacterium procedures  [experiment]
- Question: at |ρ| 0.4 and 0.3, does PC1 ρ² - bacteria (50 neighbours) still agree with exact
  ClustOfVar (C0), at a feasible cost?
- Motivation (E6 medians, medoid): RR rises from 0.07 (r = 0.9) to 0.38–0.40 (r = 0.5) but is 0.03
  at Bacteria collapse, the r → 0 limit, so the RR peak lies at r < 0.5, which was not sampled.
- Spec:
  - Changed: the levels, r ∈ {0.4, 0.3}; 0.5 / 0.7 / 0.9 rerun as the E7b baseline.
  - Fixed: the E7/E7b data (4 synthetic settings × 5 seeds; JoS_2022 bacteria 42, 341 and 247
    with 360, 467 and 848 features), Spearman ranks, mean and medoid aggregation, k = 50.
  - Code under test: the production `LatentComponentJoin` and `SquaredWard` functions (E7b tested
    the prototype). Ward ρ² vs C0 (calibrated and at C0's m) is reported for reference only.
  - Decision rule, fixed before running: E7's agreement rule (synthetic cells averaged over seeds,
    which reproduces E7b's logged 18 / 20 / 21 counts) in all 14 new cells, and an extrapolated
    cost at 85k features within 30 min and 100 GB. Yes: add (0.3, 0.4) to both procedures. No:
    add them to Ward only.
  - Code: `scripts/ward_variants_coarse.py`. Tables: `outputs/1_clustering/E07_ward_variants/tables/coarse_levels*.csv`.
- Result:
  - **Baseline reproduced:** the production code agrees with C0 in 21 of 21 cells at 0.5–0.9, and
    the 20k-slice cost with three levels (25.2 s, 1.41 GB) matches E7b (24 s, 1.4 GB).
  - **PC1 ρ² vs C0:** 14 of 14 new cells agree. Worst ARI 0.926 (bacterium 42, r = 0.3); the worst
    |Δ fidelity| is 0.004 and the worst |Δ compression| 0.003.
  - **Cost, five levels, 20k slice:** 29.3 s, 1.41 GB. Extrapolated to 85k features: about 9 min
    (quadratic growth), and 6 GB (linear) to 25 GB (quadratic).
  - **Ward ρ² vs C0 (reference):** at matched m, the disagreement grows at coarser levels on the
    real bacteria (ARI 0.61–0.83 at r = 0.3, against 0.82–0.93 at 0.5), with fidelity still within
    0.011. At the calibrated levels Ward merges less than C0 (compression 0.11–0.17 vs 0.07–0.13
    at r = 0.3).
  - **Within one bacterium RR stays small** (−0.07 to 0.34 for C0 at r = 0.3), as in E7: the shared
    presence factor (S6) dominates within-bacterium λ.
- Conclusion (by the rule): PC1 ρ² with 50 neighbours agrees with exact ClustOfVar at r = 0.4 and
  0.3, at a feasible cost, so both levels can be added to both procedures.
- Limitations:
  - Agreement is shown only for d ≤ 848. Whether k = 50 suffices on large bacteria is untested;
    plausibly the k needed grows with the number of |ρ| ≥ r partners per feature, which grows as
    r falls (conjecture).
  - Chance-level |ρ|: 3/√(n − 1) is above 0.3 in YeZ_2018 (0.375), KarlssonFH_2013 (0.308) and
    NagySzakalD_2017 (0.302), so r = 0.3 merges there are within noise.
- Decision: pending (user).

## 2026-11-29 Choosing the merge level r per dataset  [exploratory]
Ward ρ² - bacteria, full data, medoid aggregation. Scratch code; tables in `outputs/scratch/`.
- **Coarser levels on JoS_2022** (pilot of the E7c levels, `outputs/1_clustering/looks/2026-11-29_coarse_levels_pilot/`). The 0.5 / 0.7 / 0.9
  rows match E6 exactly. At r = 0.4 and 0.3 both RR and fidelity fall (RR 0.495 → 0.463 → 0.413), so on JoS
  r = 0.5 is better than both coarser levels. In E6, the RR gain from 0.7 to 0.5 grows with n (−0.02 to 0.05 in the
  six smallest cohorts, 0.11–0.23 in the six largest). Verdict: no fixed r suits all cohorts.
- **Chance level by shuffling** (each feature's samples permuted independently; M_j = largest |ρ| with a partner of
  the same bacterium). The shuffle SD of ρ is exactly 1/√(n − 1), but the tail is far heavier than normal, from
  sparse co-detection: the 95% level is 0.405 instead of 0.323 (848-feature bacterium) and 0.529 instead of 0.394
  (53k features). Within a bacterium 98.8% of real pairs exceed the chance level. Verdict: use the shuffle, not the
  normal formula.
- **Fixed 0.5 vs adaptive vs fitted-fixed** (`outputs/1_clustering/looks/2026-11-29_shuffle_levels_ward/`). Adaptive: each bacterium cut at
  the 95% quantile of its own M_j. Fitted-fixed: one r per dataset, the 95% quantile of M_j pooled over all features.

  | Cohort | Variant | r | Compression | RR | Fidelity | GO lift |
  |---|---|---|---|---|---|---|
  | JoS_2022 (n = 156) | Fixed | 0.500 | 0.209 | 0.495 | 0.814 | 2.26 |
  | | Adaptive | 0.14–0.53 | 0.170 | 0.393 | 0.787 | 2.32 |
  | | Fitted-fixed | 0.464 | 0.192 | 0.486 | 0.803 | 2.29 |
  | QinJ_2012 (n = 363) | Fixed | 0.500 | 0.142 | 0.368 | 0.807 | 2.82 |
  | | Adaptive | 0.23–0.29 (10–90%) | 0.091 | 0.360 | 0.773 | 3.02 |
  | | Fitted-fixed | 0.271 | 0.092 | 0.383 | 0.774 | 3.03 |

  - Adaptive: drop. It is worse than fitted-fixed on RR in both cohorts, at the same or lower fidelity. Small
    bacteria get low levels (few partners), so they over-merge.
  - Fitted-fixed: keep, needs an experiment. It follows n as expected (0.464 vs 0.271). On JoS it is close to
    fixed 0.5. On QinJ it gives 35% fewer clusters, higher RR and GO lift, and fidelity 0.033 lower.
  - Caveat: two cohorts, and every metric is in-sample.
- **Pair FDR at the shuffle level** (JoS_2022, 3 bacteria per size band plus the largest; expected chance pairs
  from the shuffles divided by real pairs above r). Even in small bacteria, nearly every pair above r_b is real:
  FDR at r_b ≤ 0.012 for bacteria with ≥ 5 features (0.04 for a 2-feature one), and the 53k-feature bacterium
  has 963 expected chance pairs against 480M real ones. FDR reaches 5% already at r = 0.15–0.19 in every size
  band. Verdict: within a bacterium almost every pair is a real dependence, so chance calibration (per-feature
  maximum or pair FDR) cannot choose the merge level; r needs a redundancy criterion (directions A, C or D).

## 2026-11-30 Speed-ups and a parallel runner for the full pipeline  [engineering]
- Why: the coming run sends every procedure (except Block co-clustering and Random control) through stages
  2–4 on 5 folds + full data. Stage 1 is cached on folds only for Bernoulli-join; serially the run would take
  about 50 h. Baseline timings on JoS_2022 and QinJ_2012 showed that memory, not CPU, limits how many fits
  can run at once (Ward ρ² peaks at 50 GB on QinJ, Bernoulli-join - bacteria at 33 GB on JoS).
- Changes (no output changes; each checked for exact equality):
  - **Bernoulli-join - bacteria** computes φ inside each bacterium (1–2.5% of all pairs) instead of the full
    graph. Edges and labels identical to the E6 cache on JoS_2022 full (270 M edges).
  - **Leiden graph** is built from streamed edge pairs, with weights passed as an array: python-igraph
    otherwise copies a 2-column array and a weight attribute into Python lists (about 150 B per edge).
    Identical partitions on JoS's two largest components and a whole fold; that fold's peak fell from
    32.6 to 18.1 GB at the same speed.
  - **Ward ρ²** uses an in-place nearest-neighbour-chain Ward (numba) with scipy's arithmetic: trees identical
    to scipy's linkage on test data with ties and on JoS bacteria up to the largest (53k features); peak
    21.9 → 11.4 GB and 128 → 82 s on that bacterium.
  - **Medoid** ranks many clusters at once (ranks are per column): identical medoids for every procedure on
    JoS and QinJ; 3× faster for Gene collapse, Ward and PC1; evaluation peak on QinJ 16 → 10 GB.
  - **Shuffle counts** with flat selection count the corrected discoveries without ranking (ranking was 3/4 of
    the shuffle loop). Recounts through the old path are identical (JoS, 999 shuffles, 3 procedures).
  - **PC1 ρ²** unchanged: its profile has no single hot spot (heap pops 28%, neighbour search 29%, loss
    evaluations 18%, loop 19%). A compiled merge loop is a possible later step.
- **Parallel runner** (`experiments/parallel.py`, `--processes N`): stage 1 fits per (dataset, scope,
  clustering), shuffle counts per (dataset, method group), then evaluation per (dataset, scope), each in a
  fresh process; a task starts only while the reserved peak memory fits in 180 GB (a model per clustering,
  replaced by the measured peak of the same cohort's finished tasks).
- Verification: JoS_2022 + QinJ_2012 with the coming procedures (Ward / PC1 at r 0.5): the parallel run took
  65.5 min wall for 336 min of tasks. A serial `runner.run` of the same experiment on the same caches gives
  identical tables (clustering, discoveries, Top-K redundancy, prediction summary and all 53,976 out-of-fold
  predictions; difference 0). Evaluation alone took 34.5 min serially and 6.8 min in parallel.
- Projection for the 16-cohort run (simulated schedule from measured times and peaks): about 5 h (4–6 h),
  bounded by memory; stage 1 about 4–4.5 h, shuffles and evaluation under 1 h.

## 2026-11-30 E9: merge-level rules for Ward / PC1, and the full pipeline on 16 cohorts  [exploratory]
- Question: do the stage 1 procedures, and the four merge-level rules for Ward ρ² and PC1 ρ², change what
  the pipeline delivers: prediction and discoveries?
- Setup (`experiments/pipeline_comparison.py`, parallel runner):
  - Methods (13): Identity, Bacteria collapse, Gene collapse, Bernoulli-join, Bernoulli-join - bacteria, and
    Ward ρ² / PC1 ρ² - bacteria × {fixed 0.5, fitted-fixed, adaptive, adaptive-floor} (α = 0.05; rules in
    `docs/stages/1_clustering.md`). Block co-clustering and Random control are left out.
  - Stages 2–4 fixed: medoid → flat → Mann-Whitney → BY 0.10. Seed-42 5-fold CV with Top-K at K = 1–10
    and 20, 30, …, 100; full data with 999 label shuffles.
  - Reported, without tests or a decision rule: AUROC at K = 10 and against K, `real_discoveries`,
    `null_any_discovery_rate` (against 0.10 and 0.10 + 2 SE), `shuffle_p_value`, and the E6 RR and
    fidelity of the full-data partitions. No real-data FDR estimate: that needs the simulator (open
    question 1).
  - E8 (`ward_threshold_choice`) is superseded and removed.
- Pre-checks: on JoS_2022 full, the fixed 0.5 columns of the new Ward and PC1 are identical to the E6 level
  0.5 partitions; r_D = 0.464 and the Ward adaptive partition (95,570 clusters) match the scratch comparison.
- Pilot (JoS_2022, QinJ_2012; `outputs/1_clustering/E09_pipeline_comparison/pilot/`): 50 min wall, no task above its
  memory reservation. Reproductions exact: Ward fixed 0.5 RR 0.495 (E6); r_D 0.464 / 0.271 on the full data;
  the E3 method (Bernoulli-join, mean) gives E3's AUROC at K = 1, 10, 50, discoveries (418 / 395) and shuffle
  statistics. On the folds r_D is higher (0.51–0.52 JoS, 0.31 QinJ), as expected with 20% fewer samples.
- Run (16 cohorts, `outputs/1_clustering/E09_pipeline_comparison/`): 4 h 33 min wall (stage 1 3 h 18 min, shuffles 14 min,
  evaluation 51 min, stage 1 metrics 5 min). 17 of 548 tasks peaked above their padded reservation, by at
  most 7% (largest: LiJ_2017 fold_3 Bernoulli-join - bacteria, 32.7 GB against 30.7); the 200 GB scope was
  never reached.
- Results (empirical, descriptive; mean ± SE over 16 cohorts):

  | Method | AUROC, K = 10 | Δ vs Identity (wins) | Tested / raw (median) | Discoveries (median) | Max null rate | RR | Fidelity |
  |---|---|---|---|---|---|---|---|
  | Identity | 0.726 ± 0.028 | | 1 | 2807 | 0.030 | 0 | 1 |
  | Gene collapse | 0.734 ± 0.027 | +0.008 ± 0.006 (8) | 0.69 | 1821 | 0.034 | −0.03 | 0.81 |
  | Bacteria collapse | 0.690 ± 0.020 | −0.036 ± 0.018 (6) | 0.0003 | 5.5 | 0.039 | −0.00 | 0.51 |
  | Bernoulli-join | 0.714 ± 0.022 | −0.012 ± 0.020 (5) | 0.17 | 241 | 0.080 | 0.38 | 0.71 |
  | Bernoulli-join - bacteria | 0.719 ± 0.025 | −0.007 ± 0.018 (3) | 0.18 | 182 | 0.081 | 0.42 | 0.72 |
  | Ward, fixed 0.5 | 0.725 ± 0.026 | −0.001 ± 0.013 (8) | 0.15 | 314 | 0.059 | 0.38 | 0.83 |
  | Ward, fitted-fixed | 0.730 ± 0.025 | +0.004 ± 0.012 (7) | 0.14 | 345 | 0.050 | 0.38 | 0.81 |
  | Ward, adaptive | 0.732 ± 0.025 | +0.006 ± 0.012 (8) | 0.13 | 317 | 0.049 | 0.32 | 0.81 |
  | Ward, adaptive-floor | 0.730 ± 0.025 | +0.004 ± 0.012 (7) | 0.14 | 338 | 0.051 | 0.36 | 0.81 |
  | PC1, fixed 0.5 | 0.731 ± 0.026 | +0.005 ± 0.010 (7) | 0.14 | 293 | 0.057 | 0.41 | 0.82 |
  | PC1, fitted-fixed | 0.732 ± 0.024 | +0.006 ± 0.014 (8) | 0.12 | 212 | 0.050 | 0.41 | 0.80 |
  | PC1, adaptive | 0.728 ± 0.024 | +0.002 ± 0.013 (8) | 0.11 | 200 | 0.067 | 0.34 | 0.80 |
  | PC1, adaptive-floor | 0.734 ± 0.024 | +0.008 ± 0.013 (8) | 0.12 | 213 | 0.052 | 0.38 | 0.80 |

  - **Prediction does not separate the stage 1 choices.** At K = 10 all procedures except Bacteria
    collapse and the two Bernoulli-joins are within ±0.01 of Identity, with SE about 0.012 on the
    paired differences and wins near 8 / 16. Over the K grid the ordering changes from K to K (for example,
    Identity is best at K = 100, 0.742, and the Ward / PC1 rules at K = 30, 0.73–0.74).
  - **Rules against fixed 0.5:** Ward's three shuffle rules are +0.005 to +0.007 (wins 9–10 / 16), PC1's
    −0.003 to +0.003 (wins 7–9), all about one SE. The rules compress a little more than fixed 0.5 (12–14%
    against 14–15% of the raw features) at a fidelity cost of about 0.02; adaptive has the lowest RR (0.32 / 0.34).
  - **Bacteria collapse** is the only clear loss (−0.036, median −0.04), and the Bernoulli-joins are
    slightly below Identity (medians −0.02 to −0.03).
  - **Validity under the global null holds everywhere:** the highest `null_any_discovery_rate` is 0.081
    (HMP_2019, Bernoulli-join - bacteria), below 0.10 and the 0.119 band; the Bernoulli-joins have the
    highest rates (mean 0.013), the rules 0.008–0.010, Identity 0.006.
  - **Discoveries:** the discovered share of tested clusters is about 0.045 for every Ward / PC1 rule,
    0.036 for the Bernoulli-joins and 0.072 for Identity. Discovery counts scale with the number of tested
    clusters, so fewer clusters give fewer discoveries, with no sign of a rule that finds more per cluster.
  - **Enrichment:** shuffle p ≤ 0.05 in 13–14 of 16 cohorts for every method. KarlssonFH_2013 and YeZ_2018
    are not enriched under any method, and LiJ_2017 under 4.
  - **Stability across cohorts (empirical):** the cohort SD of RR is 0.26–0.28 for the two Bernoulli-joins
    and 0.07–0.10 for every Ward / PC1 rule; the SD of the AUROC difference to Identity at K = 10 is
    0.072–0.078 against 0.042–0.055. With 16 cohorts the RR gap is clear, the AUROC gap only suggestive.
  - **Top-K redundancy and RR disagree for the Bernoulli-joins.** Mean |r| of the full-data Top-K (K = 20, 50, 100) is
    0.24–0.28 for them against 0.32–0.41 for Ward / PC1 (Identity 0.51–0.53), at similar RR. A scratch split on FengQ_2015
    and QinJ_2012 (`redundancy_split.py`, scratchpad) shows that the two metrics look at different pairs:
    - RR averages over all cluster pairs, 93–99% of them between bacteria; the 1–7% within-bacterium pairs
      carry 22–66% of the remaining excess ρ².
    - The Top-50 under Identity comes from only 4–7 bacteria (up to 31 features from one), with |r| 0.50–0.54
      even between bacteria.
    - Under Ward / PC1 the Top-50 are clusters of median size 7.5–12 from 8–12 bacteria (up to 28 from one);
      under both Bernoulli-joins they are singletons (median size 1) from 11–14 bacteria, with |r| 0.09–0.14
      between bacteria and weaker evidence (median −log10 p 5.1–6.4 against 6.1–6.8).
    - Reading: the Bernoulli-joins absorb the strongly co-detected, disease-associated modules into large
      communities, so their Top-K is filled with unmerged, weaker and less correlated features. Lower
      Top-K redundancy here comes with lower AUROC, so it is not by itself a gain. Ranks against raw values
      do not explain the gap: the Top-50 mean ρ² follows the mean |r| closely.
- Reading: with medoid → MW → BY fixed, the merge-level rule matters little for prediction and validity;
  it mainly moves the trade-off between compression and fidelity. Top-K AUROC is a weak criterion for
  stage 1, because the Top-10 of many cohorts is already predictive without clustering. Whether a rule
  improves FDR or power cannot be seen on real data (open question 1).

## 2026-12-01 E10: cluster aggregation for prediction (continues E9)  [experiment]
- Question: does a cluster feature that averages its members (mean, PC1 score) predict better than the medoid?
- Motivation:
  - E9: the merge-level rule does not move Top-10 AUROC. Under ridge, Identity's redundant Top-K already
    averages copies of the strong signal, while a medoid is a single raw feature (conjecture).
  - Existing tables (E3 mean against E9 medoid, same folds, 16 cohorts, K = 10): Bacteria collapse
    +0.029 ± 0.011 (13 / 16 cohorts), Bernoulli-join +0.012 ± 0.006 (12 / 16), Gene collapse +0.008 ± 0.008 (7 / 16).
- Spec (`experiments/aggregation_comparison.py`):
  - Changed: the aggregation; medoid (E9), mean of raw values (E3), PC1 score (new: ECDF ranks fitted on the
    training rows, top eigenvector weights; `docs/stages/1_clustering.md`). The PC1 score puts values on the
    rank scale, so Identity is also run as "Identity, PC1 score" (Identity on the rank scale).
  - Partitions, all from the cache: Ward ρ² and PC1 ρ² - bacteria at fitted-fixed (primary), Bacteria
    collapse, Gene collapse, Bernoulli-join, Bernoulli-join - bacteria (secondary), and Identity raw and
    PC1 score (references). 20 methods.
  - Fixed: E9 / README protocol (flat, MW, BY 0.10, seed-42 5-fold CV, K = 1–10 and 20–100, 999 shuffles).
  - Baseline: the same partition with medoid; the medoid rows must reproduce E9.
  - Data: pilot on JoS_2022 and QinJ_2012, then all 16 cohorts.
  - Primary metric: per-cohort difference in mean fold AUROC at K = 10, aggregation − medoid.
    Secondary: AUROC over the K grid; discoveries and `null_any_discovery_rate`; RR and fidelity per aggregation.
  - Decision rule: an aggregation beats medoid for a procedure if the two-sided Wilcoxon signed-rank over 16
    cohorts gives p < 0.05 after Holm over the 4 primary comparisons (mean and PC1 score, for Ward and PC1),
    and the median difference is ≥ +0.01. "PC1 score" against "Identity, PC1 score" separates averaging from
    the rank transform (reported). The other partitions are descriptive.
- Pilot (JoS_2022, QinJ_2012; `outputs/1_clustering/E10_aggregation_comparison/pilot/`, 18 min, stage 1 from the cache):
  - The medoid rows reproduce E9 exactly (prediction and discovery tables, difference 0; JoS Ward
    fitted-fixed medoid RR 0.486, fidelity 0.803).
  - A bug in the first pilot run: PC1 scores with negative weights went below 0, while `mann_whitney`
    assumes non-negative sparse columns (the implicit zeros are ranked together at the bottom). Gene collapse
    then had P(≥ 1 discovery) = 1.000 under label shuffles. Fixed by shifting such columns to a minimum of 0
    (a constant shift; no rank and no scaled model changes); the rerun gives 0.000 / 0.002.
  - Mean fold AUROC at K = 10, medoid / mean / PC1 score:

    | Partition | JoS_2022 | QinJ_2012 |
    |---|---|---|
    | Ward ρ², fitted-fixed | 0.749 / 0.785 / 0.741 | 0.634 / 0.633 / 0.641 |
    | PC1 ρ², fitted-fixed | 0.792 / 0.784 / 0.780 | 0.637 / 0.637 / 0.664 |
    | Bernoulli-join | 0.732 / 0.735 / 0.753 | 0.651 / 0.644 / 0.632 |
    | Bacteria collapse | 0.777 / 0.716 / 0.756 | 0.695 / 0.693 / 0.687 |
    | Gene collapse | 0.747 / 0.808 / 0.741 | 0.641 / 0.638 / 0.695 |

  - Averaging raises Ward / PC1 discoveries about 3-fold on QinJ (Ward 582 / 1,605 / 1,675) at a fidelity
    cost of 0.04–0.07; P(≥ 1 discovery) ≤ 0.009 for every method.
- Conclusion: none on the question. Two cohorts cannot resolve differences of about 0.01 (per-cohort SE about
  0.03), and the differences of about 0.02 or more go both ways: mean +0.036 (Ward, JoS), +0.061 (Gene collapse, JoS)
  and −0.061 (Bacteria collapse, JoS); PC1 score +0.027 (PC1 ρ², QinJ), +0.054 (Gene collapse, QinJ) and
  −0.019 / +0.021 (Bernoulli-join, QinJ / JoS).
- Decision (user, 2026-12-01): stop after the pilot, no 16-cohort run. Keep **mean** and **medoid** as the
  aggregation options; drop the PC1 score (its code, test and doc section were removed, so the pilot tables are
  the only record). The support for keeping the mean is the E3 mean against E9 medoid comparison above, not
  this pilot.

## 2026-12-01 Why GO lift is higher for the Bernoulli-joins  [exploratory]
- Tried on FengQ_2015 and WirbelJ_2018 (drawn at random, seed 20261201, from the cohorts other than JoS and QinJ),
  full data, cached labels; script `go_lift_audit.py` (scratchpad), tables `outputs/1_clustering/looks/2026-12-01_go_lift_audit/go_lift_audit/`. The
  audit reproduces the logged GO lift of every partition exactly.
- Pair level, no clustering (all within-bacterium pairs, up to 1,000 annotated features per bacterium): GO
  Jaccard does not rise with |φ| or |ρ|. Most pairs are strongly correlated (about half have |ρ| ≥ 0.5 at
  n ≈ 110), φ and ρ almost always agree, and the lift dips to 0.65–0.7 at 0.5–0.7. The four methods' scored
  pairs sit at the same |φ| and |ρ| (0.78–0.87), where the surface predicts a lift of about 0.81 for all.
  Random within-bacterium pairs score 0.82–0.91 against the global null. Verdict: drop "co-detection captures
  function better than abundance".
- Weighting: GO lift averages over clusters. The Bernoulli-joins have about 5,000 scored clusters (Ward / PC1
  about 50,000), and 94% of their scored features are in clusters of more than 100 members (lift 1.3–1.6). Lift
  (FengQ / WirbelJ), weighted per cluster → per feature → per pair:
  Bernoulli-join 4.10 / 4.00 → 1.09 / 1.13 → 0.64 / 0.79; Bernoulli-join - bacteria 4.05 / 3.91 → 1.13 / 1.15
  → 0.67 / 0.76; Ward fitted-fixed 2.36 / 2.45 → 1.53 / 1.54 → 0.87 / 0.83; PC1 fitted-fixed 2.42 / 2.51 →
  1.53 / 1.52 → 0.91 / 0.78; Random control 1.01 / 0.96 → 0.95 / 0.98 → 0.89 / 0.95. At equal cluster size
  the Bernoulli clusters are more coherent (size 3–5: 4.3–4.6 against 2.8–3.1), but these small clusters hold
  only about 5% of their clustered features. Verdict: needs a decision on the metric's weighting.
- Reading: the higher GO lift of the Bernoulli-joins is mostly the cluster weighting; per feature, Ward and PC1
  group features more coherently. What makes small clusters coherent is cluster structure, not the pair's φ or ρ
  (conjecture: functional modules are the deviations from a shared species factor).

## 2026-12-01 GO lift revised: simGIC on propagated BP + MF terms, feature weighting  [decision]
- Motivation: the GO lift audit above. The old lift averaged a plain GO Jaccard over clusters, on direct terms
  only (median 2 terms per annotated feature; the 10 most frequent terms, led by "integral component of
  membrane" and "ATP binding", covered 66% of annotated features).
- Decision (user, 2026-12-01), defined in `docs/stages/1_clustering.md`:
  - GO terms propagated to their ancestors with go-basic.obo (release 2026-07-26); biological process and
    molecular function pooled, cellular component left out. Annotated prevalence-kept features: 48–55% per
    cohort, median 14 terms (BP alone: 27–28%; any direct GO term: 62% on FengQ_2015).
  - Gene similarity simGIC (Pesquita et al. 2008, the best measure in their evaluation; `docs/references.md`).
  - Feature weighting, estimated from 10^6 sampled (feature, cluster-mate) pairs, against the mean simGIC of
    random feature pairs; GO coverage (share of annotated features in scored clusters) as its companion.
  - Derived here: the feature-weighted lift equals the member-count-weighted cluster coherence exactly when
    every member of a cluster has the same number of valid mates; otherwise it differs by
    sum_k N_k Cov(J, w) / sum_k a_k (0.0001 for Bernoulli-join on FengQ_2015).
- Behaviour tests (FengQ_2015's real annotation, `go_lift_behaviour.py`, scratchpad), expected / observed:
  - Random partitions (pairs, geometric sizes, Bernoulli-join sizes): 1 ± 0.03 / 0.992, 1.003, 1.000. Pass.
  - 10 identical-annotation pairs + one random cluster of 1,000: 1.465 / 1.465 (the cluster-weighted value
    would be 22.6). Pass.
  - Features without BP / MF terms in clusters: no credit / NaN, coverage 0. Pass.
  - Clusters sharing a rare term (share 0.1–0.3%) vs a frequent one (5–15%): rare > frequent > 1 / 13.1 > 5.0.
    Pass.
  - One coherent pair + singletons: high with coverage near 0 / 24.7, coverage 0.0000. Pass.
  - Random clusters of the 20% most richly annotated features: > 1 (caveat) / 2.38. The global null does not
    adjust for which features are clustered; for the real partitions the effect is 1–1.2% at most (mean
    simGIC of their scored features to random features / null: 0.988–1.003 on FengQ_2015 and WirbelJ_2018).
  - Sampling: Ward fitted-fixed on FengQ_2015 over 5 seeds, SD 0.003.
- Re-score (`scripts/rescore_go_lift.py`): GO lift and GO coverage recomputed in every saved stage 1 table of
  E5, E6 and E9 from the cached partitions, and their figures redrawn. Old values:
  `outputs/1_clustering/looks/2026-12-01_go_lift_audit/go_lift_rescore/go_lift_jaccard_before.csv`. Median over 16 cohorts, old → new (GO coverage):
  Ward ρ² 0.5 / 0.7 / 0.9 2.41 / 2.19 / 1.67 → 1.79 / 1.77 / 1.64 (0.94 / 0.86 / 0.54); PC1 ρ² 2.47 / 2.20 / 1.68
  → 1.75 / 1.76 / 1.63; Ward and PC1 rules (E9) 1.72–1.79; Block co-clustering 3.80 → 1.29; Bernoulli-join
  4.16 → 1.24; Bernoulli-join - bacteria 4.10 → 1.24; Bacteria collapse 1.10 → 1.08; Random control 1.01 →
  1.00 (range 0.994–1.004). The ranking reverses: the within-bacterium agglomerations now have the most
  coherent clusters.
- GO lift values in earlier entries (E5, E6, "Choosing the merge level r", the audit above) use the old
  definition.

## 2026-12-01 Review of all metrics; set redundancy as nearest-neighbour ρ²  [decision]
- Review (evaluation-design checklist) of the 13 metrics of stages 1, 2 and 4. Kept unchanged: compression,
  RR, fidelity, genus purity (1 for within-bacterium clusters, as expected), GO lift with its coverage, the
  fold-mean Top-K AUROC (read as a check that a method does not hurt prediction), discoveries, the shuffle
  p-value and the global-null rate of ≥ 1 discovery. Not adopted: a stage 3 null-calibration metric, and RR split
  into within- and between-bacterium pairs (clusters that mix bacteria make the split arbitrary; RR already
  measures the dependence of the whole tested family).
- Decision (user, 2026-12-01):
  - Top-K and discovery redundancy are now the nearest-neighbour redundancy (NNR, defined here), with a chance
    level (`evaluation/selection.py: set_redundancy`). Before, they were the mean |Pearson r| over pairs on raw
    values, and undefined above 10,000 discoveries.
  - Reports use the fold-mean AUROC only; pooled out-of-fold AUROC, precision, recall and F1 stay in the
    tables. No code change was needed: the figures already used the fold mean.
- NNR of a chosen set $S$ of $K$ features is $\frac{1}{K} \sum_{k \in S} \max_{l \in S, l \neq k} \rho_{kl}^2$
  (Spearman): the share of a chosen feature's rank variance shared with its closest other chosen feature, 0 to 1,
  lower is better, no Identity reference.
  - Why not a mean over pairs (λ, or the redundancy rate of Zhao et al. 2010; `docs/references.md`): it dilutes
    near-duplicates. Ten duplicate pairs among 100 features are 10 of 4,950 pairs; λ of B2 below moves from
    0.99 to 1.18, NNR from 0.08 to 0.26. A λ version was implemented first the same day and replaced before
    adoption, because the question is how distinct each chosen feature is, not the dependence per pair.
  - Why not $R^2$ on all other chosen features (VIF): it is 1 once $K \ge n$, which discovery sets exceed.
  - Why $\rho^2$, not $\lvert \rho \rvert$: the scale of fidelity, λ and RR, read as shared rank variance.
  - Chance level: the same statistic after shuffling each chosen column's samples independently (same $K$, $n$
    and marginals, no dependence). It grows with $K$ (about $2 \ln K / n$), so it is reported per set.
  - Above 10,000 features: the mean over 10,000 random features (seed 42), each against the whole set, which
    keeps it unbiased.
- Mistake found: discovery redundancy was NaN for every set above 10,000 discoveries, in 30 of the 208 E9 rows
  (Identity 6, Gene collapse 6, Ward fixed 0.5 4, Bernoulli-joins 3 each, other Ward / PC1 rules 1 each) and 14 of
  the 64 E3 rows (correction under E3). Method comparisons of discovery redundancy therefore used different
  cohorts.
- Behaviour tests (`nnr_behaviour.py`, scratchpad), expected / observed:
  - B1 independent sparse columns (90% zeros, n = 100, K = 50): NNR / chance 1 ± 0.1 / 0.938 over 20
    replicates; over 200, the ratio of means is 1.007 and the difference 0.0005 ± 0.0008. Pass.
  - B2 10 exact duplicate pairs in 100 independent columns: 0.2 + 0.8 × 0.076 = 0.261 ± 0.02 / 0.261. Pass.
  - B3 Identity's 18,774 discoveries on QinJ_2012: sampled (10,000) within 2% of the exact 0.844 / at most 0.2%
    over 5 seeds. Pass.
- Recompute (`scripts/rescore_redundancy.py`): stages 1–4 refitted on the full data from the cache for E9
  (16 cohorts) and main_comparison (6 cohorts); every discovery count equals the saved one. Undefined discovery
  redundancy in E9: 67 → 37 rows (the 37 have fewer than 2 discoveries). Old tables:
  `outputs/1_clustering/looks/2026-12-01_redundancy_rescore/` (|r|) and its `lambda/` folder. Figures `redundancy_nnr_*.png`.
- E9 reading [empirical], discovery NNR, median over the cohorts where it is defined (11–14), and the median
  per-cohort difference to Identity: Identity 0.83; Gene collapse 0.80 (−0.03); Ward rules 0.66–0.67
  (−0.17 to −0.18); PC1 rules 0.64–0.65 (−0.18 to −0.19); Bernoulli-joins 0.39–0.42 (−0.39 to −0.41); Bacteria
  collapse 0.35 (−0.48). Chance 0.02–0.09. Top-K NNR at K = 50 and 100 has the same order. Every method's
  chosen features still have a close neighbour among themselves (all far above chance); the
  within-bacterium Ward / PC1 clusters remove about a fifth of Identity's, the joins across bacteria about half.
- Top-K and discovery |r| values quoted in earlier entries (E3, E4, E9) use the old definition.

## 2026-12-01 Why do discoveries stay redundant after clustering?  [exploratory]
- Question: the E9 discovery NNR of Ward / PC1 is 0.64–0.67, so a typical discovery has a partner with
  |ρ| ≈ 0.8. Is that set size, selection, or something the clustering leaves behind?
- Decomposition (QinJ_2012 and NielsenHB_2014, full data; `nnr_decompose.py`, scratchpad):
  - Not set size alone. A random set of tested features of the same size has NNR 0.29 / 0.47 (Ward fitted-fixed;
    Identity 0.69 / 0.76, Bernoulli-join 0.21 / 0.22), against 0.69 / 0.67 for the discoveries. Clustering lowers
    the dependence of the tested family, and selection then concentrates on correlated features. Discovery NNR
    still grows with set size, so methods are compared on Top-K NNR at fixed K, not on discovery NNR.
  - Selection concentrates: the 582 QinJ Ward discoveries come from 32 bacteria, 47% from 3. A discovery's ρ² with
    its own bacterium's total abundance has median 0.46 (`nnr_factor.py`).
  - The leftover redundancy is mostly within a bacterium: 70–80% of nearest neighbours share the bacterium; the
    mean largest ρ² is 0.61–0.67 with a same-bacterium discovery against 0.39–0.49 with another bacterium.
- Why the clustering did not merge them (QinJ, fitted-fixed r = 0.271; `merge_cost.py`): all same-bacterium
  pairs of discoveries with medoid ρ² > 0.5 (Ward 6,451, PC1 1,934) are pairs of non-singleton clusters (median
  sizes 17 and 22). Every one lies above the cut (median Ward height 1.52× the cut, PC1 loss 2.49× τ), and every
  one would merge at the cost scale of two single features. Derived here: Ward's height and PC1's loss grow
  with cluster size while r is calibrated on single features (stage doc, "Size consistency").
- Why Bacteria collapse does not win (E9 medians): fidelity 0.52 (a bacterium's feature explains about half of
  each gene's rank variance), RR 0.03 (bacteria co-vary in the community about as much as genes do), AUROC at
  K = 10 0.677 against 0.756 for Identity, 5.5 discoveries.
- Next: E11 tests size-consistent merge criteria.

## 2026-12-01 E11: size-consistent merging for Ward ρ² and PC1 ρ²  [experiment]
- Question: does a size-consistent merge criterion remove the leftover within-bacterium redundancy of the
  selected features without losing fidelity or prediction?
- Spec (`experiments/merge_criterion.py`; definitions in `docs/stages/1_clustering.md`, "Size consistency"):
  - Changed: the merge criterion within each bacterium, at the fitted-fixed level $r_D$ of each scope. Four
    variants: Average ρ² - bacteria (average linkage on 1 − ρ²), PC1-corr ρ² - bacteria (cost 1 − |ρ(PC1 scores)|),
    and that cost as a merge pass over the cached Ward and PC1 fitted-fixed clusters (Ward / PC1 ρ² + merge).
  - Fixed: E9 (medoid → flat → Mann-Whitney → BY 0.10; seed-42 5-fold CV, K = 1–10 and 20–100; full data, 999
    shuffles; 16 cohorts).
  - Baselines: Ward ρ² and PC1 ρ² - bacteria, fitted-fixed (the procedures modified), plus Identity, the two
    collapses and the two Bernoulli-joins for context; their rows are copied from the E9 tables, not rerun.
  - Primary metric: NNR of the full-data Top-50. Secondary: fidelity (medoid), mean fold AUROC at K = 10, RR.
  - Decision rule, per variant against its current procedure, on per-cohort differences: fixes the issue if
    the two-sided Wilcoxon signed-rank p on the Top-50 NNR difference, Holm-adjusted over the 4 variants, is
    < 0.05 and the median difference ≤ −0.05, and the guards hold (median fidelity difference ≥ −0.05, median AUROC
    difference ≥ −0.01); fixes at a cost if only the guards fail; otherwise does not fix. If any variant fixes
    the issue, the one with the largest median NNR reduction is recommended to replace its procedure.
  - Assumptions: $r_D$ (0.18–0.67) was calibrated on single-feature shuffle maxima and may over-merge with a
    size-consistent criterion in large cohorts (the fidelity guard); the variants control PC1 summaries or mean
    ρ², not the medoids that are tested; candidate pairs only (50 nearest); redundancy across bacteria untouched;
    the cohorts were explored before.
- Pre-checks: 46 unit tests pass (new: average linkage equals scipy, no pair of final average clusters above
  r², the correlation criterion equals a brute-force greedy, two large correlated blocks stay apart under Ward
  and the PC1 loss but merge under both new criteria, the merge pass rejoins split blocks). The edited Ward and
  PC1 code reproduces the cached E9 partitions on 8 JoS bacteria (999–13,133 features). All 192 base caches
  exist. Merge pass on JoS full: about 2 min each.
- Deviation (2026-12-02, user decision): PC1-corr ρ² - bacteria is dropped; Holm is over the 3 remaining
  variants. Both launches (2026-12-01 20:52 and 2026-12-02 08:35) were stopped by the 200 GB scope
  (`systemctl --user show`: Result=oom-kill, OOMPolicy=stop), each time with 18–20 PC1-corr fits running on
  5–7 GB reservations (the PC1 memory model). Check on JoS_2022's largest bacterium (53,109 features, r = 0.464):
  the loss criterion gives 6,199 clusters (largest 65, 6.5 M heap pushes, 71 s), the correlation criterion 153
  clusters (largest 52,623, i.e. 99%; 32.5 M pushes, 291 s). Started from single features it chains each bacterium
  into one cluster: a large cluster's PC1 tracks the bacterium's abundance, which correlates above r with most of
  its genes. This was seen before any decision metric. The first stop was at first wrongly blamed on the Claude
  session ending; launches now use `setsid nohup` in any case.
- Third launch (2026-12-02 09:27) crashed after 22 of 158 stage 1 tasks: `np.linalg.svd` did not converge in
  the merge pass. Fixed (exact top eigenpair from `eigh` of the smaller Gram matrix; equal to the SVD on test
  matrices; tests pass); the cached merge results compute the same quantity and stay valid.
- Result: stopped before any decision metric (user decision, 2026-12-02). No variant was evaluated.
- Why (design flaw found while running; partition sizes on the full data, from the cache):

  | Partition | JoS_2022 clusters (r = 0.464) | Biggest cluster's share of the largest bacterium | QinJ_2012 clusters (r = 0.271) | Share |
  |---|---|---|---|---|
  | Ward / PC1, fitted-fixed (current) | 108,173 / 97,915 | < 1% | 73,147 / 55,042 | ≤ 1% |
  | Average ρ² | 42,071 | 68% | 7,191 | 81% |
  | Ward / PC1 + merge | 24,081 / 23,974 | 99% | 3,140 / 3,131 | 91% |

  - Criteria on PC1 summaries are not size-consistent (derived here, under a one-factor model per bacterium,
    $u_j = \lambda_j f + \sqrt{1 - \lambda_j^2} e_j$): two single features correlate at $\lambda_j \lambda_l$,
    but a large cluster's PC1 approaches $f$ and correlates with feature $j$ at about $\lambda_j$. A feature joins
    such a cluster iff $\lvert \lambda_j \rvert \ge r$, while two single features need $\lvert \lambda_j \lambda_l
    \rvert \ge r$. The criterion becomes more lenient as clusters grow, the opposite bias to Ward, so PC1-corr and
    both merge passes chain each bacterium along its abundance factor. The plan called them size-consistent;
    that was wrong for these three. Only average linkage is size-consistent (a mean over member pairs).
  - Average linkage applies its rule as intended, but at the fitted-fixed level ($r_D^2$ = 0.07 on QinJ) the mean
    ρ² between member pairs of most of a large bacterium exceeds $r^2$: under the factor model it is about
    $\overline{\lambda^2}^2$, and the median ρ² of a discovery with its bacterium's total was 0.46.
- Conclusion: the size dependence of Ward and PC1 is real, but at the fitted-fixed level a size-consistent
  criterion collapses most of a large bacterium, close to Bacteria collapse (fidelity 0.52 in E9). $r_D$ is
  calibrated on chance correlations between single features and says nothing about when merging along the
  shared abundance factor stops being useful. The merge level is the open question, not the linkage alone.
- Code kept for the record: `AverageLinkage`, `CorrelationJoin`, `ClusterMerge` in
  `methods/clustering/agglomerative.py`, with unit tests; `experiments/merge_criterion.py`. Cached partitions:
  `cache/clustering/<dataset>/<scope>/{AverageLinkage,ClusterMerge,CorrelationJoin}-*`.
- Decision: E11 stopped; next step to be chosen.

## 2026-12-02 Merge criterion and merge level: Ward vs average linkage across r  [exploratory]
- Why (brainstorm, derived here and checked on simulated data, n = 20,000): along one shared factor, Ward and the
  PC1 loss behave like the single-feature rule (merge iff ρ ≥ r) at any cluster size; between two internally
  tight modules of harmonic size h, Ward merges only if c² ≥ 1 − (1 − r²)/h, so no level r ∈ [0, 1] merges them
  unless c² ≥ 1 − 1/h (simulated: c = 0.96 not merged at r = 0, c = 0.985 merged). The level alone cannot remove
  the size penalty; average linkage (a mean over member pairs) is consistent in both structures; $r_D$ is a chance
  level, not a redundancy level.
- Look (`merge_level_look.py`, `merge_level_plot.py`, scratchpad): JoS_2022 and QinJ_2012, full data, Ward and
  average linkage cut at r = 0.3–0.9 and r_D, with Identity, Bacteria collapse, Bernoulli-join and PC1
  fitted-fixed as references; medoid; Top-50 NNR, fidelity, RR, compression, BY discoveries, AUROC at K = 10
  (shortcut: partitions and medoids from all samples, label-free; ranking and model per fold). Ward at r_D
  reproduces the cached E9 partition on both cohorts. Table and figure: `outputs/1_clustering/looks/2026-12-02_merge_level_look/`.
- Reading at matched fidelity ≈ 0.80:

  | Partition | Fidelity | Clusters / features | Largest cluster | Top-50 NNR | RR | Discoveries | AUROC K = 10 |
  |---|---|---|---|---|---|---|---|
  | JoS, Ward r = r_D = 0.464 (current) | 0.803 | 0.192 | 854 | 0.789 | 0.486 | 104 | 0.734 |
  | JoS, average r = 0.7 | 0.801 | 0.250 | 10,561 | 0.482 | 0.634 | 47 | 0.740 |
  | QinJ, Ward r = 0.5 (r_D = 0.271: fidelity 0.774, NNR 0.765) | 0.807 | 0.142 | 1,507 | 0.706 | 0.368 | 748 | 0.627 |
  | QinJ, average r = 0.7 | 0.804 | 0.177 | 19,595 | 0.384 | 0.349 | 200 | 0.640 |

  - Level alone (Ward across r): Top-50 NNR stays at 0.74–0.79 (JoS) and 0.65–0.77 (QinJ) at every level. Drop as
    a fix for redundancy.
  - Criterion and level (average linkage across r): at equal fidelity its Top-50 NNR is about 0.3 lower, with as
    many or slightly more clusters (the compression-fidelity curves nearly coincide). It concentrates
    the correlated features into a few large clusters (10–20k features at r = 0.7) and keeps the rest finer.
    Keep: needs an experiment.
  - Matched fidelity as the comparison (#5): informative, and at matched fidelity the two criteria also have
    nearly matched compression. Keep for the experiment design.
  - Average linkage at r = 0.7 (ρ² ≈ 0.5, a redundancy level fixed by meaning) gives fidelity 0.80 in both
    cohorts, the current Ward level. Discoveries fall at matched fidelity (fewer, less redundant clusters);
    AUROC shows no clear pattern (noisy, shortcut).
  - Biggest caveat: fidelity is a mean; members of the 10–20k-feature clusters may be poorly represented
    individually.
- Follow-up, per-feature fidelity (`fidelity_distribution.py`, scratchpad; `fidelity_<dataset>.csv`): the caveat does
  not hold. Average r = 0.7 puts 40% (JoS) and 53% (QinJ) of the features in clusters above 1,000, whose members
  have fidelity mean 0.77–0.79, 10th percentile 0.60–0.61, 1–2% below 0.5 (the largest clusters: mean 0.66–0.72,
  10th percentile 0.55–0.58). Over all features, average linkage has the better worst case: 10th percentile 0.58
  against 0.50–0.55 for Ward, and 1.4–1.8% of the features below 0.5 against 7–10% (Ward's weak members are in clusters
  of 2–20; its large clusters are near-duplicate blocks, fidelity about 1). No feature is below 0.25 in either.
- Next: E11b, average linkage at r = 0.7 (fixed by meaning) against Ward fitted-fixed on 16 cohorts, compared at
  matched fidelity, with the trade-off curves as a secondary output.

## 2026-12-02 E11b: average linkage at a redundancy level against the current Ward and PC1  [experiment]
- Question: does average linkage on 1 − ρ² at r = 0.7 give less redundant selected features than the current Ward
  and PC1 fitted-fixed procedures, without losing fidelity (mean or worst case) or prediction?
- Spec (`experiments/average_linkage.py`):
  - Changed: the stage 1 procedure, one new method "Average ρ² - bacteria, r = 0.7": two clusters of one
    bacterium merge iff the mean ρ² between their members is at least 0.49. The level is fixed by meaning (members
    share about half their rank variance), not by chance shuffles.
  - Fixed: E9 (medoid → flat → Mann-Whitney → BY 0.10; seed-42 5-fold CV, K = 1–10 and 20–100; full data, 999
    shuffles; within bacteria).
  - Baselines: Ward ρ² and PC1 ρ² - bacteria, fitted-fixed (the comparisons); Identity, the two collapses and the two
    Bernoulli-joins for context. Their rows are copied from the E9 tables; the stage 1 metrics of the two
    comparisons are recomputed from the cache for the new fidelity 10th percentile.
  - Data: 16 cohorts. JoS_2022 and QinJ_2012 chose r = 0.7 (exploratory look above), so they are reported but the
    decision uses the other 14.
  - Primary: full-data Top-50 NNR. Secondary: mean fidelity, fidelity 10th percentile (new: per-feature ρ² with its
    own cluster feature, `evaluation/clustering.py: feature_fidelity`), mean fold AUROC at K = 10.
  - Decision rule, per reference (Ward, PC1 fitted-fixed), per-cohort differences over the 14 decision cohorts:
    better if the two-sided Wilcoxon signed-rank p on the Top-50 NNR difference, Holm-adjusted over the 2
    references, is < 0.05 and the median difference ≤ −0.05, and the median differences of mean fidelity and of
    its 10th percentile are ≥ −0.05 and of AUROC ≥ −0.01; better on redundancy at a cost if only a guard fails;
    otherwise not better.
  - Secondary output (descriptive): full-data trade-off curves per cohort, Ward and average linkage cut at
    r = 0.3–0.9 (Ward also at r_D), with fidelity (mean, 10th percentile), Top-50 NNR, RR, compression and
    discoveries; no AUROC (it would need fold refits per level).
  - Assumptions: a fixed level means the same in every cohort (the upward bias of sample ρ², about 1/(n − 1), is
    small here); medoids are tested; redundancy between bacteria is not addressed; the 14 cohorts were explored in
    E9, but the level was not tuned on them.
- Pre-checks: 46 tests pass (new: per-feature fidelity against a feature loop). Curve task on YeZ_2018: 7.1 min,
  one ringed point per criterion. No pilot (user decision).
- Ran: 2026-12-02, 1 h 30 min (`--processes 24`, log `outputs/1_clustering/E11b_average_linkage/logs/2026-12-02_113607.log`), no
  oom-kill, largest task peak 31 GB, no task above its memory reservation. Checks: the copied baseline rows equal
  the E9 tables; the recomputed Ward / PC1 stage 1 metrics equal E9; the ringed curve points equal the stage 1 tables.
- Result (`outputs/1_clustering/E11b_average_linkage/tables/decision.csv`, medians of per-cohort differences, average minus reference,
  14 decision cohorts):

  | Reference | Top-50 NNR | Wilcoxon p (Holm) | Fidelity | Fidelity q10 | AUROC K = 10 | Verdict |
  |---|---|---|---|---|---|---|
  | Ward ρ² fitted-fixed | −0.201 | 0.0002 | +0.003 | +0.066 | −0.004 | better |
  | PC1 ρ² fitted-fixed | −0.211 | 0.0002 | +0.011 | +0.075 | +0.002 | better |

  - Top-50 NNR is lower than both references in all 14 cohorts (against Ward −0.41 to −0.02; medians over 16
    cohorts 0.43 against 0.65 and 0.64; chance 0.01–0.09). The two development cohorts agree (JoS 0.48 against
    0.79, QinJ 0.38 against 0.77).
  - Matched fidelity (trade-off curves, descriptive): at the average-linkage fidelity, Ward's Top-50 NNR is higher by a
    median of 0.24; no Ward level from 0.3 to 0.9 brings the median NNR below 0.64. The gain is the criterion, not
    the level.
  - Secondary, descriptive: compression 0.17 against 0.135 (Ward) and 0.12 (PC1), so more clusters are tested;
    RR 0.43 against 0.38 and 0.42; the largest cluster is large (median 11,000 features at r = 0.7) yet the
    fidelity 10th percentile is the best (0.59 against 0.51 and 0.50). Discoveries fall in 10 cohorts and rise in
    4 (MetaCardis 37,138 against 8,635 under Ward; JieZ, NielsenHB, WirbelJ). Discovery NNR is lower in every
    cohort with ≥ 2 discoveries. AUROC: three cohorts lose ≥ 0.05 against Ward (HMP −0.065, LiJ −0.054,
    NielsenHB −0.050), the median is unchanged. Null rate ≤ 0.074, shuffle p ≤ 0.05 in 13 of 16 cohorts
    (Ward: 14).
- Answer: yes. By the pre-set rule average linkage at r = 0.7 is better than both current procedures: the
  selected features are clearly less redundant, and mean and worst-case fidelity and median AUROC are kept.
- Not shown: whether the less redundant discoveries are more often true (no ground truth); redundancy between
  bacteria; whether r = 0.7 is the best level (the curves show a monotone trade-off, not an optimum); the cohorts
  were seen in E9.
- Decision (user, 2026-12-03): Average ρ² - bacteria at r = 0.7 is the default stage 1 procedure. The other procedures
  stay in the comparisons.

## 2026-12-02 E12: shortlist of methods, best AUROC over K, one NNR figure  [engineering]
- Decisions (user, 2026-12-02):
  - Comparisons now show six methods: Identity, Bacteria collapse, Gene collapse, Bernoulli-join - bacteria, Ward
    ρ² fitted-fixed and Average ρ² r = 0.7. Bernoulli-join and PC1 ρ² are left out for now, because they behave like
    Bernoulli-join - bacteria and Ward ρ². Their code stays.
  - Genus purity is removed: it is 1 for every within-bacterium partition, so it does not separate them. Earlier
    tables keep the column.
  - Figures: the per-cohort AUROC difference figure at K = 10 is removed, because a fixed K is arbitrary. The
    discovery NNR figure and the per-cohort NNR grid are removed. One NNR figure remains: Top-K NNR against K, with the
    median over cohorts, the quartiles and the chance level.
- New prediction summary: CV AUROC with K chosen on held-out folds (`evaluation/selection.py: held_out_k_auroc`).
  - **Definition:** for each fold, K is the candidate with the highest mean AUROC over the other 4 folds (ties go to
    the smaller K). That K's AUROC on the fold is kept, and the result is the mean over the 5 folds.
  - **Use:** drawn per method across cohorts, with the paired difference to Identity (`AUC_selected_k.png`), and
    used as the AUROC panel of `pipeline_summary.png`. The E11b decision still uses K = 10.
  - **History:** the maximum over K was implemented first the same day and replaced before adoption (user decision),
    because it is optimistic.
  - **Candidates K ∈ {2, 5, 10, 20, 50, 100}** (E11b tables, 6 methods × 16 cohorts). Over all 19 K values the best
    K spreads from 2 to 100: small cohorts peak at K = 2–6 and large ones at 40–100. The grid is about log-spaced over
    that range, and its maximum is on average 0.007 below the maximum over all 19 K values ({5, 10, 20, 50}: 0.016).
  - **Optimism removed:** the maximum over the grid is on average 0.025 above the held-out choice (all 19 K values:
    0.031), the same size as the differences between methods. With the maximum, the median difference of Average ρ²
    to Identity also depended on the grid: −0.019 with {5, 10, 20, 50}, −0.001 once K = 100 is included.
  - **Not fully nested:** a fold's own AUROC never chooses its K, but the other folds' models were trained on rows
    that include that fold. True nested CV would need refits inside every training set.
  - **Unit test:** a brute-force fold loop on a tiny table.
- Reading (`outputs/1_clustering/E12_method_shortlist/`, descriptive):
  - Median AUROC with the held-out K: Average 0.786, Ward 0.763, Identity 0.759, Gene collapse 0.759,
    Bernoulli-join - bacteria 0.755, Bacteria collapse 0.718. The chosen K spreads over the whole grid (median per
    cohort and method: 2 in 13 cases, 100 in 22).
  - Median difference to Identity, with the number of cohorts above Identity:

    | Method | Median difference to Identity | Cohorts above Identity (of 16) |
    |---|---|---|
    | Average ρ² r = 0.7 | −0.006 | 6 |
    | Gene collapse | −0.007 | 5 |
    | Ward ρ² fitted-fixed | −0.017 | 6 |
    | Bernoulli-join - bacteria | −0.032 | 6 |
    | Bacteria collapse | −0.046 | 3 |

  - No method predicts better than Identity. Bacteria collapse is clearly worse.
  - GO lift (medoid, mean over cohorts): 1.51 for Average against 1.77 for Ward.
- Code: `experiments/method_shortlist.py` copies the six methods' rows of the E11b tables and draws the figures, with
  no fitting (30 s). 47 tests pass.

## 2026-12-02 Why is GO lift lower for average linkage than for Ward?  [exploratory]
- Gap (E11b, medoid): average r = 0.7 has GO lift 1.37–1.66 against 1.58–1.99 for Ward fitted-fixed, lower in all 16
  cohorts, with lower GO coverage (0.71–0.95 against 0.90–0.98).
- Looks on JoS_2022 and QinJ_2012, full data, cached partitions, go_lift sampling (`go_lift_gap.py`, scratchpad;
  tables `outputs/1_clustering/looks/2026-12-02_go_lift_gap/`). The recomputed overall lifts equal the logged ones.
  - **Size dilution (look 1):** keep, it explains most of the gap. At equal cluster size, average linkage's clusters
    are as coherent as Ward's or more:
    - 6–20 members: 2.48 against 1.59 (JoS), 3.78 against 2.51 (QinJ);
    - 21–100 members: 1.90 against 1.36, 2.74 against 1.45.

    But 57% (JoS) and 70% (QinJ) of its scored features lie in clusters of more than 1,000 features, whose lift is
    1.01–1.04. A random pair of genes from one bacterium scores 1.08, so these clusters are functionally random
    within their bacterium. Ward has almost no feature in such clusters (0–0.4%).
  - **Merges join unrelated blocks (look 2):** keep, this is the mechanism. Within an average-linkage cluster, pairs
    that Ward also puts together score 3.2–3.9; pairs in different Ward clusters score 1.14–1.17, close to random
    within the bacterium. In the clusters above 1,000 features, 94–97% of the pairs span different Ward clusters
    (lift 1.01–1.04). Reading (conjecture): average linkage merges Ward's functional blocks along the bacterium's
    shared abundance factor.
  - **Coverage (look 3):** keep as a minor part, about a third of the gap. On the features both partitions score
    (92% of Ward's), the gap is 1.67 against 1.48 (JoS) and 1.89 against 1.67 (QinJ). The 23k / 31k features
    only Ward scores (left unscored by average linkage at r = 0.7) have lift 2.9–3.1.
- Biggest caveat: two cohorts, and only GO similarity as the measure of function.
- **Where the selected features come from** (all 16 cohorts, full data, cached partitions; `selected_cluster_sizes.py`,
  scratchpad; table `outputs/1_clustering/looks/2026-12-02_selected_cluster_sizes/`; the recomputed discovery counts equal E11b and E9).
  Keep: the GO-lift gap barely reaches the pipeline output.
  - **Clusters above 1,000 features:** 75–208 per cohort, 0.1–0.2% of the tested columns. They give 0 of the Top-50 in
    11 of 16 cohorts, at most 8 of 50 (QinN_2014), and at most 2% of the discoveries.
  - **Average linkage's selected features are mostly singletons** (median 54% of the Top-50, 61% of the
    discoveries) and clusters of 2–20 (42%, 36%). Its tested family is 54–88% singletons (Ward: 3–27%).
  - **Ward's selected features** come from clusters of 2–20 (median 84% of the Top-50, 81% of the discoveries) and of
    21–1,000 (11%, 17%), almost never from singletons.
  - Reading (derived here): a singleton of average linkage has ρ² < 0.49 with every other singleton of its bacterium,
    and mean ρ² < 0.49 with every cluster. This lowers the Top-50 NNR by construction.
  - **MetaCardis_2020_a (discoveries 37,138 against 8,635):** average linkage tests 3.7 times more columns (88%
    singletons) at a similar discovered share (22% against 19%). Both sets of discoveries represent 25% of the raw
    features. Across the cohorts with many discoveries, both partitions cover similar shares of the raw features
    (for example QinN 0.36 against 0.37, JieZ 0.14 against 0.15).
  - **Base rate** (2026-12-03, same table, no refit): the shares above follow the composition of the tested family.
    Per tested column the selection rate rises with cluster size in both partitions (pooled observed / expected
    counts over 16 cohorts, Top-50 / discoveries):

    | Cluster size | Average | Ward |
    |---|---|---|
    | 1 | 0.8 / 0.9 | 0.3 / 0.2 |
    | 2–20 | 1.4 / 1.2 | 0.9 / 1.0 |
    | 21–1,000 | 1.8 / 1.4 | 3.7 / 1.9 |
    | > 1,000 | 13 / 2.6 (14 Top-50 picks against 1.1 expected, from 5 cohorts) | none tested |

    Reading: "small clusters are picked" is composition; singletons are the least productive tests. Why the rate
    rises with size (test power and prevalence, bacterium, a shared-factor signal, or masking inside large clusters)
    is not looked at yet.

## 2026-12-03 Stage 2 design: three groups of selection criteria  [decision]
- Decisions (user, 2026-12-03): stages 2 and 3 are designed together. Selection criteria fall into three groups:
  marginal dependence, conditional dependence given other features, and prediction quality. Group 1 comes first.
- Requirements for their evaluation metrics: no multiple-testing correction (discoveries favour small feature sets),
  computed over the whole feature set of each clustering method, and comparable across cohorts. Definitions:
  `docs/stages/2_selection.md`.

## 2026-12-03 E13: marginal effect statistics and their feature-set summaries  [experiment]
- Question: which marginal effect statistics carry information beyond the AUROC effect, and how do the feature-set
  summaries (signal density, concentration, non-null share) describe the 6 shortlisted methods and the 16 cohorts?
- Spec (`experiments/marginal_summaries.py`; definitions in `docs/stages/2_selection.md`):
  - Changed: the per-feature statistic, six levels: AUROC effect (baseline, equivalent to today's Mann-Whitney
    evidence), presence effect, abundance-when-present effect, balanced information (zero / low / high bins), KS
    distance, upper-tail effect.
  - Fixed: full data, prevalence filter, medoid aggregation; the E12 shortlist (Identity, Bacteria collapse, Gene
    collapse, Bernoulli-join - bacteria, Ward ρ² fitted-fixed, Average ρ² r = 0.7) from cached partitions.
    B = 20 label permutations (seed 42), the same for every method and statistic, plus one more permutation used
    as fake real labels (null check).
  - Metrics per cohort × method × statistic: signal density Δ with its null SD, concentration C(q) at q = 0.1%, 1%,
    10%, non-null share 1 − π̂0. Secondary: per-feature Spearman agreement between statistics (median over
    cohorts, Average method); the null check's density in null-SD units.
  - Decision rule (which statistics to keep), in the order above: keep a statistic if (a) the null check is within
    ±2 null SD in ≥ 15 of 16 cohorts (Average method), and (b) its median Spearman agreement with every statistic
    already kept is < 0.8. Comparisons of methods and cohorts are descriptive, without tests.
  - Sanity check: KarlssonFH_2013 and YeZ_2018 (no discoveries under any method, E9) should have the lowest AUROC
    density (Average method); reported either way.
  - Assumptions: permutation centring removes each statistic's null bias at its own n (only approximately under the
    alternative, for the non-linear KS and information); medoid columns are raw features; 20 permutations suffice
    for means over thousands of columns.
  - Runtime: unknown; pilot on JoS_2022 and QinJ_2012 first.
- Pre-checks: 52 tests pass (new: every statistic and p-value against scipy on toy data, label batches against single
  calls, summaries by hand).
- Pilot (2026-12-03, JoS_2022 and QinJ_2012, 2 processes): 13–138 s per method and cohort, about 9 min in all. The
  column counts of all 12 feature sets equal E11b's `tested_features`. Null check within ±2 null SD in 71 of 72 rows
  (QinJ Bacteria collapse, upper tail: −2.5). Found: the KS non-null share is 0 everywhere, because the asymptotic KS
  p-value is very conservative for columns with many zeros (p > 0.5 for almost all columns, so π̂0 is capped at 1).
  Not a bug (the formula matches scipy); the KS non-null share is uninformative, while its density and concentration
  are permutation-centred and unaffected. No change to the spec.
- Full run: launched 2026-12-03 16:59 by the user's go-ahead, before the pilot report (log
  `outputs/2_selection/E13_marginal_summaries/logs/2026-12-03_165905.log`), about 18 min.
- Figure change (2026-12-04, user request, descriptive only): the per-cohort density figure was hard to read and is
  replaced by `effect_distributions.png`, the share of features with effect ≥ t per method, all cohorts weighted
  equally, real and permuted labels. It needed the per-feature distributions, so E13 was rerun with histograms of
  every statistic (`tables/effect_histograms.csv.gz`; 40 log bins per decade; the permuted histogram is the mean
  over the 20 permutations). The rerun reproduced `set_summaries.csv` exactly.

## 2026-12-06 Does clustering make stronger features?  [exploratory]
- Question (user): in E13 the three baselines have the fattest effect tails. Is the evaluation faulty, or does the
  clustering not strengthen the features?
- Reading of E13: every E13 method uses medoid aggregation, so each column is one raw feature and the clustering
  only chooses which raw columns remain. A per-column distribution over a whole feature set also counts redundant
  copies of strong features, so removing copies thins its tail by construction. It measures the strength of a
  typical column, not whether clustering strengthens features. Known: a label-free transformation cannot add
  information about y to the feature set as a whole (data processing inequality); it can only concentrate it into
  fewer, stronger columns.
- Look (`representation_gain.py`, scratchpad; `outputs/2_selection/looks/2026-12-06_representation_gain/`): JoS_2022 and QinJ_2012, full
  data, Average r = 0.7. For every raw feature in a cluster of ≥ 2, the excess effect (real minus one label
  permutation, each raw feature counted once) of the feature itself, of its cluster's medoid and of its cluster's
  mean:

  | Cluster size | AUROC effect, own / medoid / mean (JoS) | (QinJ) | Balanced information (JoS) | (QinJ) |
  |---|---|---|---|---|
  | 2–20 | 0.00093 / 0.00096 / 0.00121 | 0.00036 / 0.00036 / 0.00051 | 0.0026 / 0.0027 / 0.0031 | 0.0013 / 0.0012 / 0.0016 |
  | 21–1,000 | 0.00088 / 0.00099 / 0.00121 | 0.00065 / 0.00072 / 0.00123 | 0.0025 / 0.0026 / 0.0038 | 0.0020 / 0.0023 / 0.0030 |
  | > 1,000 | 0.00196 / 0.00228 / 0.00221 | 0.00097 / 0.00107 / 0.00151 | 0.0049 / 0.0062 / 0.0031 | 0.0026 / 0.0029 / 0.0031 |

  - Medoid: about equal to the members (+0–16%). Keep as the explanation of the E13 picture.
  - Mean: the AUROC effect rises by 30–90% over the members in clusters of 2–1,000, and the information by 15–50%.
    In clusters above 1,000 the gain is smaller (AUROC +13% JoS, +56% QinJ) and the JoS information falls (0.0049
    to 0.0031). These clusters join unrelated functional blocks (GO-lift entry above), and their mean is dense, so
    presence differences disappear. Needs an experiment.
- Biggest caveat: two cohorts and one permutation as the null reference.
- Reading: the evaluation is not wrong, but it answers another question; the clustering does strengthen features
  when the aggregation averages.

## 2026-12-06 E14: representation gain, medoid against mean  [experiment]
- Question: for each clustering method, is the column that represents a raw feature more strongly associated with y
  than the raw feature itself, and is the mean a stronger representative than the medoid?
- Spec (`experiments/representation_gain.py`; approved 2026-12-06):
  - Changed: the aggregation, medoid against mean (of raw values), for Bacteria collapse, Gene collapse,
    Bernoulli-join - bacteria, Ward ρ² fitted-fixed and Average ρ² r = 0.7. The raw features (Identity) are the
    reference.
  - Fixed: full data, prevalence filter, cached partitions, the E13 statistics code, the 20 E13 label permutations.
  - Metric (`evaluation/selection.py: representation_gain`): over the raw features J in clusters of ≥ 2 members, each
    counted once, the excess over the permutations of the mean effect of the features themselves (Δ_own) and of
    their representing columns (Δ_rep); gain D = Δ_rep − Δ_own; relative gain Δ_rep / Δ_own − 1, only where Δ_own
    is above 2 null SD.
  - Primary: per-cohort D of the AUROC effect. Secondary: D of the balanced information; D by cluster size (2–20,
    21–1,000, > 1,000); the E13 per-column summaries of both aggregations.
  - Decision rule, per method on the 14 cohorts other than JoS_2022 and QinJ_2012 (which motivated the question;
    reported only), two-sided Wilcoxon signed-rank, Holm over the 5 methods: the mean strengthens if D_mean > 0
    with p < 0.05 and median relative gain ≥ +10%; the mean beats the medoid if D_mean − D_medoid > 0 with p < 0.05
    and median (Δ_rep,mean − Δ_rep,medoid) / Δ_own ≥ +10%. Otherwise no clear gain.
  - Assumptions: rank- and bin-based statistics compare fairly between raw and cluster features; centring on the
    same permutations removes their different noise floors; the mean of raw relative abundances weights members by
    abundance; cohorts are independent units; the 14 cohorts were seen in E9 and E13.
  - Runtime: about 10–15 min (two statistics, no KS); check on JoS_2022 first (Average numbers close to the
    2026-12-06 look, which used one permutation), then the full run.
- Pre-checks: 54 tests pass (new: the gain against a feature loop; KS can be skipped without changing the others).
  JoS_2022 check (151 s): raw-feature counts per size bin equal the look; AUROC excess within one null SD of it.
- Ran: 2026-12-06, 16 cohorts, 19 min (log `outputs/2_selection/E14_representation_gain/logs/2026-12-06_114041.log`), no deviation.
- Result (`outputs/2_selection/E14_representation_gain/tables/decision.csv`; 14 decision cohorts, 12 with own excess above 2 null SD;
  AUROC effect, raw features in clusters of ≥ 2):

  | Method | Median relative gain, mean | Wilcoxon p (Holm) | Medoid | Mean − medoid (Holm p) | Verdict |
  |---|---|---|---|---|---|
  | Average ρ² r = 0.7 | +0.67 | 0.0006 | +0.11 | +0.57 (0.0010) | strengthens; beats medoid |
  | Ward ρ² fitted-fixed | +0.41 | 0.0006 | +0.06 | +0.36 (0.0006) | strengthens; beats medoid |
  | Bernoulli-join - bacteria | +0.98 | 0.0024 | +0.24 | +0.71 (0.0026) | strengthens; beats medoid |
  | Gene collapse | +0.37 | 0.0007 | +0.09 | +0.28 (0.0026) | strengthens; beats medoid |
  | Bacteria collapse | +1.30 | 0.0024 | +0.77 | +0.65 (0.0067) | strengthens; beats medoid |

  - The gain is positive in 13–14 of 14 cohorts for every method. The medoid also gains a little (+6% to +24%,
    Bacteria collapse +77%): the central member is stronger than the average member.
  - Balanced information (secondary): mean gains +0.31 to +0.91, except Gene collapse (+0.06, positive in 8 of 14).
  - By size (secondary, AUROC, mean): Average +0.55 (2–20), +0.96 (21–1,000), +0.67 (> 1,000); Ward +0.58, +0.28,
    −0.04 (> 1,000: 3 cohorts with signal). Information in Average's > 1,000 clusters: +0.44, so the JoS loss (−0.18)
    was not typical. Gene collapse information in 21–1,000 clusters: −0.13.
  - Development cohorts: QinJ agrees (Average +0.60 mean against +0.12 medoid); JoS does not (+0.13 against +0.14;
    information −0.18 against +0.18).
  - Per-column summaries of the sets (secondary, medians over cohorts): the mean raises the AUROC density for every
    method (Ward 0.00104 to 0.00172, Average 0.00103 to 0.00110, Bacteria collapse 0.00162 to 0.00252) and leaves
    concentration and the non-null share nearly unchanged.
- Answer: yes. With the mean, the column that stands for a raw feature is clearly more strongly associated with y
  than the feature itself, for every method, and clearly more than with the medoid. With the medoid it is only a
  little stronger.
- What this does not show: that the feature set holds more information (it cannot) or predicts better (E10 pilot
  inconclusive); that tests on mean columns stay valid or gain power (FDR needs the simulator); the gain is against
  the average member, not the best one; raw features in large clusters dominate the average.
- Decision (user, 2026-12-06): the mean is the default aggregation from now on. `Method` already defaults to
  `mean`; experiments up to E14 pin `medoid` explicitly and are left unchanged, so their logged tables stay
  reproducible.
- Correction (2026-12-06): D favours large clusters in two ways. Each raw feature counts once, so a column with m
  members counts m times; and a cluster's own gain grows with its size and looseness, because averaging more,
  weakly correlated members removes more noise (a one-factor model gives the relative gain as a ratio of
  Spearman–Brown reliabilities; checked on simulated clusters). Comparing methods by D is therefore not valid.
  Mean against medoid within one method stays valid (same clusters).

## 2026-12-06 E14b: representation gain with each cluster counted once  [experiment]
- Question: with each cluster counted once (D''), does the mean still strengthen the features and beat the medoid?
- Spec (user request after seeing E14; a new analysis, not a revision of E14): the same run and decision rule as E14,
  with D'' in place of D:
  D'' = (1/K) Σ_k [ s̃(z_k) − (1/m_k) Σ_{j ∈ C_k} s̃(x_j) ], K the clusters with ≥ 2 members, m_k the members of
  cluster k, s̃ the effect minus its mean over the permutations. It removes the weighting by cluster size; the
  growth of each cluster's own gain with size remains.
- Code: `representation_gain(..., per_cluster=True)`; `experiments/representation_gain.py` now writes both weightings
  (column `weighting`) and both decision tables. The rerun must reproduce the E14 rows exactly.
- Ran: 2026-12-06, 16 cohorts, 20 min (log `outputs/2_selection/E14_representation_gain/logs/2026-12-06_124659.log`). The 1,200 E14
  rows are reproduced (largest difference 3e-14). 55 tests pass (new: D'' against a per-cluster loop).
- Result (`tables/decision.csv`, weighting = cluster; 14 decision cohorts; AUROC effect; median relative gain, Holm p):

  | Method | Clusters (median) | Mean, D'' | Medoid, D'' | Mean − medoid | E14 mean, D |
  |---|---|---|---|---|---|
  | Bacteria collapse | 212 | +1.21 (0.0006) | +0.51 | +0.72 (0.0006) | +1.30 |
  | Ward ρ² fitted-fixed | 79,509 | +0.53 (0.0006) | +0.08 | +0.48 (0.0006) | +0.41 |
  | Average ρ² r = 0.7 | 38,860 | +0.47 (0.0006) | +0.04 | +0.42 (0.0006) | +0.67 |
  | Bernoulli-join - bacteria | 9,816 | +0.46 (0.0006) | +0.05 | +0.41 (0.0006) | +0.98 |
  | Gene collapse | 108,736 | +0.31 (0.0012) | +0.12 | +0.25 (0.0006) | +0.37 |

  - By the same rule the mean strengthens and beats the medoid for every method; the gain is positive in 12–14 of 14
    cohorts.
  - Counting clusters once lowers the methods whose gain came from a few very large clusters (Bernoulli-join
    +0.98 to +0.46, Average +0.67 to +0.47) and raises Ward (+0.41 to +0.53). Bacteria collapse stays first: all
    of its clusters are whole bacteria.
  - By size (mean, AUROC): no consistent size effect. Most methods gain more in clusters of 21–1,000 than of 2–20
    (Average +0.44 to +1.03, Bernoulli-join +0.38 to +1.73), but less above 1,000 (Average +0.70), and Ward falls
    with size (+0.55, +0.41, −0.02). Corrected 2026-12-06: an earlier version of this entry said the gain still rises
    with size; the bins do not show that.
  - Balanced information (cluster weighting, mean): +0.08 (Gene collapse) to +0.68 (Bacteria collapse).
- Answer: the mean strengthens the features with either weighting. The ranking of methods by gain changes with the
  weighting. With D'' it does not follow cluster size: Ward (smaller clusters) is above Average and
  Bernoulli-join. Only Bacteria collapse stands out, and whether that comes from size or from how loosely a whole
  bacterium's genes correlate is not separated.
- Decision: (pending, user)

## 2026-12-06 E15: eight feature–target metrics across the three groups  [experiment, descriptive]
- Question: how do the six feature sets compare on eight feature–target metrics from different families, and which
  metrics order the methods alike?
- Design history (user, 2026-12-06): after a literature search (`docs/references.md`, "Feature–outcome dependence
  measures") the metrics were chosen one per family; KS and presence (follow the AUROC effect, E13), the joint
  information of a greedy set (expected to follow CV AUROC) and the drop-one contribution (overlaps interaction
  information) were removed as redundant.
- Spec (`experiments/feature_target_measures.py`; definitions in `docs/stages/2_selection.md`):
  - Feature sets: the E12 shortlist with mean aggregation, partitions from the cache.
  - Metrics (one number per cohort and method). All samples: (1) AUROC effect density, (2) balanced information
    density, (3) concentration C(1%) of the AUROC effect, each centred on 20 permutations; (4) interaction
    information among today's Top-10 (Mann-Whitney order), 20 permutations; (5) ReliefF density (k = 10, ranks),
    5 permutations; (6) FOCI count from the top 200 columns, 10 permutations. Seed-42 5-fold CV: (7) CV AUROC of the
    Top-K with K chosen on held-out folds from {2, 5, 10, 20, 50, 100}; (8) CV AUROC of the model on the whole set.
  - Permutations: `rng(42)`, the first skipped, so they equal E13's.
  - Summaries: median per method; median paired difference to Identity, cohorts above it, Wilcoxon p (descriptive).
  - Agreement rule (fixed before running): in each cohort, Spearman between two metrics over the six methods,
    median over cohorts; ≥ 0.8 means interchangeable; per group, recommend the simplest metric not interchangeable
    with another group's.
  - Figures: `metrics_boxplots.png` (one panel per metric, methods on x, cohorts as points), `metric_agreement.png`.
  - Assumptions: ranks make ReliefF and FOCI insensitive to abundance scale; the bins are coarse but label-free;
    FOCI depends on n, so its count compares methods within a cohort; 5–20 permutations suffice for set-level
    means; cohorts were seen before.
  - Runtime: about 1–1.5 h expected; pilot on JoS_2022 and QinJ_2012 first. Pilot checks: metrics 1–2 equal E14's
    mean-set summaries; Identity's metric 7 equals E12.
- Pre-checks: 59 tests pass (new: interaction information against counting, a duplicated column gives −I(z; y);
  ReliefF against a neighbour loop; T_n against a loop; FOCI picks two signals and skips a duplicate). ReliefF
  distances on ranks tie, so tie-breaking was made explicit (lower sample index first).
- Pilot (2026-12-06, JoS_2022 and QinJ_2012, 2 processes; log `logs/2026-12-06_152743.log`): 6 and 22 min per cohort
  (QinJ: Identity all-sample metrics 7 min, CV 8 min).
  - Reproductions exact: metrics 1–2 equal E14's mean-set densities (10 rows, difference 0); Identity's metric 7
    equals E12's held-out-K AUROC (0.786 JoS, 0.623 QinJ).
  - Interaction information is negative for every method except Bacteria collapse (−0.04 to −0.01 against null SD
    0.003–0.014): today's top columns repeat each other. ReliefF density is clearly above its null (0.0012–0.0040,
    null SD ≤ 0.0007).
  - Found: the FOCI count does not separate from its null. On permuted labels FOCI picks 2.9–6.5 columns on average
    (null SD 2–5), as many as on the real labels (1–8). Screening the top 200 on the same labels gives FOCI spurious
    candidates under the null, and with n = 156–363 the coefficient is noisy; on the real labels the top 200 repeat
    each other, so FOCI stops early. The metric is not changed without the user's decision.
- Deviation (user decision, 2026-12-06): the FOCI count is dropped; E15 runs the other seven metrics. Interaction
  information already covers what the count measured here (redundancy among the top columns). `foci` and
  `azadkia_chatterjee` stay in `methods/selection.py` with their tests. The agreement rule and everything else are
  unchanged.
- Ran: 2026-12-06, 16 cohorts, 53 min (log `logs/2026-12-06_160546.log`; longest cohorts JieZ 34 min, YachidaS and
  MetaCardis 31 min). The centred metrics carry signal: AUROC density above 2 null SD in 89% of the cohort × method
  rows, interaction information below −2 null SD in 86%.
- Result (`tables/method_summary.csv`; median over 16 cohorts, then median paired difference to Identity and cohorts
  above it):

  | Metric | Identity | Bacteria collapse | Gene collapse | Bernoulli-join - bacteria | Ward fitted-fixed | Average r = 0.7 |
  |---|---|---|---|---|---|---|
  | AUROC effect density | 0.0013 | +0.0010 (15) | −0.0000 (7) | −0.0003 (1) | −0.0000 (4) | −0.0003 (0) |
  | Interaction information | −0.090 | +0.050 (16) | +0.004 (10) | +0.040 (14) | +0.011 (12) | +0.023 (15) |
  | CV AUROC, whole set | 0.736 | −0.027 (3) | −0.004 (5) | +0.021 (12) | +0.023 (15) | +0.026 (15) |
  | CV AUROC, Top-K | 0.759 | −0.022 (2) | −0.010 (5) | −0.009 (5) | −0.007 (4) | −0.002 (8) |
  | Concentration C(1%) | 0.114 | +0.006 (8) | +0.004 (10) | +0.007 (9) | −0.000 (7) | +0.015 (9) |

  Information density and ReliefF density follow the AUROC density (same signs and cohort counts).
- Agreement (`tables/agreement.csv`, median over cohorts of the Spearman over the six methods): AUROC density with
  information density 0.94 and with ReliefF density 0.86; information with ReliefF 0.89; AUROC density with whole-set
  AUROC −0.71; Top-K AUROC with whole-set AUROC 0.20; interaction information and concentration ≤ 0.23 in absolute
  value with every other metric.
- Rule applied: AUROC density, information density and ReliefF density are interchangeable (≥ 0.8). ReliefF is the
  conditional metric that behaves like the marginal ones here, so the conditional group keeps interaction
  information. Recommended: AUROC effect density (marginal, the simplest of the three), interaction information
  (conditional), whole-set CV AUROC (predictive; simpler than Top-K AUROC: no ranking and no choice of K). Concentration
  and Top-K AUROC are not interchangeable with anything and stay descriptive.
- Answer (descriptive): the groups disagree about the feature sets. Per column, the clustered sets are no stronger
  than Identity (Bacteria collapse is the strongest); but their top columns repeat each other less (interaction
  information, every method above Identity) and, used whole, they predict better (Average +0.026, Ward +0.023,
  Bernoulli-join +0.021 in 12–15 of 16 cohorts). The per-column marginal density orders methods almost opposite to
  whole-set prediction (−0.71). Top-K AUROC does not separate the methods, as in E9 and E12.
- What this does not show: FDR or power; whether the whole-set gain survives another model or penalty (fixed L2,
  C = 1); interaction information only looks at the top 10 columns on coarse bins; the cohorts were seen before.
- Decision: (pending, user)
- Enrichment (spec, 2026-12-06, user request; same experiment, all metrics recomputed in one rerun): ten metrics,
  each with an estimand none of the seven targets (definitions: `docs/stages/2_selection.md`, "Enrichment of E15").
  Constraints from the user: statistical or ML measurements only, nothing about prevalence, one baseline model
  (`new_model`) for all predictive metrics, no metric that is a transformation of another (log-loss, partial AUROC,
  generalization gap and half-sample AUROC were dropped as followers of the model's AUROC; moderated t and
  out-of-fold per-column signal as followers of the AUROC effect).
  - Marginal: Chatterjee ξ density, dispersion (Fligner–Killeen) density, direction balance.
  - Conditional: factor-adjusted association density (5 principal components), non-linear GCM (Top-10, forests),
    synergy (PID, Top-10), unique signal density (Top-1,000).
  - Predictive: calibration slope, signal outside the Top-100, learning-curve ratio (half / full training).
  - Permutations: 20, except 5 for ReliefF, Fligner–Killeen and GCM (cost).
  - Same summaries, figures (plus paired differences to Identity) and agreement rule (now 17 × 17); a new metric
    that turns out interchangeable with an existing one is flagged for removal.
  - Pilot on JoS_2022 and QinJ_2012 first: the seven existing metrics must reproduce E15.
- Enrichment ran: 2026-12-06, 16 cohorts, 90 min (log `logs/2026-12-06_182149.log`). Deviation: the full run was
  launched before the pilot report (user decision, to leave the session); the pilot was not completed. The seven
  original metrics reproduce the E15 run exactly (ReliefF to 1e-16; copy in `seven_metric_run/`).
- Enrichment result (medians over 16 cohorts; paired difference to Identity, cohorts above it):
  - Interchangeable (median agreement ≥ 0.8): AUROC effect, balanced information, ξ, dispersion and ReliefF densities
    (0.80–0.94), one "marginal strength" family; whole-set AUROC and calibration slope (0.80).
  - Chatterjee ξ and dispersion add nothing beyond the AUROC effect at the feature-set level. The calibration slope
    is 0.10–0.21 everywhere (the fixed L2 model is strongly overconfident on these feature sets) and follows the
    whole-set AUROC (Average +0.057, 16 of 16 above Identity).
  - Factor-adjusted density partly follows the marginal family (0.60–0.71); Average and Bernoulli-join are below
    Identity (2 and 1 of 16 above).
  - Unique signal density (Top-1,000): Bernoulli-join above Identity in 16 of 16, Average 15, Bacteria collapse 14,
    Ward 7. Synergy (Top-10): Bernoulli-join, Average and Bacteria collapse above Identity in 14 of 16, Ward 7. Both
    agree moderately with interaction information (0.71, 0.69): together they say the clustered top columns repeat
    each other less and complement each other more.
  - Direction balance: 0.53–0.67 (a bit more of the signal in columns higher in cases), no method differs from
    Identity (p ≥ 0.08).
  - Not informative as built: non-linear GCM is below its permutation mean in 25% of rows and above in 5% (Top-10
    chosen on the same labels: on permuted labels the ten are unrelated spurious columns that stay conditionally
    associated, on real labels they repeat each other), the same problem as FOCI; signal outside the Top-100 is
    about 1 for every method except Bacteria collapse (0.35: removing 100 of about 200 columns), because the L2
    model spreads its weight over many columns; learning-curve ratio shows no clear difference (p ≥ 0.12).
- Answer (enrichment): of the ten new metrics, two families agree with what E15 already had (marginal strength;
  whole-set prediction), three are distinct and readable (unique signal, synergy, direction balance), and three are
  not informative here (GCM, signal outside the top, learning-curve ratio). The picture of E15 stands: clustering
  lowers per-column strength but leaves top columns less redundant and more complementary, and improves whole-set
  prediction.
- Decision: (pending, user)

## 2026-12-07 E16: signed average linkage  [experiment]
- Question: does the signed criterion change the average-linkage partitions at r = 0.7, and if so where and how much?
- Why: the mean aggregation (E14) cancels signal if a cluster holds anticorrelated members; average linkage on
  1 − ρ² ignores the sign. The signed distance 1 − ρ|ρ| (merge iff the mean of sign(ρ) ρ² between members is at least
  r²) keeps anticorrelated features apart, as WGCNA's signed networks do, and equals the current rule when every pair
  is positive. A look on JoS_2022 and QinJ_2012 found no negative member pair in the current partitions.
- Spec (`experiments/signed_average_linkage.py`; `SignedAverageLinkage` in `methods/clustering/agglomerative.py`):
  - Changed: the pairwise distance, 1 − ρ² against 1 − ρ|ρ|; same cut at 1 − r² = 0.51. Cost unchanged (all pairs
    within a bacterium already; the Lance–Williams update is exact for the mean of any pairwise quantity).
  - Fixed: r = 0.7, within bacteria, prevalence filter; full data of 16 cohorts plus fold_0 of JoS_2022 and QinJ_2012.
    Unsigned partitions from the E11b cache; the signed class has its own cache folders (no new field, so the
    unsigned cache keys are unchanged).
  - Primary: features whose cluster differs and the adjusted Rand index. Secondary: negative member pairs in each
    partition (exact, all pairs per cluster); stage 1 metrics (compression, fidelity mean and 10th percentile, RR,
    largest cluster); fit time and peak memory.
  - Decision rule: identical in all 16 cohorts → the signed rule becomes the default, E11b–E15 stand. Otherwise adopt it
    if fidelity mean and 10th percentile change by at most 0.01 in every cohort and no signed cluster has a negative
    pair; whether to rerun E15 is the user's decision.
- Pre-checks: tests pass (new: signed equals unsigned on positive data, equals scipy average linkage on 1 − ρ|ρ|,
  keeps two anticorrelated blocks apart that the unsigned rule merges).
- Ran: 2026-12-07, 22 min (log `logs/2026-12-07_115028.log`), 18 scopes, no deviation. 92 tests pass.
- Result (`outputs/1_clustering/E16_signed_average_linkage/tables/`):
  - Partitions identical in 14 of 16 cohorts and both fold_0 spot checks. KarlssonFH_2013: 2 features differ (107,736
    against 107,738 clusters); YeZ_2018: 5 features differ (543,564 features, same number of clusters). Adjusted Rand
    index 1.0000 everywhere (to 4 decimals).
  - Negative member pairs in the unsigned partition: 0 in 10 cohorts; 7–64 pairs in HMP_2019, KarlssonFH_2013,
    NagySzakalD_2017, FengQ_2015 and YeZ_2018 (and 14 in QinJ fold_0), out of 1.6 × 10^8 to 1.3 × 10^9 member pairs
    (below 10^-7). The signed partition keeps almost all of them (KarlssonFH 25 of 28): the signed rule bounds the
    mean of sign(ρ) ρ² between clusters, not every pair, so weak negative pairs inside large positive clusters
    remain.
  - Stage 1 metrics: compression, fidelity (mean, 10th percentile) and RR equal to 6 decimals, except KarlssonFH and
    YeZ (differences ≤ 1 × 10^-5).
  - Fit time 70–381 s signed against 76–377 s unsigned; peak memory 3.5–31 GB, as before.
- Answer: on our data the two rules are practically the same partition (7 features in 2 of 16 cohorts). By the pre-set
  rule the signed variant is not adopted: the partitions are not identical everywhere, and the signed partitions still
  contain negative pairs. That second condition was mis-specified: the signed rule prevents a cluster whose members
  cancel on average, not every weak negative pair; the earlier look found no member negatively correlated with its
  cluster mean in JoS_2022 and QinJ_2012.
- What this does not show: the size of the remaining negative correlations (only counts were recorded); behaviour on
  data with strong anticorrelation.
- Corrected check (2026-12-07, user request; rule fixed before running: adopt the signed rule if no member of a signed
  partition is negatively correlated with its cluster's mean column, in every cohort). For every member j of a cluster
  of ≥ 2, s_j = Spearman(x_j, z_k) with z_k the mean of the raw values (the column the pipeline tests);
  `evaluation/clustering.py: member_mean_correlation` (brute-force test against scipy), `--member-check` in the E16
  module, 3 min, table `member_sign_check.csv`.
  - Unsigned: 2 members with s_j < 0, both in KarlssonFH_2013 (smallest −0.32); none in the other 15 cohorts and the
    two fold_0 scopes.
  - Signed: 0 members with s_j < 0 and 0 below 0.1 in every scope; smallest s_j 0.33–0.41, 1st percentile 0.46–0.55,
    median 0.77–0.87.
  - Answer: by this rule the signed variant is adopted. The two members it changes in KarlssonFH are exactly the
    members whose signal the mean would have cancelled.
- Decision (user, 2026-12-07): the signed average linkage, `SignedAverageLinkage(level=0.7)`, is the default stage 1
  procedure from now on. Experiments up to E15 keep `AverageLinkage` (pinned), so their results stay reproducible; the
  partitions differ only in 7 features of KarlssonFH_2013 and YeZ_2018, so no rerun.

## 2026-12-07 Cohort set: four larger cohorts prepared, five small ones to be dropped  [decision]
- Question: per-cohort prediction estimates (nested CV, tuning) are too noisy in our small cohorts. Which larger public
  cohorts can we add, and which small ones should go?
- Why the size matters (*known*, Hanley & McNeil 1982; checked by simulation, 0.0387 against 0.0388 for 82/74): the
  standard error of an AUROC of 0.75 is about 0.07 for YeZ_2018 (65), 0.04 at n ≈ 150 and 0.018 at n ≈ 700.
- Search (sources and counts in `docs/references.md`, "Larger public cohorts"): only cohorts whose species-stratified
  HUMAnN gene families are already computed (user: no raw-read cohorts), so cMD and ASAP-MAC. cMD has no new disease
  cohort with n ≥ 120. The ASAP-MAC MazmanianS_* and SampsonTR_2025 datasets are mouse studies.
- Decisions (user, 2026-12-07):
  - Size threshold n ≈ 150. WirbelJ_2018 (125) stays by exception.
  - To be removed later: YeZ_2018, KarlssonFH_2013, NagySzakalD_2017, FengQ_2015, HMP_2019_ibdmdb_unique. For now all
    16 stay in `REAL_DATASETS` and nothing is deleted.
  - Added and exported, not yet run (`ADDED_DATASETS` in `datasets/catalog.py`, `cache/inputs/<name>/`):

    | Cohort | Label (case vs control) | n | Cases / controls | Pairs | Source |
    |---|---|---:|---|---:|---|
    | WallenZD_2022 | Parkinson's vs study controls (USA) | 724 | 490 / 234 | 2,233,960 | ASAP-MAC |
    | MetaCardis_2020_a_IHD | IHD without T2D (CAD, HF;CAD) vs metabolic syndrome | 474 | 117 / 357 | 1,361,331 | cMD |
    | BoktorJC_2023 | Parkinson's vs population controls (USA) | 172 | 92 / 80 | 1,117,916 | ASAP-MAC |
    | NishiwakiH_2024 | Parkinson's vs study controls (Japan) | 167 | 94 / 73 | 1,306,082 | ASAP-MAC |

  - Not added: VilaAV_2018 + LifeLinesDeep_2016 (IBD, 355 / 1,135; cases and controls are two studies, median reads
    21 M against 34 M); DuruIC_2024 (134); obesity defined from BMI (not a diagnosis).
- Exclusions, by the existing rule (no classified-pair abundance in the source table):
  - MetaCardis_2020_a_IHD: 13 samples (MS 8, HF;CAD 4, CAD 1).
  - BoktorJC_2023: 13 samples (10 population controls, 3 cases). Two cases are not in the table; 11 samples have only
    `|unclassified` gene families (HUMAnN assigned nothing to a species, even at 20 M reads), likely a profiling
    failure. The expected count was 2, so the export stopped at its count check; the 13 were then excluded under the
    same rule. The cohort drops from 95 / 90 to 92 / 80.
  - Left out by design: Boktor's 59 household controls (paired with cases), 8 MSA and 58 "Study Control" rows (donor
    group BLANK, no age or reads, likely blanks); Wallen's one unlabelled sample.
- Checks: label counts as approved; 0 shared accessions across all 20 exports; MetaCardis_2020_a_IHD shares no sample
  or participant with MetaCardis_2020_a. Value scale as in the same sources: median classified sum per sample 0.55
  (Nishiwaki), 0.64 (Wallen), 0.52 (Boktor) against 0.53 (JoS_2022); 0.585 against 0.573 (MetaCardis). Boktor has
  the lowest single sample (0.02). 72 tests pass (new: MetaCardis label merge).
- Code (engineering, no change to existing exports): `datasets/acquisition/acquire.py` (ASAP-MAC branch for any study,
  MetaCardis label maps, approved exclusions per cohort, cohort names on the command line), `read_parquet.py` (lists
  samples without classified pairs instead of failing), `datasets/catalog.py`. Logs:
  `datasets/cMD_downloads/.sources/acquire_2026-12-07_*.log`.
- Consequences:
  - Parkinson's becomes 4 cohorts, all from the ASAP-MAC pipeline (units as JoS_2022, not cMD). The two MetaCardis
    cohorts come from one study; treat them as dependent in tests across cohorts.
  - E1–E16 used the 16 cohorts. The new set (15 cohorts: the 11 kept plus `ADDED_DATASETS`) needs reruns of whatever
    is compared. Open question 5 (no discoveries in KarlssonFH and YeZ) lapses once they are removed.
- Next: the user decides when experiments switch to the new set.


## 2026-12-07 E17: nested-CV prediction on the 15-cohort set  [experiment]
- Question: with honest tuning, do the signed average-linkage features predict better than the raw features, as a whole
  set and as a Top-K, across the 15 cohorts?
- Spec (`experiments/nested_prediction.py`; protocol in `docs/stages/2_selection.md`, "Nested CV"):
  - Cohorts: `COHORTS` (the 15 of the 2026-12-07 cohort set); the two MetaCardis cohorts count as independent (user).
  - Feature sets: SignedAverageLinkage r = 0.7, Identity, Bacteria collapse, Gene collapse; mean aggregation.
  - Pipelines (scaled, class-balanced L2 logistic): whole set, C tuned; Top-K by Mann-Whitney, K and C tuned; plus the
    whole set at C = 1 for reference to E15.
  - Outer: 5 repeats (seeds 42–46) × stratified 5-fold; partitions refit per outer training set. Inner: stratified
    10-fold on the outer training rows; partition and column scaling reused (label-free), Top-K ranking recomputed per
    inner training set. Grids C ∈ {10⁻⁴, …, 10}, K ∈ {2, 5, 10, 20, 50, 100}; choice by the pooled inner balanced
    log-loss, ties to the stronger penalty and smaller K.
  - Whole-set fits through the n × n kernel (`dual_logistic`; equal to liblinear to 10⁻⁵ in a unit test).
  - Primary: outer AUROC per cohort and its paired difference to Identity. Secondary: balanced log-loss, calibration
    slope, chosen C and K, fold SD, Nadeau–Bengio intervals (display).
  - Decision rule per pipeline: Wilcoxon over the 15 cohorts, Holm over the 3 sets; better if p < 0.05 and median
    difference ≥ +0.01, worse if p < 0.05 and ≤ −0.01, otherwise no clear difference. Sensitivity: the four
    Parkinson's cohorts as one unit.
  - Runtime: about 1 h wall per repeat (75 partitions); pilot (one repeat) on JoS_2022 and WallenZD_2022 first; check
    that the C = 1 whole set reproduces E15 on JoS_2022.
- Pre-checks: tests pass (new: the kernel fit equals liblinear to 10⁻⁵ at C = 10⁻³ to 10 with a penalized intercept and
  a constant column; the tuning choice by brute force).
- Pilot (2026-12-07, one repeat, JoS_2022 and WallenZD_2022, 5 processes; log `logs/2026-12-07_125604.log`): 23 min.
  - Time per outer fold (4 feature sets): JoS 2–5 min, WallenZD 16–19 min (Identity 8 min: 10 inner Mann-Whitney
    rankings on 676k columns); peak memory 2–14 GB.
  - Reproduction failed narrowly, and the reason is in E15: the C = 1 whole set gives JoS Identity 0.785 against E15's
    0.791, Gene collapse 0.806 against 0.808 (Bacteria collapse and average linkage equal). On one fold, liblinear at its
    default tolerance (10⁻⁴, as `new_model`) stops after 10 iterations with probabilities up to 0.09 away from the
    optimum (AUROC 0.804); at tolerance 10⁻⁸ it gives 0.792, equal to the kernel fit (probabilities within 2 × 10⁻⁵).
    So E15's whole-set AUROCs (and E9–E15 Top-K fits on many columns, less so) come from an unconverged fit; E17's are
    exact.
  - Chosen C for the whole set: 10⁻⁴ or 10⁻³ for Identity, Gene collapse and both sets on WallenZD, the lower edge of
    the grid, so the optimum may lie below it. Calibration slope after tuning: 0.39–1.09 (fixed C = 1: 0.12–0.27).
- Deviation (user decision, 2026-12-07): C grid extended to {10⁻⁶, …, 10} (8 values); the pilot folds were deleted
  and rerun with the full run; 8 processes.
- Deviation (user, 2026-12-07): at most 48 of 96 cores. The first full launch (8 processes × 11 threads, BLAS threads
  18) was stopped after 4 min, no fold finished. Relaunched with a hard CPU quota (`run_limited --cpus 48`, systemd
  CPUQuota) and 6 processes × 8 threads (BLAS threads 8); expected 11–15 h.
- Result (`outputs/2_selection/E17_nested_prediction/tables/`; log `logs/2026-12-07_134338.log`): 375 outer folds,
  no errors, 9.6 h wall (13:43–23:20). Peak memory per fold 11.6 GB median, 34 GB max (JieZ).
  - Decision rule: no clear difference for every set in both pipelines (Holm p = 1 in all six comparisons).
    Median difference to Identity, whole set: signed +0.006 (9 of 15 cohorts above), Gene collapse +0.002, Bacteria
    collapse −0.002. Top-K: signed −0.000, Gene collapse +0.000, Bacteria collapse +0.006. The Parkinson's-merged
    sensitivity agrees (all p ≥ 0.11).
  - Reference, fixed C = 1 (not part of the rule): signed +0.017 (11 of 15 above, unadjusted p = 0.026, Holm 0.051),
    Bacteria collapse −0.029 (Holm 0.006). So the E15 whole-set gain of the clustered sets is mostly a tuning effect:
    tuning raises Identity (median AUROC 0.785 → 0.800) more than the signed set (0.789 → 0.793).
  - The signed set's differences are heterogeneous, not uniformly zero: whole set +0.11 WirbelJ, +0.07 ZhuF, +0.04
    BoktorJC against −0.03 LiJ and NishiwakiH. Top-K differences are small for signed and Gene collapse (within
    ±0.025) and large in both directions for Bacteria collapse (−0.11 to +0.12).
  - Calibration slope (median over cohorts) moves from 0.12–0.24 at C = 1 to 0.65–0.84 after tuning.
  - Chosen whole-set C follows the column count: Bacteria collapse 10⁻² (220 columns), signed 10⁻⁴–10⁻³ (137k),
    Identity and Gene collapse 10⁻⁵ (444k–656k). The lower edge 10⁻⁶ is chosen in 67 of 375 Identity folds (18%) and
    52 Gene collapse folds (14%). Derived here (sketch): as C → 0 the L2 logistic weight is proportional to its
    gradient at zero, the class-weighted difference of scaled column means, so the ranking (and AUROC) converges as C
    falls; the edge should matter little for AUROC (not checked numerically).
  - Chosen K: 100 (the upper edge) in 39–54% of folds for every set.
- Interpretation (empirical): with honest tuning none of the clustered or collapsed sets predicts better or worse than
  the raw features across the 15 cohorts; the signed set helps strongly in a few cohorts and loses slightly in others.
- Decision: (pending, user)

## 2026-12-08 E18: nested-CV pipelines and held-out replication of discoveries  [experiment]
- Question: with honest tuning, do clustered or collapsed feature sets predict better than raw features under
  marginal, redundancy-aware and conditional selection, and do their marginal discoveries replicate better on held-out
  samples? Claim types: prediction (AUROC); replicability of marginal discoveries (not FDR, which needs known truth).
- Spec (`experiments/nested_pipelines.py`; protocol in `docs/stages/2_selection.md`, "Six pipelines", and
  `docs/stages/3_test.md`; design agreed with the user 2026-12-08):
  - Cohorts: `COHORTS` (15; the two MetaCardis cohorts count as independent).
  - Feature sets, mean aggregation: Identity, Bacteria collapse, Gene collapse, signed average linkage r = 0.7 and,
    new, signed Bernoulli-join - bacteria (positive φ ≥ 0.7 edges only, so the mean never mixes anti-co-detected
    genes; the unsigned version is not justified for generic data, user).
  - Protocol of E17: 5 repeats (seeds 42–46) × stratified 5-fold outer, stratified 10-fold inner; label-free steps
    (prevalence filter, partition, mean, column scale) fitted on the outer training rows and reused in the inner
    folds; C ∈ {10⁻⁶, …, 10}; choice by the pooled inner balanced log-loss, ties to the stronger penalty, then smaller
    K; one model, the scaled class-balanced L2 logistic fitted exactly through its kernel.
  - Six pipelines: the whole set (C tuned) and five orderings recomputed on every training set, cut at
    K ∈ {2, 5, 10, 20, 50, 100, 200, 500, 1000} (K and C tuned): Top-K Mann-Whitney (as E17), Top-K pooled t, mRMR
    with max and with mean redundancy (Spearman), and the L1 path entry order (exact path: ever-active working set with
    KKT checks on all columns, liblinear tolerance 10⁻⁸, 20 C values over three decades, no screen; changed from the
    strong rule before the run and from tolerance 10⁻¹⁰ after run 1, see below). The fixed C = 1 whole set of E17 is dropped. Top-K now uses the kernel fit with the
    outer scale (E17: liblinear with the scale refit on each inner training set).
  - Stages 3–4 per outer fold: Mann-Whitney + BY (q = 0.10) on the outer training rows; one-sided held-out
    Mann-Whitney p-values of the discoveries on the outer test rows, in the training direction; per cohort
    $\hat\pi_1 = 1 - \hat\pi_0$ (Storey, λ = 0.5) of the pooled p-values, defined with at least 20.
  - Primary metrics: outer AUROC (mean of the 25 folds), paired difference to Identity per cohort and pipeline;
    $\hat\pi_1$, paired difference to Identity. Secondary: AUROC at each K (C tuned per K), chosen K and C, L1 path
    length, discoveries per fold, raw features covered, resolution (median raw features per discovered column).
  - Decision rules, fixed before the run:
    - Prediction: per comparison, the two-sided Wilcoxon signed-rank test over the 15 cohorts. The family is the
      2 clusterings × 6 pipelines = 12 tests, with Westfall–Young step-down max-T adjusted p-values (joint sign flips
      of whole cohorts, all 2¹⁵ patterns; user chose it over Holm). Better: adjusted p < 0.05 and median ≥ +0.01;
      worse: adjusted p < 0.05 and median ≤ −0.01; otherwise no clear difference. Bacteria and Gene collapse are
      reported with raw p only. Sensitivity: the four Parkinson's cohorts merged into one unit (12 units, 2¹²
      patterns).
    - Replication: the same on $\hat\pi_1$ for the 2 clusterings, over cohorts where all three values are defined;
      higher / lower at adjusted p < 0.05 and median ±0.05; not assessable with fewer than 8 cohorts.
  - Caveats: $\hat\pi_1$ is a lower bound and favours sets with strong columns; mRMR with mean redundancy is expected
    to re-admit near-copies at large K (derived here, sketch).
  - Engineering (results unchanged, tested): the kernel is built from dense column blocks (WallenZD Identity: 12 s
    against 99 s), one eigendecomposition per kernel serves all C, rows are sliced once per outer fold.
- Pre-checks: tests pass (new: SignedBacteriumJoin equals BacteriumJoin without negative edges and keeps exclusive
  blocks apart; pooled t equals scipy and orders as |r| and the small-C L2 weight; lazy mRMR equals a brute-force
  greedy in both forms, also with one-column update batches; the working-set L1 path equals direct fits; the block
  kernel equals the sparse product; the
  kernel Top-K equals liblinear; the pipeline choice by brute force; Westfall–Young equals the exact Wilcoxon p for one
  test and a brute-force step-down for three; held-out p-values equal scipy; $\hat\pi_1$ by hand).
- Pilot plan: JoS_2022 and WallenZD_2022, repeat 0 (10 outer folds). Checks: whole-set fold AUROCs of the four E17
  sets equal E17's; Top-K Mann-Whitney against E17 (differences from the scale and solver change reported); signed
  Bernoulli-join member check (no member negatively correlated with its cluster mean, else stop for the user); time
  and peak memory per set; L1 path lengths and mRMR behaviour; discoveries equal a direct BY run.
- Runtime and fixes before the run (2026-12-08; user: 1–1.5 days at most, no grid cut chosen):
  - Smoke fold (JoS_2022, repeat 0, fold 0): 989 s, of which the L1 path 290 s, mRMR 289 s, the SBJ fit 232 s,
    kernel fits 122 s. Component times on one inner fold of JoS (n = 111) and WallenZD (n = 521), moved to every cohort
    by n·m (n for fits) with exponents fitted between the two: about 38 h at 6 processes × 8 threads.
  - Lazy max-redundancy mRMR (stale scores are upper bounds, Minoux 1978): same picks in all 9 set × cohort checks,
    2.7× faster on WallenZD Identity and single-threaded.
  - L1 path, a correctness fix: on the strong-rule working set (about 134 000 of 534 000 columns) liblinear stopped
    early: at the last λ on JoS Identity the KKT residual was 16% of λ, and a refit on the fit's own support lowered
    the objective (0.7639 → 0.7289). The working set of active columns plus KKT violators at tolerance 10⁻¹⁰ converges
    (residual 6 × 10⁻⁶, objective 0.728506) and enters 118 columns instead of 259 (the top 10 and 50 are unchanged).
    The smoke fold's L1 results are therefore not comparable.
  - Kernel fits are not a bottleneck (about 4 ms each); Newton–Cholesky and warm starts gave no gain.
  - Layout: most steps are single-threaded, and an SBJ fit (Leiden, 241 of 302 s) needs about 19 GB on JoS. So
    `--member-check` first fits every SBJ partition, 6 at once, and checks it; then the folds run 12 at once with
    4 threads, cohorts interleaved. Estimate about 15 h (8 h partitions, 7 h folds).
  - Member check on JoS fold 1 (cached partition): 76 of 456 388 clustered members have a negative correlation with
    their cluster mean (smallest −0.14). By the pilot rule this stops for the user.
  - Decision (user, 2026-12-08): keep the signed Bernoulli-join as it is; the member check over all folds is reported
    as a caveat. (Reason: the clusters are built on detection, so a few weak negative abundance correlations are
    expected; the E16 rule was set for abundance-based linkage.)
  - Smoke with the new code (JoS fold 0, 4 threads): runs end to end, L1 paths of 96–127 columns, discoveries as
    before. Lazy mRMR equals the eager search in both forms on JoS Identity and SAL (1000 picks).
- Run 1 (2026-12-08 to 09), stopped:
  - Phase 1 (`--member-check`, 6 × 8 threads): 6.4 h, all 375 SBJ partitions fitted, cached and checked. 6 079 of
    1.98 × 10⁸ clustered members (3 × 10⁻⁵) correlate negatively with their cluster mean. Every fold of JoS, LiJ,
    QinN, WirbelJ and ZhuF has some; the smallest are −0.56 (ZhuF), −0.38 (WirbelJ), −0.29 (LiJ), −0.28 (JoS),
    −0.18 (NishiwakiH), −0.15 (QinN), the rest ≥ −0.12; none in BoktorJC or either MetaCardis set, one in WallenZD.
    Reported as a caveat (decision above).
  - Phase 2 (folds, 12 × 4 threads) was stopped after 10.2 h with 77 of 375 folds done (estimate for the phase: 7 h).
    Median fold time over the model: 1.1–2.0 for the nine smaller cohorts, JieZ 2.4, QinJ 4.7, MetaCardis IHD 6.0,
    YachidaS 9.7, WallenZD 14.8, MetaCardis 24.8 (34 000 s against 1 362 s).
  - Cause: the L1 path at tolerance 10⁻¹⁰. The log has 7 681 liblinear warnings of reaching max_iter = 10 000, and
    py-spy found the folds in liblinear on Bacteria collapse, whose few hundred dense, collinear columns converge
    slowly; the cost grows with n. Why the estimate missed it: the L1 path was profiled on Identity and SAL only;
    a convergence warning in the toy test was dismissed; the smoke fold was a small cohort (JoS); and the cost
    model (power laws in n·m between two cohorts) cannot predict an iterative solver hitting its iteration limit.
  - Fix: tolerance 10⁻⁸ (KKT residuals near 10⁻³ of λ on JoS Identity). One-fold check (4 threads): QinJ
    fold 0 1 310 s (run 1: 4 100–6 100 s; model 1 053 s), JoS 545 s (model 425 s). The new estimate is the model
    × 1.3, about 10 h for the fold phase; the largest cohorts are not yet checked (checkpoint below).
  - Engineering: run 1 wrote folds in submission order, so finished folds waited in memory behind slower ones (77
    done, 26 written at the stop). Folds are now written as they finish, and the log line gives seconds per feature
    set. The 26 written folds (tolerance 10⁻¹⁰) were deleted; the fold phase was relaunched with the cached partitions.
  - Kernel-fit warnings (run 1 printed about 205 lbfgs line-search failures, E17 four): on JoS fold 0 (all pipelines,
    one thread) 5 of 17 415 fits warned, all at C ≤ 10⁻⁴. Their probabilities are within 1.3 × 10⁻⁹ of a Newton solve
    of the same objective (clean fits: within 2 × 10⁻⁷), so the fits are at the optimum and the 10⁻¹⁰ gradient
    tolerance is below rounding there. Harmless (*empirical*).
- Run 2 (2026-12-09, fold phase, code 0f1db8f): 375 folds in 12.2 h (12 × 4 threads), no errors. First-fold
  checkpoint (stop above 1.5 × the expected time): all cohorts within, except JieZ 2 430 s against 2 371 s; the
  user kept the run (a uniform slowdown of about 1.6 × the model from 12 processes sharing memory bandwidth, not a
  solver failure). Liblinear warnings fell from 7 681 to a few dozen.
- Checks: the whole set equals E17 in all 1 500 set × fold cells (same C, same AUROC). Top-K Mann-Whitney is higher
  than E17's by 0.003–0.015 (mean over cohorts per set; same K in 34% of folds; kernel fit and outer scale, see spec).
- Results (`outputs/2_selection/E18_nested_pipelines/`; *empirical*):
  - Prediction rule: no clear difference in 11 of 12 comparisons (medians −0.006 to +0.033, smallest adjusted p 0.16,
    SAL with Top-K pooled t). One is worse: SBJ with max-redundancy mRMR, median −0.010, 2 of 15 cohorts above,
    adjusted p 0.009 (Parkinson's merged: 0.04). Baselines (raw p): Bacteria and Gene collapse within ±0.01 of
    Identity, except Bacteria collapse with mean mRMR (−0.027, p 0.12).
  - Replication rule ($\hat\pi_1$, 13 cohorts): no clear difference (median difference 0.000 for SAL, +0.001 for
    SBJ, adjusted p 0.96 for both). In cohorts with signal, $\hat\pi_1$ is 0.8–0.9 for every set; the clusterings
    give 5–50 times fewer discovered columns covering a similar number of raw features. LiJ, BoktorJC, YachidaS and
    ZhuF have almost no discoveries in any set.
  - Pipelines (descriptive): mean outer AUROC over cohorts is highest for the whole set (SAL 0.783, SBJ 0.780,
    Identity 0.769) or mean-redundancy mRMR (Identity 0.776, Gene collapse 0.772). No ordering beats the whole set on
    average: mean mRMR −0.006 to +0.007, Top-K −0.002 to −0.026, max mRMR and L1 −0.003 to −0.034 (largest losses on
    the clustered sets). The chosen K is often at the top of the grid (median 500–1000 on SAL and SBJ, 1000 for max
    mRMR on most sets); L1 paths are short (median about 190 entered columns, 114 on Bacteria collapse), capping K.
    The best set × pipeline varies by cohort (whole set in 7 of 15).
  - Caveats: SBJ members with negative correlation to their cluster mean (3 × 10⁻⁵, see run 1); $\hat\pi_1$ is a
    lower bound favouring sets with strong columns; the pipeline comparison against the whole set is not tested.
- Conclusion: with honest tuning, neither clustering predicts better than raw features under any of the six
  pipelines, and their discoveries replicate as well as raw ones, not better; their gain is compression (fewer,
  larger discovered units). Selection does not help the kernel L2 logistic here: the inner CV prefers many columns.
- Test change (user, 2026-12-10, after the results): the decision test becomes the paired sign-flip test of the mean
  difference (Fisher–Pitman; studentized, so one test equals the exact permutation paired t-test), with the
  Westfall–Young adjustment and the ±0.01 margin on the mean instead of the median. Reason: the size of the
  differences should count, not only their ranks. The pre-registered Wilcoxon result above stays the E18 verdict
  (`tables/decision_wilcoxon_preregistered.csv`); the re-analysis below is post hoc. Tests pass, including the
  brute-force check of the new statistic.
  - Re-analysis (*empirical*): no comparison is better or worse. Adjusted p falls in 11 of 12 comparisons (smallest
    for prediction: SAL with Top-K pooled t, mean +0.023, adjusted p 0.14). SBJ with max-redundancy mRMR has adjusted
    p 0.006 but mean −0.0098, just inside the −0.01 margin, so its verdict changes from worse to no clear difference
    (the median was −0.010). Replication: means +0.024 (SAL) and +0.016 (SBJ), adjusted p 0.87.
- Decision: (pending, user)

## 2026-12-13 E19: held-out Top-K feature–target metrics across feature sets  [experiment, descriptive]
- Question: when the Top-K columns of a feature set are chosen on training rows, how strong are they on held-out
  rows, and how does this compare across the five E18 feature sets? E15 chose and measured the Top-K on the same
  labels, which inflates every Top-K and a larger set more. Claim type: descriptive (user, 2026-12-13): no decision
  rule and no tests.
- Spec (`experiments/heldout_top_k.py`; definitions in `docs/stages/2_selection.md`, "Held-out Top-K metrics (E19)"):
  - Cohorts, feature sets and folds of E18: the 15 `COHORTS`; Identity, Bacteria collapse, Gene collapse, signed
    average linkage r = 0.7 and signed Bernoulli-join - bacteria (mean aggregation); the outer folds (5 repeats ×
    5 folds, seeds 42–46) with their cached partitions, so there are no new clustering fits.
  - Three metrics, one per family of standard feature–outcome metrics: AUROC deviation $\hat d_k$ (signed), Pearson
    correlation (signed), and the balanced information of the zero / low / high bins centred on its exact
    permutation expectation, $\tilde I_k$. The bin thresholds come from the training rows.
  - Per fold: rank the columns on the training rows, take the Top-K for
    K ∈ {2, 5, 10, 20, 50, 100, 200, 500, 1000} capped at the set's column count (every set; user), and average the
    same metric over those columns on the test rows, signed metrics in the training direction. CV score: the mean of
    the 25 folds, per cohort × set × metric × K.
  - Reported: per set, metric and K, the mean CV score over cohorts, the mean difference to Identity and the cohorts
    above Identity. Secondary: inflation (training minus held-out mean of the same Top-K), a null check (labels
    permuted within the training and within the test rows, one permutation per fold; expected within 2 SE of 0),
    the uncentred information on the same columns, and metric agreement by the E15 rule.
  - Figures: `heldout_by_k.png` and `inflation_by_k.png`, one panel per metric with the cohorts at K = 5, 20, 100,
    1000, per set in the project colours (entry below). After the full run the E15 boxplot was replaced by a
    point-range (cohort dots, median dot, interquartile bar; user: the boxplots were too busy), and
    `heldout_diff_by_k.png` was added: the per-cohort difference to Identity, which removes the spread between
    cohorts shared by all sets.
  - Added after the run (user, 2026-12-13): an all-samples pass with no CV. The prevalence filter, the partition
    (scope `full`; 15 signed Bernoulli-join and 4 signed average linkage partitions fitted new), the Top-K and the
    metric are all on all samples of a cohort, as in E15. Tables `all_samples.csv` and
    `all_samples_set_summary.csv`; figure `all_samples_by_k.png`, with the same y-axes as `heldout_by_k.png`.
- Design history (2026-12-13):
  - The sign-flip / Westfall–Young decision rule of 2026-12-10 was proposed and removed: observatory step (user).
  - Cohen's d orders the columns exactly as the correlation (*derived here*), so it is not a separate metric.
  - Left out: log fold change and variance ratio (undefined when a class mean or SD is 0 on a test fold, which
    happens often for sparse raw columns); presence and dispersion (followed the AUROC effect in E13–E15).
  - A conditional metric $u_k$ (the correlation of $y$ with $z_k$ given its 5 nearest Top-K columns) was considered.
    Ledoit–Wolf and CV-ridge conditioning on all K − 1 columns leaked marginal signal at large K in toy checks
    (proxy 0.27 and 0.36–0.42 under a conditional null); nearest-5 OLS conditioning did not. Dropped (user).
  - Knockoffs and the conditional randomization test were not used: a Gaussian knockoff of a zero-inflated column
    breaks the null symmetry, and differently for sparse and dense columns. Group knockoffs (Dai & Barber) stay a
    candidate for stages 3–4.
  - Small test folds (25–154 rows): $\hat d_k$ and the correlation have mean exactly 0 under label permutations; the
    plug-in information does not, and its bias depends on the bin counts (n = 25, 12 cases: 0.057 nats for bins
    (23, 1, 1), 0.021 for (0, 12, 13); *derived here*, computed). The exact centring removes it (*derived here*,
    tested on all label vectors of a toy).
  - Caveat: the median split loses resolution on dense columns (normal shift with AUROC 0.60: 0.0159 nats in full,
    0.0102 binned; a presence shift with the same AUROC loses nothing). The information therefore understates dense
    cluster means against sparse raw columns.
  - K capped at each set's column count for every set (user), rather than dropping K > 100 for Bacteria collapse.
  - Figure: after the pilot, the planned "blob" (mean ± 1.96 SD of a normal fitted to the cohorts, the 1-D form of the
    E12 trade-off ellipse) was replaced by the E15 boxplot (user). Reason (*empirical*, simulation of 15 cohorts): the
    blob reaches past every cohort on both sides in 48% of normal samples. Under skew (lognormal, σ = 0.6) it is
    symmetric and misplaced: on average (−0.25, 2.65) against the true 2.5–97.5% range (0.31, 3.24), and below 0 in 72%
    of samples although every value is positive.
- Pre-checks: tests pass (98; new: AUROC and correlation equal sklearn and numpy, the information equals counted bins,
  exact zero null means over all 126 label vectors, `nonzero_median`, Top-K means against a loop). One JoS_2022 fold
  runs in 24 s at a peak of 2.1 GB, with no partition fitted.
- Pilot (JoS_2022, WallenZD_2022, 50 folds, 8.6 min): null within 2 SE in 129 of 135 cells (largest |z| 2.3),
  inflation ≥ 0 except for Bacteria collapse as its whole set (−0.0002), no partition fitted, fold times as
  estimated, peak 9.9 GB.
- Run: 375 folds in 39 min (12 processes × 4 threads, `--cpus 48`), 26,400 process-seconds, peak 9.9 GB per
  process, no partition fitted.
- Checks (*empirical*): with permuted labels, 133 of 135 set × metric × K cells lie within 2 SE of 0 (z from −2.37
  to 1.44). The plug-in information of the permuted Top-K is 0.025–0.026 nats in every set; centring brings it to
  between −0.0004 and 0.0002. Inflation is negative in 13 of 2025 cohort cells, all small (at most 0.012), mostly
  Bacteria collapse used as its whole set.
- Results (`outputs/2_selection/E19_heldout_top_k/`; *empirical*; mean over cohorts, difference to Identity,
  cohorts above Identity of 15):
  - The training Top-K replicates: held-out AUROC deviation 0.13–0.20 for Identity (AUROC about 0.63–0.70),
    falling slowly with K.
  - Gene collapse is at or above Identity: AUROC +0.006 to +0.015 (10–13 cohorts above), correlation +0.003 to
    +0.024 (10–12), information −0.003 to +0.008 (7–10).
  - Signed average linkage is below Identity at almost every K: AUROC −0.010 (K = 2) to −0.031 (K = 1000), 2–5
    cohorts above; correlation −0.010 to −0.048; information −0.021 to +0.005 (the only positive cell: K = 2,
    10 cohorts above). The gap widens with K.
  - Signed Bernoulli-join - bacteria is below Identity at every K: AUROC −0.022 to −0.035 (1–5 cohorts above),
    correlation −0.010 to −0.052, information −0.017 to −0.032.
  - Bacteria collapse is far below at every K (AUROC −0.05 to −0.11; at most 6 cohorts above at K = 2; none from
    K = 200 on AUROC and correlation).
  - Inflation is large: at K = 20 the in-sample mean overstates the held-out mean by a factor of 1.36–1.51 (AUROC),
    1.46–1.69 (correlation) and 1.53–2.04 (information). In absolute terms it is similar for the four large sets (AUROC
    0.05–0.08), and smaller for Bacteria collapse (163–288 columns; 0.015–0.05). This matches the slow growth of the
    largest of m null statistics, about $\sqrt{2 \log m}$: from $10^5$ to $5 \cdot 10^5$ columns it grows by about 7%
    (*heuristic*: independent Gaussian statistics).
  - Per cohort, the in-sample ranking of the five sets agrees with the held-out ranking from K = 10 on (median
    Spearman 0.7–1.0), less at K ≤ 5 (0.3–0.7). So E15-style in-sample Top-K comparisons are inflated in level but
    mostly keep the order of the sets.
  - Metric agreement (E15 rule): median Spearman ≥ 0.7 for every pair from K = 50 on (mostly 0.9–1.0);
    interchangeable there. At K ≤ 20 they agree less (0.4–0.9).
- Reading (*empirical*, with assumptions): per column, the strongest raw genes replicate at least as strongly as the
  strongest cluster means, so the mean over a cluster does not make stronger single columns on average. Only Gene
  collapse (one column per gene across bacteria) is slightly stronger. Two limits: (1) the Top-K mean scores each
  column alone and does not reward a Top-K that covers more distinct signals, which is what prediction (E18) can
  reward; (2) the binned information understates dense columns (median split), so its gap to Identity is a lower
  bound for the cluster sets. AUROC and correlation have no such resolution loss and show the same order.
- All-samples pass (no CV; run 2026-12-13): 15 cohorts in 32 min plus BoktorJC_2023 as a check (169 s), 4 at once
  with 12 threads; 19 partitions fitted on all samples (signed Bernoulli-join 2–11 min each), peak 37 GB
  (JieZ_2017). The refactored per-set step reproduces a saved CV fold exactly.
- All-samples results (`all_samples.csv`, `all_samples_set_summary.csv`, `all_samples_by_k.png`; *empirical*):
  - In-sample scores are 1.24–1.54 times the held-out ones for AUROC, 1.34–1.73 for correlation and up to 2.05 for
    information (ratio of the means over cohorts).
  - With permuted labels the in-sample Top-K is far from 0: AUROC deviation 0.09–0.15 for the four large sets and
    0.02–0.09 for Bacteria collapse (black bars in the figure). For Identity this is about half of the real
    in-sample score at K = 20 (0.13 of 0.24) and K = 1000 (0.10 of 0.19). An in-sample Top-K score therefore mixes
    signal and selection, and the null level depends on the set size.
  - Order of the sets: the same as held-out. Per cohort, the all-samples ranking agrees with the held-out ranking
    with median Spearman 0.8–1.0 for AUROC at every K, and 0.9 for correlation and information from K = 20 (0.6–0.9
    at K ≤ 5).
  - Difference to Identity on all samples: Gene collapse AUROC +0.000 to +0.006 (7–12 cohorts above), correlation
    −0.002 to +0.008, information −0.003 to +0.003; signed average linkage AUROC −0.009 to −0.042 (0–3 cohorts
    above); signed Bernoulli-join AUROC −0.016 to −0.042 (0–1); Bacteria collapse −0.07 to −0.14 (none).
  - Compared with held-out, the all-samples comparison is harsher on the two clustered sets (AUROC: 0–3 cohorts
    above Identity against 1–5 held-out) and shrinks Gene collapse's lead (AUROC +0.000 to +0.006 against +0.006
    to +0.015).
- Decision: (pending, user)

## 2026-12-13 One colour per method and one boxplot style across the project  [decision]
- Problem: method colours were chosen per figure. `method_colors` assigned them in method order, so a set's colour
  depended on which methods a figure showed; E17 used matplotlib's default cycle, and E18 and the E19 draft each
  had their own scheme. Identity was grey in E12 and E15, black in E18 and blue in the E19 draft; orange meant Bacteria
  collapse in E12 and E15 but SBJ in E18.
- Decision (user): the E12 colours are the project palette, fixed by method name in `METHOD_COLORS`
  (`reporting/plots.py`): Identity grey, Bacteria collapse orange, Gene collapse green, Bernoulli-join - bacteria
  brown, Ward ρ² - bacteria fitted-fixed lavender, Average ρ² - bacteria r = 0.7 cyan. A signed variant takes the
  colour of the procedure it replaced: signed average linkage cyan, signed Bernoulli-join - bacteria brown. A new
  method gets its own entry before it is plotted. Cohort distributions use the E15 boxplot (`cohort_boxes`: Tukey
  box, black median, fill in the method colour, every cohort as a dot). The rule is in `CLAUDE.md` (Code).
- Done: `method_colors` looks up `METHOD_COLORS` first (any other method takes the first colour not yet used in the
  figure); E15 uses `cohort_boxes` (its figure is unchanged, pixel for pixel); the E17 and E18 figures were redrawn
  from their saved tables (no table rewritten); E18 keeps its marker shapes as a second cue. Figures of E3–E14 are
  not redrawn.

## 2026-12-14 E20a: FDR and size of false rejections of 28 pipelines under the global null  [experiment]
- Question: under random labels on the real X, does each pipeline (feature set × test × correction) keep
  P(R ≥ 1) at or below q = 0.10, and (amendment) do the clustered feature sets reduce the size of false rejections?
  First step of E20 (FDR and power with ground truth); answers open question 2.
- Spec (`experiments/global_null.py`; definitions in `docs/stages/3_test.md`, "Global null (E20a)"):
  - Feature sets: Identity, Bacteria collapse, Gene collapse, signed average linkage r = 0.7, signed
    Bernoulli-join - bacteria (mean aggregation, cached all-samples partitions). Tests: asymptotic Mann-Whitney;
    pooled t with n − 2 df (new as a test). Corrections at q = 0.10: BH, BY, hierarchical BH (Yekutieli 2008) on
    four trees (bacterium → raw; bacterium → cluster → raw for each clustering; gene → raw). 28 pipelines.
  - 15 `COHORTS`, all samples, 999 class-preserving permutations (the cached protocol, seed 42).
  - Primary: $\hat P_c$ = share of permutations with R ≥ 1. Rule: holds if mean over cohorts ≤ q + 2 SE and at most
    1 of 15 cohorts above 0.119. Secondary: tail calibration κ(t) by prevalence stratum; R given R ≥ 1.
  - Amendment after the first pilot, before the full run (user, 2026-12-14): false rejections per hypothesis,
    V / m (columns; trees: nodes) and V_raw / p (raw features inside the rejected columns, finest rejected nodes for
    trees, over the cohort's raw features); P(R ≥ 10); survival curves; JER bound (Blanchard, Neuvial & Roquain
    2020, Simes template, calibrated on the permutation bank) on every discovery set, failure = V̄(D) < R, same
    rule; claim test: each set against Identity on mean V_raw / p, paired sign-flip over cohorts with
    Westfall–Young per test × correction, "fewer" = adjusted p < 0.05 and lower mean. JER-FDX as a correction
    was considered and left out (user: one role for JER, the bound).
- Ran: 15 cohorts, about 25 min at 48 cores (12 processes), peak 20 GB per process. Deviations: none. Checks: Identity
  MW + BY equals the cached counts in all 999 permutations on the 11 cached cohorts; the H-FDR root identity holds in
  every permutation (131 checks, 0 mismatches).
- Result (`outputs/3_test/E20a_global_null/`, tables `validity.csv`, `null_rates.csv`, `false_rejections.csv`,
  `claim_test.csv`, `tail_calibration.csv`):
  - **Validity.** All BY pipelines hold (mean 0.002–0.015, no cohort above 0.07). BH holds for Bacteria collapse
    (both tests), Gene collapse and Identity with pooled t, and the bacterium trees of H-FDR (= Bacteria collapse + BH
    at the root). BH **fails** for Identity + MW (mean 0.047, 2 cohorts above 0.119, max 0.177), Gene collapse + MW
    (and its gene tree), and both clusterings with either test (MW: mean 0.073–0.074, 3 cohorts, max 0.27). The
    excess sits in LiJ_2017, MetaCardis_2020_a_IHD and NielsenHB_2014_unique, the three most unbalanced cohorts
    (case shares 0.79, 0.25, 0.26); MetaCardis_2020_a (0.70) is near 0.10. The 11 near-balanced cohorts have BH
    rates 0.000–0.046 except WallenZD (0.06–0.10). In the failing cohorts κ > 1 in the tail (LiJ, MW: κ(10⁻⁵) 2.4–3.3,
    κ(10⁻⁴) 1.35–2.1) and the JER λ / α falls below 1 (0.19–0.99): the asymptotic p-values are too small there, so
    the cause is miscalibration, not dependence (*empirical*). Elsewhere κ < 1 (JoS κ(10⁻⁵) 0.2–0.4).
  - **Size of false rejections** (mean V_raw / p over cohorts, per million raw features, MW + BH): Identity 92,
    signed average linkage 48, signed Bernoulli-join 58, Gene collapse 111, Bacteria collapse 792; medians 81, 18,
    21, 96, 776. H-FDR trees on bacteria: 516–518, and P(R ≥ 10) = 0.077 (Identity + BH 0.019): once a bacterium
    root is falsely rejected, its children follow.
  - **Claim test** (BH): both clusterings have fewer raw false rejections than Identity with both tests (MW: signed
    average linkage −44 per million, 13 / 15 cohorts lower, adjusted p 0.0035; Bernoulli-join −34, 13 / 15, 0.033;
    pooled t: −35, 14 / 15, 0.0001 and −24, 13 / 15, 0.001). Gene collapse and Bacteria collapse have more
    (adjusted p ≤ 0.039). BY: only signed average linkage + MW is lower (adjusted p 0.039). H-FDR: the gene tree is
    lower than the bacterium → raw tree; the clustering trees do not differ from it.
  - **JER.** The bound's failure rate holds everywhere (mean ≤ 0.08); for BH it equals P(R ≥ 1) whenever λ ≥ q
    (*derived here*: a non-empty BH set then breaks the template), and with the evaluated permutation in the bank it is
    ≤ α by construction, so it checks the code. When it fails, the bound is far off (mean FDP bound given R ≥ 1:
    0.23–0.26 for BH, true value 1). **Correction (2026-12-14, found in a smoke run before the re-run):** $\lambda_b$
    was capped at 0.5 to save sorting, and the cap was binding (the λ / α values near 5 were the cap), so λ was too
    small and the bound looser than it should be (still valid). λ / α is also not a pure dependence index:
    conservative discrete p-values raise it as well. The cap was removed ($\lambda_b \le 1$ always, so a cap of 1 is
    exact) and the run repeated; see the re-run note below.
- Conclusion: BY holds its level for every pipeline. BH exceeds it in the three most unbalanced cohorts, through
  miscalibrated asymptotic p-values rather than dependence. Under the global null, both clusterings falsely
  implicate fewer raw features than Identity with BH, while the collapses and the hierarchical trees implicate more.
- Limitations: the global null says nothing about power or FDR with signal (E20b). Fewer null false rejections may go
  with lower power. The class-imbalance explanation is an association over 15 cohorts; the mechanism (skewed
  permutation distribution of the rank statistic with ties when n₁ ≠ n₀) is a *conjecture*. The JER validity check is
  mechanical here. The claim test uses mean V_raw / p, dominated by rare large clumps (medians also reported).
  Partitions are fixed (label-free), as in real use.
- Re-run (2026-12-14, user: per-test figures, a QQ-plot of the null p-values, JER on the real labels). Same code
  path plus three changes: the null p-value CDF at 241 log-spaced thresholds (`qq.csv.gz`, `qq_<test>.png`); the
  real labels as one more row, which joins the JER calibration bank (1000 vectors) and gives each pipeline's real
  discovery set and its JER FDP bound (`real_data_jer.csv`, the diamonds of `null_rate_by_pipeline_<test>.png`); the
  uncapped λ_b. Reproduction: R and V_raw equal run 1 in all 419,580 rows and the κ counts are identical; only the
  JER bounds changed (663 rows). The cap had been binding only where λ reached 0.5 (e.g. BoktorJC_2023, and most
  cohorts with pooled t, whose median λ / α is now 6.4–7.9); the Mann-Whitney medians of λ / α are unchanged. The
  JER failure rate still holds everywhere (max 0.099). Real labels, Mann-Whitney, median JER FDP bound over cohorts
  with discoveries: BH 0.28–0.43, BY 0.02–0.10, H-FDR 0.38–0.55. The H-FDR value is not comparable: H-FDR accepts
  p-values up to about 0.05 inside a rejected bacterium (BoktorJC_2023: 4,448 of a bacterium's 8,152 genes), which a
  family-wide Simes template cannot certify (BoktorJC: bound 4,085 of 4,449; flat BH on all nodes finds 36).
- Decision: (pending)

## 2026-12-14 Why the E20a QQ-plots drift: invalid Mann-Whitney tails for sparse columns  [exploratory]
- Pooled QQ-plot cannot show dependence (*derived here*: its expectation at t is the mean of P(p_k ≤ t), which is t
  for marginally uniform p-values under any dependence; toy with equicorrelated nulls: pooled share / t ≈ 1 while the
  variance of the per-dataset count is 292× (ρ = 0.5) and 1335× (ρ = 0.9) the independent value). Its drift is
  marginal miscalibration. Verdict: keep the pooled QQ for calibration; dependence needs per-permutation views.
- Where the miscalibration sits (`tail_calibration.csv`, Identity, MW): sparse columns (< 10% non-zero) of the
  unbalanced cohorts, κ(10⁻⁵) = 4.07 (LiJ_2017), 3.11 (NielsenHB_2014_unique), 1.92 (MetaCardis_2020_a_IHD); in
  balanced cohorts the same stratum is conservative (JoS_2022 0.00, QinJ_2012 0.21). Below the diagonal is valid
  (P(p ≤ t) ≤ t), only conservative.
- Mechanism (exact enumeration of the permutation null, scratchpad): a column non-zero in s samples, all in the
  minority class, n = 196 with 155 cases: exact p 2.0e-6 vs our asymptotic 2.2e-8 (s = 8, 93× too small), 1.7e-9
  vs 4.3e-12 (s = 12, 382×). The same columns with 98 cases: ratio 1.7 and 0.9. The split of the non-zeros between
  the classes is hypergeometric, skewed when n₁ ≠ n₀; the normal approximation is symmetric. Verdict: needs an
  experiment (exact or saddlepoint p-values for the Mann-Whitney statistic, then re-check E20a).

## 2026-12-14 Exact permutation tests for sparse columns, and E20a run 3  [experiment]
- Question: do exact permutation p-values fix the miscalibration found in E20a, and with valid p-values, do the
  clustered feature sets still reduce false rejections and the dependence among the tests?
- Method proposal (approved by the user, 2026-12-14; definitions in `docs/stages/3_test.md`, "Exact permutation
  tests for sparse columns"): exact Mann-Whitney and an exact two-part test (Fisher on presence, conditional
  Wilcoxon on abundance among the non-zeros, combined by $-2 \log p_1 p_2$ and referred to its exact null), both from
  one table per cohort of the joint null of (cases among the non-zeros, their rank sum) for columns with at most
  $\nu_{\max} = 200$ non-zero samples; denser columns: asymptotic Mann-Whitney, and for the two-part test exact Fisher,
  normal $p_2$ and $\chi^2_4$. Ties among the non-zeros (0.1–2% of columns) are broken by sample order.
- Pre-checks: 110 tests pass. New: both tests equal enumeration of all 330 label vectors on a 11-sample toy with ties
  (relative error ≤ 10⁻¹⁰), $P(p \le t) \le t$ at every attained t, the dense fallbacks equal the asymptotic test and
  the $\chi^2_4$ formula; deliberately broken versions (reversed tie order, table × 0.9) fail. Cost: tables 7 s and
  about 1 GB per cohort; a batch of 100 label vectors 6 s on WallenZD Identity (asymptotic 3 s).
- Pilot (LiJ_2017, WallenZD_2022): the LiJ BH failures disappear (e.g. signed average linkage 0.271 → 0.070 exact,
  0.100 two-part). Finding: even exact p-values deviate from the QQ diagonal by permutation noise, which dependence
  makes large, so "QQ on or below the diagonal" cannot be judged as written.
- Amendment before the full run (user, 2026-12-14): per-permutation null counts $N_b(t)$ at the four κ thresholds
  (`tail_dispersion.csv`): SE of κ, and a dispersion index (dropped after the run, below). New success rule for the tails
  (`tail_validity.csv`): a cohort exceeds if κ(t) > 1 + 2 SE (where $B m t \ge 100$); a test passes on a set if at
  most 1 cohort exceeds at every threshold. The H-FDR JER diamond is dropped from the figure (flat template).
- Ran: 15 cohorts, 4 tests, 56 pipelines, 55 min at 48 cores, peak 20.5 GB. Checks: 251, 0 mismatches. Asymptotic MW
  and pooled t reproduce run 2 exactly (R and V_raw in 419,580 rows, κ counts in 1,800 rows).
- Result (`outputs/3_test/E20a_global_null/`; run-2 parts in `tables/parts_run2`):
  - **FDR validity.** All 28 exact-test pipelines hold (max cohort rate: exact MW + BH 0.094, two-part + BH 0.104,
    H-FDR 0.110 = Bacteria collapse + BH at the root; BY ≤ 0.026). The run-2 failures are unchanged for the
    asymptotic tests (MW + BH: Identity, Gene collapse and its tree, both clusterings; pooled t + BH: both
    clusterings).
  - **Tail rule.** Both exact tests pass on all 5 feature sets (at most 1 of 15 cohorts above 1 + 2 SE at any
    threshold). Asymptotic MW and pooled t fail on 4 of 5 sets (they pass only on Bacteria collapse; MW: up to 4 of
    15 cohorts at 10⁻⁵ on the clusterings). This meets the success test of the proposal.
  - **How often × how large** (`how_often_how_large.csv`; descriptive, added after the run as the reading of the
    claim test; the user dropped the dispersion-index framing as too indirect). The mean false-rejection share splits
    exactly into the share of permutations with any false rejection and their mean size given one,
    $\hat P_c \, L_c$ (identity checked: max error 10⁻¹⁶). Exact MW + BH, median over cohorts, raw features per
    million:

    | Feature set | How often | How large | Mean |
    |---|---|---|---|
    | Identity | 0.035 | 2,200 | 91 |
    | Gene collapse | 0.043 | 2,500 | 111 |
    | Signed average linkage | 0.070 | 240 | 18 |
    | Signed Bernoulli-join - bacteria | 0.071 | 290 | 23 |
    | Bacteria collapse | 0.094 | 9,600 | 827 |

    Per cohort, the clusterings reject falsely about twice as often as Identity (median ratio 1.9, higher in 15 of
    15), but each event is about 8× smaller (0.14 SAL, 0.12 SBJ, smaller in 15 of 15), so the mean is about 4× lower
    (0.23, 0.25). Two-part + BH: the same pattern (1.5× as often, 0.18 and 0.23 the size, 15 of 15 each). BY: the
    same direction (size 0.07 and 0.03) but on 3–6 null rejections per cohort. H-FDR: the bacterium trees equal the
    Identity tree (a false root rejection implicates a whole bacterium); the gene tree is smaller (mean 0.18×).
    Survival curves (figure update below): between 10⁻⁴ and 10⁻³ of the raw features the clusterings' curves are 3–5×
    lower than Identity's; at 3% of the raw features or more (about 10 events per set) they do not differ.
  - **Claim test** (pre-specified; mean V_raw / p against Identity): exact MW + BH: both clusterings fewer (13 of 15
    cohorts, adjusted p 0.002 and 0.005; median ratio to Identity 0.23 and 0.25); + BY: Bernoulli-join fewer
    (adjusted p 0.018), average linkage not (0.117). Two-part: both clusterings fewer with BH (15 and 14 of 15,
    adjusted p ≤ 0.0005) and BY (≤ 0.007). Gene collapse and Bacteria collapse are never fewer; the gene tree is fewer
    than the bacterium tree under H-FDR (15 of 15).
  - **Real labels** (BY): exact / asymptotic MW discoveries, Identity: median 1.07, higher in 12 of 14 cohorts with
    discoveries (WirbelJ 4,482 → 8,767, YachidaS 509 → 1,173, ZhuF 71 → 174), lower in the unbalanced ones
    (MetaCardis_2020_a_IHD 8,547 → 7,746, LiJ 1 → 0). BH, LiJ_2017 Identity: 491 → 60. The two-part test finds fewer
    than exact MW on Identity in most cohorts (median 8,443 against 8,767) but more on signed average linkage in some
    (WirbelJ 2,125 against 1,450). Power is E20b's question.
- Conclusion: exact p-values make every pipeline valid under the global null, including BH, and pass the tail rule on
  every feature set. With valid p-values the claim holds in the form "smaller, not rarer": the clustered sets reject
  falsely about twice as often as Identity (both below q), but each false-rejection event implicates about 8× fewer
  raw features, so under BH they falsely implicate about a quarter of Identity's raw features. The asymptotic Mann-Whitney was anti-conservative in the three unbalanced cohorts and
  conservative elsewhere (it lost up to half of the BY discoveries in balanced cohorts).
- Limitations: global null only (no power, no FDR with signal); the how-often × how-large split was added after the
  run, so it is descriptive (the pre-specified test is on the mean); columns above $\nu_{\max}$ keep approximate p-values (the tail rule passes nonetheless);
  ties among non-zeros are broken by sample order, so for those columns the statistic is not the midrank one.
- Impact on earlier experiments (*empirical* where measured, else *conjecture*):
  - BH with asymptotic MW (E20a runs 1–2): the 7 failing pipelines were p-value failures; superseded by run 3.
  - BY discovery counts (E3, E4, E9, E11b, E18 folds): the asymptotic counts were mostly too low in balanced cohorts
    (up to 2.4×) and slightly too high in the unbalanced ones; the BY level held throughout. Comparisons between
    feature sets within a cohort used the same test, so their direction is likely unchanged (*conjecture*).
  - Top-K Mann-Whitney orderings (E9, E12, E17, E18): real-label Top-100 overlap between asymptotic and exact order
    0.78 (LiJ), 0.73 (NielsenHB), 0.98 (JoS); the asymptotic order favours sparser columns in unbalanced cohorts. The
    AUROCs are honest out-of-fold estimates, so the prediction claims stand.
  - E18 replication $\hat\pi_1$: probably little (Storey at λ = 0.5 uses the bulk of the held-out p-values; LiJ had
    almost no discoveries); not re-checked.
  - Unaffected: permutation-calibrated quantities (shuffle p-values, the null rate of ≥ 1 discovery, JER λ) and the
    effect metrics of E13–E15 and E19 (no p-values).
- Figure update (user, 2026-12-14): the false-rejection survival curves now span 0 < x ≤ 1, are extended flat at
  P(R ≥ 1) to the left and dropped to 0 after the largest value, and are drawn left-continuous (they were drawn
  right-continuous, shifting each step by one value). Dashed: the exact law for independent columns (Finner & Roters
  2002, `bh_null_count`), a cliff right after 1/m. Exact MW: every set's curve extends 2–4 decades past its cliff
  except Bacteria collapse (about 5×, near independence).
- Decision: (pending, user)

## 2026-12-15 Exact Mann-Whitney: midranks for tied non-zeros, checked against R's coin  [engineering]
- Change (user): tied non-zeros now get midranks and the null of their own tie pattern, as in R's `coin`; before, ties
  were broken by sample order. The two-part test is unchanged. Definitions: `docs/stages/3_test.md`, "Exact permutation
  tests for sparse columns". Share of tied columns among those with at most 200 non-zeros: median over cohorts
  0.13–0.25% depending on the feature set, at most 0.7%, none in Bacteria collapse (this corrects the 0.1–2% of the
  previous entry).
- Check against `coin` 1.4.5 (`scripts/compare_with_coin.py`, `outputs/3_test/looks/2026-12-15_coin_comparison/`):
  raw features with $\nu \le 200$ from the smallest to the largest p-value, under the real labels and one permutation.

  | Cohort | Tied non-zeros | Tests | Smallest p | Largest relative difference, ours vs `coin` | Largest factor, asymptotic vs `coin` |
  |---|---|---|---|---|---|
  | LiJ_2017 | no | 76 | 2.6e-07 | 8.4e-13 | 67 |
  | LiJ_2017 | yes | 68 | 8.6e-06 | 2.0e-13 | 1.8 |
  | WirbelJ_2018 | no | 76 | 5.0e-17 | 7.5e-13 | 393 |
  | WirbelJ_2018 | yes | 68 | 9.9e-14 | 5.3e-13 | 39 |
  | WallenZD_2022 | no | 24 | 2.0e-10 | 3.7e-13 | 1.7 |
  | WallenZD_2022 | yes | 24 | 3.9e-08 | 6.6e-13 | 1.1 |

- Conclusion: for $\nu \le 200$ our exact Mann-Whitney is `coin`'s exact test, up to rounding error.
- Why not call `coin` itself (*empirical*, extrapolated from timed columns): one call per tie pattern takes about 260
  CPU-hours for the 15 cohorts (all feature sets), against about 46 CPU-minutes here plus 2–9 s of shared tables per
  cohort.
- E20a run 3 used the sample-order rule, so its exact Mann-Whitney results differ slightly from the current code on the
  tied columns (that rule is also a valid permutation test). Run 4 (user, 2026-12-15): all of E20a again with the new
  code; run 3's parts are kept in `tables/parts_run3`. Expected: the other three tests reproduce run 3 exactly.
- Run 4 result: 60 min at 48 cores, peak 21.8 GB per process; exact Mann-Whitney up to 912 s per cohort (run 3: 688 s),
  the tie tables included. 251 checks, 0 mismatches.
  - Asymptotic MW, pooled t and two-part: every row of every part file equals run 3.
  - Exact MW, permutations: R changes in 10 of 209,790 pipeline × permutation rows, and never between 0 and ≥ 1.
    Every verdict (FDR, JER, tail rule), the how-often × how-large medians and the claim test are unchanged (one
    adjusted p moves in the fourth decimal).
  - Exact MW, real labels: 12 of 210 discovery counts change by 1–4 (e.g. NielsenHB Identity + BH 204,315 → 204,316).
- Conclusion: the tie rule does not change any E20a result; run 3's numbers in the E20a entry stand.

## 2026-12-15 Is "how often × how large" only a smaller m?  [exploratory]
- Scope (user): from now on only the exact Mann-Whitney ("Mann-Whitney") and the two-part test.
- At a fixed p-value cut-off t the mean false share is t for every set (E20a: mean / t = 0.97–1.00 at t = 10⁻³), so the
  argument would be empty there. With BH, V / m = (BH cut-off) / q, so the sets differ only through the cut-off.
- *Derived here*, checked by simulation (200,000 draws, 400 blocks): for independent blocks of identical null columns,
  with $\pi_g$ the share of the columns in block $g$, BH gives a mean false share of $q (1 - q)^{-2} \sum_g \pi_g^2$.
  Merging each block into one column gives $q (1 - q)^{-2} / G$. The ratio is $1 + \mathrm{CV}^2$ of the block sizes;
  P(R ≥ 1) = q in both. Equal blocks: m drops and nothing changes. BH on copies is BH with votes = block size.
- Quick look (Mann-Whitney + BH, 15 cohorts, 999 permutations, SAL partition; `outputs/3_test/looks/2026-12-15_votes/`;
  reproduces E20a exactly). Median ratios to Identity, raw features:

  | Arm | m | How often | How large | Mean | Cohorts with a lower mean |
  |---|---|---|---|---|---|
  | Identity, random subset (m of SAL) | 141k | 1.21 | 0.84 | 1.02 | 2 |
  | Identity p-values, one vote per cluster | 654k | 1.72 | 0.12 | 0.20 | 15 |
  | One random member per cluster | 141k | 1.79 | 0.10 | 0.16 | 15 |
  | SAL (cluster means) | 141k | 1.93 | 0.14 | 0.23 | 13 |
  | SAL, votes = cluster size | 141k | 2.03 | 2.82 | 5.31 | 0 |

- Reading: a smaller m does nothing; one vote per cluster gives the whole reduction, even with Identity's columns and
  p-values; averaging adds nothing here (QinJ and WallenZD are above Identity only with cluster means).
- Wrong prediction: SAL with votes = size was expected to equal Identity; it is 5× larger. Cluster members are
  correlated, not identical, so the formula gives the mechanism, not the magnitude. SAL is still about 18× above
  independent clusters: the dependence between clusters remains.
- Verdict: keep (framing "one vote per cluster"). Not looked at: the two-part test, Bernoulli-join, any signal.

## 2026-12-15 E20a without hierarchical BH  [engineering]
- Change (user): hierarchical BH (H-FDR) is removed from the code, the tables and the figures; grouped testing replaces it
  (E20b). `--plot-only` skips its saved rows; every other row of the E20a tables is unchanged (checked on 6 tables). The
  H-FDR results above stay as a record; the code is in git (b8ceb76).
- Figures (user): the survival curves no longer show the independent-columns reference.

## 2026-12-15 E20b: Grouped testing with shared gene p-values  [experiment]
- Question: with the same gene p-values, does each grouping keep its error level under shuffled labels, and does our
  clustering do better than no grouping and than random grouping?
- Spec (approved 2026-12-15; `experiments/grouped_testing.py`; definitions in `docs/stages/3_test.md`, "Grouped testing
  (E20b)"):
  - Groupings: Identity (baseline), signed average linkage r = 0.7, signed Bernoulli-join - bacteria, Bacteria collapse, Gene
    collapse, Random clusters (average-linkage sizes, members shuffled within each bacterium, seed 42).
  - Tests: Mann-Whitney (exact), two-part (exact). Procedures at q = 0.10: TreeBH and ARI, each read in clusters and in
    genes.
  - Fixed: 15 `COHORTS`, all samples, the 999 shuffles of E20a plus the real labels, cached all-samples partitions.
  - Primary: P(any false discovery). Secondary: share of false discoveries, burst size (relative to independent genes),
    guaranteed discoveries on the real labels.
  - Decision rules per test: D1 each grouping and procedure keeps its level (mean over cohorts ≤ 0.10 + 2 SE, at most 1 of
    15 above 0.119); D2 fewer false genes than Identity (TreeBH); D3 average linkage has smaller bursts than Random clusters
    (TreeBH clusters); D4 average linkage gathers more guaranteed genes than Random clusters (ARI, real labels). D2–D4:
    paired sign-flip over cohorts, p < 0.05 (D2 Westfall–Young adjusted).
  - Pilot: JoS_2022 and LiJ_2017, all shuffles; passes if Identity + TreeBH equals E20a's Identity + BH (every shuffle,
    real labels, λ) and a false gene occurs exactly with a false cluster.
- Ran: pilot passed; full run on 15 cohorts at 48 cores, at most 1,223 s and 12.6 GB per cohort. 120 checks, 0
  mismatches. No deviations from the spec; only a QQ-plot title was changed after the run.
- Result (`outputs/3_test/E20b_grouped_testing/`; SAL = signed average linkage, SBJ = signed Bernoulli-join):
  - **D1, valid: passes** for all 6 groupings, both procedures and both tests. No cohort is above 0.119 (largest 0.103,
    SBJ + TreeBH, two-part).
  - **D2, fewer false genes than Identity (TreeBH): passes** for all 5 groupings and both tests (adjusted p ≤ 0.008),
    Random clusters included, so D2 alone is no evidence for our clustering.
  - **D3, smaller bursts than Random clusters (TreeBH clusters): passes**, 15 of 15 cohorts, p = 0.0001 for both tests.
    Median ratio SAL / Random 0.12 (Mann-Whitney), 0.06 (two-part).
  - **D4, more guaranteed genes than Random clusters (ARI, real labels): passes**, p = 0.0002. Mann-Whitney 14 of 15
    cohorts, median ratio 1.35; two-part 13 of 15 (the other two have none in either), 1.26.

    Mann-Whitney, medians over cohorts; the last two columns are medians of the per-cohort ratio to Identity:

    | Grouping | Error rate, TreeBH | Burst, TreeBH clusters | Burst, TreeBH genes | False genes, TreeBH | Guaranteed genes, ARI |
    |---|---|---|---|---|---|
    | Identity | 0.035 | 946 | 946 | 1 | 1 |
    | Gene collapse | 0.040 | 795 | 909 | 0.87 | 1.00 |
    | Bacteria collapse | 0.030 | 1.1 | 506 | 0.42 | 4.55 |
    | Random clusters | 0.045 | 279 | 422 | 0.50 | 2.00 |
    | SAL | 0.070 | 28 | 49 | 0.11 | 2.67 |
    | SBJ | 0.068 | 11 | 20 | 0.04 | 4.02 |

  - Descriptive: with TreeBH genes, SAL has fewer false genes than Random clusters in 15 of 15 cohorts (median ratio
    0.21; two-part 0.10). On the real labels TreeBH guarantees fewer genes than Identity with every grouping: SAL 0.75 of
    Identity (lower in all 15 cohorts) and 0.96 of Random clusters (higher in only 2 of 15). With ARI genes SAL's bursts
    are larger than those of Random clusters (231 against 110): gathering correlated genes also enlarges a false count.
- Conclusion: every grouping keeps its error level under shuffled labels. Membership matters, not only cluster size:
  correlation clusters have about 8 times smaller TreeBH bursts than random clusters of the same sizes, and gather about a
  third more guaranteed genes with ARI. With TreeBH the price is about a quarter fewer guaranteed genes than plain BH.
- Limitations: FDR is tested only with no associated gene; power is unknown (E20c). A guaranteed count is a lower bound, not
  power, and rests on the JER assumption. One random grouping (seed 42), not many. Larger clusters raise the ARI count by
  themselves, so only SAL against Random clusters is a fair comparison there; SBJ has no random control of its own
  sizes. False discoveries still come in bursts after clustering (28, against 1 for independent clusters).
- Figures changed after the run (user, 2026-12-16; descriptive, no table or verdict changed): the burst figure shows the gene
  level only and the plain mean without $B_0$; new `false_discovery_density_<test>.png` (definitions in
  `docs/stages/3_test.md`, "Figures"). TreeBH genes, shuffles pooled over the 15 cohorts; mean and quantiles of the number
  of false genes given at least one:

  | Grouping | Mann-Whitney: FDR | Mean | 50% | 90% | 95% | Two-part: FDR | Mean | 50% | 90% | 95% |
  |---|---|---|---|---|---|---|---|---|---|---|
  | SAL | 6.7% | 224 | 1 | 22 | 166 | 7.4% | 52 | 1 | 4 | 12 |
  | SBJ | 7.0% | 245 | 1 | 14 | 109 | 7.4% | 86 | 1 | 4 | 8 |
  | Bacteria collapse | 3.5% | 691 | 11 | 2,219 | 2,959 | 4.5% | 306 | 1 | 1,254 | 2,042 |
  | Random clusters | 4.7% | 917 | 2 | 1,807 | 3,903 | 6.2% | 292 | 1 | 144 | 1,189 |
  | Gene collapse | 3.9% | 1,564 | 3 | 3,439 | 6,883 | 5.0% | 617 | 1 | 1,562 | 2,900 |
  | Identity | 3.9% | 1,777 | 7 | 4,197 | 7,090 | 5.0% | 669 | 1 | 1,945 | 3,338 |

  SAL and SBJ have a false discovery more often than Identity, but rarely a large one. Large bursts remain: the 99%
  quantile of SAL is 4,320 (Mann-Whitney) and 1,253 (two-part).
- Decision: (pending, user)

## 2026-12-16 JER and ARI removed  [engineering]
- Change (user): the JER bound is too loose for our use, so it is removed from the code, tables and figures of E20a and E20b.
  ARI is the same bound ($a_k = s_k - \bar V(C_k)$), so it goes too, with rule D4 and the guaranteed discoveries. No
  real-label figure replaces them; the numbers of discoveries stay in `real_labels.csv`. The results above stay as a
  record; the code is in git (e8d52d8).
- Check: all 13 E20a tables are unchanged apart from the dropped columns (`real_data_jer.csv` is now `real_labels.csv`).

## 2026-12-16 E20b extension: TreeBH 2-level, root → bacterium → cluster → gene  [experiment]
- Question: what does a bacteria level change: the error level, the size of the false discoveries, and whether our clusters
  still do better than random ones?
- Spec (approved 2026-12-16; `experiments/grouped_testing.py`; definitions in `docs/stages/3_test.md`, "TreeBH 2-level"):
  - Variants: SAL, SBJ and Random clusters, with both tests, reported in bacteria, clusters and genes. Identity, Bacteria
    collapse and Gene collapse are baselines with TreeBH only (user).
  - Fixed: as E20b (15 cohorts, all samples, the same 999 shuffles and the real labels, q = 0.10, cached partitions).
  - Rules per test: T1 each variant keeps its level (mean over cohorts ≤ 0.10 + 2 SE, at most 1 of 15 above 0.119); T2 false
    genes, 2-level against TreeBH for the same grouping, two-sided; T3 SAL has smaller bursts than Random clusters, both
    2-level (clusters). T2 and T3: paired sign-flip over cohorts, p < 0.05 (T2 Westfall–Young adjusted).
  - Pilot: JoS_2022 and LiJ_2017; passes if TreeBH equals the saved E20b run in every shuffle and on the real labels, and
    the three levels are wrong in the same shuffles.
- Ran: pilot passed; full run on 15 cohorts at 48 cores, at most 1,186 s and 12.8 GB per cohort. 90 checks, 0 mismatches; TreeBH
  equals the first run in every shuffle, on the real labels and in the QQ counts. No deviations from the spec.
- Result (`outputs/3_test/E20b_grouped_testing/`):
  - **T1, valid: passes** for all 3 variants and both tests; no cohort above 0.119 (largest 0.107, SAL, two-part).
  - **T2, false genes against TreeBH: no difference** for SAL and SBJ (adjusted p 0.08 with Mann-Whitney, ≥ 0.44 with
    two-part; lower in 7–8 of 15 cohorts). Random clusters: lower with Mann-Whitney (p = 0.006), not with two-part (0.09).
  - **T3, smaller bursts than Random clusters: passes**, 15 of 15 cohorts, p = 0.0001 for both tests. Median ratio
    SAL / Random 0.09 (Mann-Whitney), 0.07 (two-part); with TreeBH 0.12 and 0.06.

    Shuffles pooled over the 15 cohorts; mean and quantiles given at least one false discovery:

    | Test | Grouping | Procedure | FDR | False genes: mean | 90% | 95% | 99% | False clusters: mean |
    |---|---|---|---|---|---|---|---|---|
    | Mann-Whitney | SAL | TreeBH | 6.7% | 224 | 22 | 166 | 4,320 | 72 |
    | Mann-Whitney | SAL | 2-level | 5.6% | 107 | 63 | 473 | 2,710 | 8.3 |
    | Mann-Whitney | SBJ | TreeBH | 7.0% | 245 | 14 | 109 | 6,658 | 122 |
    | Mann-Whitney | SBJ | 2-level | 5.6% | 107 | 59 | 563 | 2,580 | 7.3 |
    | Mann-Whitney | Random | TreeBH | 4.7% | 917 | 1,807 | 3,903 | 14,192 | 522 |
    | Mann-Whitney | Random | 2-level | 4.0% | 472 | 1,794 | 2,719 | 4,635 | 70 |
    | Two-part | SAL | TreeBH | 7.4% | 52 | 4 | 12 | 1,253 | 19 |
    | Two-part | SAL | 2-level | 6.1% | 42 | 4 | 28 | 1,503 | 2.8 |
    | Two-part | SBJ | TreeBH | 7.4% | 86 | 4 | 8 | 1,573 | 52 |
    | Two-part | SBJ | 2-level | 6.1% | 44 | 5 | 31 | 1,461 | 2.1 |
    | Two-part | Random | TreeBH | 6.2% | 292 | 144 | 1,189 | 5,075 | 173 |
    | Two-part | Random | 2-level | 5.2% | 205 | 527 | 1,491 | 3,394 | 29 |

  - Descriptive, per cohort: the mean share of false *clusters* is lower than with TreeBH in 15 of 15 cohorts for every
    variant and test (median ratio 0.13–0.27). A false discovery is also less frequent in 10–13 of 15 cohorts.
  - Descriptive: all variants have fewer false genes than Bacteria collapse in 15 of 15 cohorts (median ratio SAL 0.16
    and 0.10, SBJ 0.17 and 0.15, Random 0.78 and 0.78; Mann-Whitney and two-part).
  - Real labels (counts, truth unknown): SAL 2-level keeps a median 0.88 of TreeBH's genes and 0.72 of its clusters with
    Mann-Whitney (two-part 0.88 and 0.82).
- Conclusion: the bacteria level keeps the error level and cuts the number of false clusters about 4–8 times, but not the
  number of false genes: fewer false clusters are selected, each with more genes. Our clusters still have about 10 times
  smaller bursts than random ones, so the gain from the membership does not come from the bacteria.
- Limitations: no associated gene, so FDR with signal and power are unknown (E20c). The comparison of false clusters was not a
  pre-specified rule. The pooled mean of false genes halves with Mann-Whitney, but only because the few largest bursts
  shrink (99% quantile); the 90% and 95% quantiles rise.
- Decision: (pending, user)

## 2026-12-16 E21: Focused BH, keeping one discovery per cluster  [experiment]
- Question: does Focused BH (Katsevich, Sabatti & Bogomolov 2023) keep the error rate at q = 0.10 when its filter is our
  clustering, how many false discoveries does it make compared with TreeBH, and how redundant are its discoveries on the real
  labels?
- Why: BH counts every gene, so copies of one signal count many times (literature search of 2026-12-16, `docs/references.md`).
  Focused BH is a separate correction whose FDR holds for the list kept after the filter. A planted signal is postponed (user).
- Spec (approved 2026-12-16; `experiments/focused_bh.py`; definitions in `docs/stages/3_test.md`, "Focused BH (E21)"):
  - Filter: one gene per cluster, the lead gene. Groupings: Identity (no filter), Bacteria collapse, Gene collapse, SAL, SBJ,
    and Random clusters (control, shuffled labels only). Tests: Mann-Whitney, two-part.
  - Versions: Focused BH (expects $d t$ false genes at threshold t) and Permutation Focused BH (expects the mean number of
    clusters hit under shuffled labels; no proof). Compared with TreeBH and TreeBH 2-level of E20b.
  - Fixed: as E20b (15 cohorts, all samples, the same 999 shuffles and the real labels, cached partitions).
  - Rules per test: F1 each grouping and version keeps its level (mean over cohorts ≤ 0.10 + 2 SE, at most 1 of 15 above
    0.119); F2 share of false clusters, Permutation Focused BH against TreeBH, SAL and SBJ, two-sided; F3 SAL has smaller
    bursts than Random clusters, Permutation Focused BH (clusters). F2, F3: paired sign-flip over cohorts, p < 0.05 (F2
    Westfall–Young adjusted).
  - Real labels, descriptive: Top-K NNR (K = 10–1,000, primary 50) and redundancy reduction of the whole list against plain BH's
    list. No rule: one gene per cluster lowers redundancy partly by construction.
  - Pilot: JoS_2022 and LiJ_2017; passes if, in every shuffle and on the real labels, Identity with Focused BH equals BH, no
    grouping rejects more genes than BH with Focused BH, clusters and genes are wrong in the same shuffles, and the TreeBH lists
    have the sizes of E20b.
- Ran: pilot passed (16 checks, 0 mismatches); full run on 15 cohorts at 48 cores, at most 715 s and 16.0 GB per cohort. 120
  checks, 0 mismatches. Addition after the pilot, outside the rules: λ at equal K is saved too (see limitations).
- Result (`outputs/3_test/E21_focused_bh/`):
  - **F1, valid: passes** for all 6 groupings, both versions and both tests. Largest cohort 0.099 (Bacteria collapse, two-part).
  - **F2, false clusters, Permutation Focused BH against TreeBH:** SBJ lower (adjusted p = 0.008 and 0.013, 10 and 11 of 15
    cohorts, median ratio 0.77 and 0.71; Mann-Whitney and two-part); SAL no difference (p = 0.24 and 0.15).
  - **F3, smaller bursts than Random clusters: passes**, 15 of 15 cohorts, p = 0.0001 for both tests; median ratio 0.24 and 0.14.

    Error rate, and mean number of false clusters given at least one (shuffles pooled over the cohorts):

    | Test | Grouping | TreeBH | Focused BH | Permutation Focused BH | TreeBH 2-level |
    |---|---|---|---|---|---|
    | Mann-Whitney | SAL | 6.7%, 72 | 2.9%, 24 | 7.2%, 72 | 5.6%, 8.3 |
    | Mann-Whitney | SBJ | 7.0%, 122 | 2.8%, 27 | 7.9%, 80 | 5.6%, 7.3 |
    | Mann-Whitney | Random | 4.7%, 522 | 3.1%, 165 | 6.1%, 303 | 4.0%, 70 |
    | Mann-Whitney | Identity | 3.9%, 1,777 | 3.9%, 1,777 | 5.3%, 1,323 | – |
    | Two-part | SAL | 7.4%, 19 | 4.4%, 4.1 | 8.5%, 13 | 6.1%, 2.8 |
    | Two-part | SBJ | 7.4%, 52 | 4.3%, 5.8 | 8.9%, 28 | 6.1%, 2.1 |
    | Two-part | Random | 6.2%, 173 | 4.5%, 47 | 6.5%, 89 | 5.2%, 29 |
    | Two-part | Identity | 5.0%, 669 | 5.0%, 669 | 5.5%, 651 | – |

  - Real labels (counts, truth unknown; median ratio to TreeBH over cohorts with at least 50 TreeBH discoveries): clusters found by
    Focused BH 0.43 (SAL, both tests), 0.41 and 0.39 (SBJ); by Permutation Focused BH 0.98 and 0.93 (SAL), 0.94 and 0.90 (SBJ).
  - Real labels, Top-50 NNR of Permutation Focused BH, medians over the cohorts that reach 50 with all four (14 and 12): Identity 0.76
    and 0.74, Gene collapse 0.74 and 0.74, SAL 0.49 and 0.47, SBJ 0.47 and 0.48. SAL is below Identity in 14 of 14 and 12 of 12
    cohorts, SBJ in 13 and 12. The procedure hardly changes it. Chance level about 0.02. λ at K = 50: Identity 110, SAL 41, SBJ 36
    (Mann-Whitney).
  - Redundancy reduction of the whole list, medians: about 0.3–0.4 for SAL and SBJ with TreeBH and Permutation Focused BH, about
    0 or below with Focused BH (–0.14 to 0.02).
- Conclusion: Focused BH is valid here but strict: with our clusterings it keeps less than half of TreeBH's clusters. The permutation
  version keeps its level under shuffled labels and finds about as many clusters as TreeBH, so neither version clearly adds to TreeBH. The
  lower redundancy comes from the clustering, not from the correction.
- Limitations: the level of the permutation version is shown only with no associated gene, and it has no proof. The redundancy
  reduction of the whole list also depends on its length: the most significant genes all follow the labels, hence each other, so
  a short strict list has a high λ; Focused BH's low values are partly this. One gene per cluster lowers redundancy partly by
  construction. Small cohorts are unstable: in LiJ_2017 (Mann-Whitney) BH finds 60 genes and the permutation version none. The
  threshold grid (20 per decade) rounds p-values up by at most 12%.
- Decision: (pending, user)

## 2026-12-17 Does TreeBH reduce the redundancy of its discoveries?  [exploratory]
- Question: on the real labels, are the top discoveries of the E20b pipelines less redundant than plain BH's? Groupings:
  Identity, Bacteria collapse, Gene collapse (TreeBH; with Identity it is BH); Random clusters, SAL, SBJ (TreeBH 2-level).
- Measure: Top-50 NNR (mean over the 50 most significant discoveries of the largest Spearman ρ² with another one; chance
  level about 0.03), for two lists per pipeline: TreeBH's gene list (every kept gene, by p-value), and one lead gene per
  discovered cluster (E21's lists; Random clusters computed here). A cohort counts only with at least 50 discoveries.
- Look (15 cohorts, both tests; `outputs/3_test/looks/2026-12-17_redundancy_e20b/`, code in the scratchpad). The kept genes and
  clusters match E21's saved counts in every cohort. Means over cohorts (Mann-Whitney / two-part):

  | Grouping (procedure) | Gene list | One lead per cluster |
  |---|---|---|
  | Identity (BH) | 0.74 / 0.75 | 0.74 / 0.75 |
  | Bacteria collapse (TreeBH) | 0.76 / 0.75 | 0.34 / 0.31 (7 cohorts) |
  | Gene collapse (TreeBH) | 0.74 / 0.75 | 0.74 / 0.75 |
  | Random clusters (TreeBH 2-level) | 0.76 / 0.76 | 0.74 / 0.74 |
  | SAL (TreeBH 2-level) | 0.76 / 0.75 | 0.49 / 0.47 |
  | SBJ (TreeBH 2-level) | 0.76 / 0.75 | 0.50 / 0.48 |

- Reading: TreeBH's Top-50 genes are BH's Top-50 (at least 40 of 50 shared, nearly always all 50): the most significant
  genes select their clusters and pass BH inside them. So TreeBH does not lower the redundancy of the top discoveries; its gain is
  in counting (fewer false clusters, smaller bursts; E20b). Only reporting one gene per cluster lowers it, and only with clusters
  that hold the near-copies: SAL and SBJ remove about a third, random clusters of the same sizes nothing.
- The redundancy reduction of the whole list (E21) was dropped here: it depends on the list length (a short, strict list has a
  high λ), so it ranks TreeBH 2-level's short lists below BH's for that reason.
- Not looked at: K other than 50, whether a lead gene's near-copies really share its SAL cluster.

## 2026-12-17 Redundancy of the discovery lists against a selection-matched null  [exploratory]
- Question: are the top discoveries more redundant than the most significant genes under shuffled labels, and do the
  listed genes give the same information about y? Literature search first (`docs/references.md`, "Is a discovery set more
  redundant than its shared association with y explains?"): no set-level test exists, and the earlier chance level (each
  column shuffled independently) leaves out the correlation that selection on y creates.
- Lists (real labels): one lead gene per discovered cluster, ordered by p, Top-K with K = 20 (primary; Bacteria collapse
  reaches it in 10 cohorts against 7 at K = 50) and K = 50. Identity (BH), Bacteria collapse and Gene collapse (TreeBH), Random
  clusters, SAL and SBJ (TreeBH 2-level); Mann-Whitney and two-part. A cohort counts only if the list has at least K discoveries.
- Null (user): Identity's Top-K genes by p-value under each of the 999 stored shuffles, scored against those shuffled labels.
  One null per cohort, test and K, shared by all lists.
- Metrics, each in a Pearson (raw values) and a Spearman (ranks) version:
  1. mean $\rho_{kl}^2$ over the pairs of the list;
  2. NNR;
  3. evidence gain of $z_l$ given $z_k$: $(f^2(\{k, l\}) - f^2(\{k\})) / f^2(\{l\})$, with $f^2 = R^2 / (1 - R^2)$ of
     the linear regression of $y$ on the features, computed from the three correlations. For binary $y$, $f^2$ is
     proportional to Mahalanobis $D^2$, so it adds up over features uncorrelated within class. 1 = independent evidence, 0 = a
     copy, above 1 = complementary. Summed over the list as a ratio of sums: 3a given each feature's nearest neighbour,
     3b over all pairs.
- Metric 3 design history: the user asked for a partial-correlation metric, first Shapley-style over subsets. The plan then used
  the first-order partial correlation share $\rho^2_{y l \cdot k} / \rho^2_{yl}$. Its behaviour test failed (toy, n = 200,
  d = 2,000, Top-K by AUROC, 20 replicates). For independent evidence it gave 0.97, 0.83 and 0.69 as the AUROC rose (null, 0.71,
  0.85), so a list with stronger features would look more redundant. The evidence gain gave 1.01 in all three cases, 0.64 for blocks
  of copies (3a: 0.06) and 16 for a complementary pair. It was adopted (user). Its nearest-neighbour version (3a) is biased low:
  0.73–0.81 for independent evidence, because the neighbour is picked by its largest sample correlation. The shuffle null contains
  the same bias. Checked against brute-force OLS on a toy example: exact.
- Look (`outputs/3_test/looks/2026-12-17_redundancy_vs_null/`; code in the scratchpad). The discovered clusters equal E20b's
  saved counts in all 180 lists. The Spearman NNR at K = 50 equals the 2026-12-17 look (147 lists, difference ≤ 2e-6).
  Run time at most 308 s per cohort.
- The final metrics ($\lvert \rho \rvert$, plain and given y) and the main figure are in E22 (2026-12-20). This entry keeps the first version
  and why it changed.

  Spearman, K = 20, medians over cohorts (in brackets: cohorts with the real value below their own null mean / cohorts):

  | List | NNR, Mann-Whitney | NNR, two-part | 3b evidence, Mann-Whitney | 3b evidence, two-part |
  |---|---|---|---|---|
  | Null (median) | 0.42 | 0.36 | 0.79 | 0.88 |
  | Identity (BH) | 0.76 (0/15) | 0.76 (0/13) | 0.37 (15/15) | 0.35 (13/13) |
  | Gene collapse | 0.75 (0/14) | 0.76 (0/13) | 0.39 (14/14) | 0.35 (13/13) |
  | Random clusters | 0.72 (0/14) | 0.74 (0/13) | 0.33 (14/14) | 0.34 (13/13) |
  | SAL | 0.48 (2/13) | 0.44 (1/13) | 0.54 (12/13) | 0.57 (13/13) |
  | SBJ | 0.44 (7/13) | 0.41 (3/13) | 0.57 (12/13) | 0.61 (13/13) |
  | Bacteria collapse | 0.31 (7/10) | 0.23 (8/10) | 0.76 (6/10) | 0.79 (9/10) |

  Pearson gives the same order, and so does K = 50. With Pearson, SAL and SBJ have a mean $\rho^2$ about at the null (0.11–0.15
  against 0.11–0.13). Metric 3a orders the lists like 3b (Spearman, Mann-Whitney: Identity 0.11, SAL 0.23, SBJ 0.28, Bacteria
  collapse 0.37; null 0.36).
- Reading:
  - The lead genes of Identity, Gene collapse and Random clusters are more redundant than the null mean in every cohort and on
    every metric (Spearman). Single cohorts are less clear, because the null varies a lot between shuffles: Identity lies inside
    the 5–95% null range in 6/15 (Mann-Whitney) and 4/13 (two-part) cohorts for NNR, and in 7/15 and 1/13 for 3b.
    Their top genes largely repeat one signal: each adds about a third of its own evidence given one other listed gene
    (3b about 0.35), and about a tenth given its nearest neighbour.
  - SAL and SBJ bring the correlation metrics close to the null but not the evidence. Their leads still add only 0.54–0.61 of
    their evidence, against 0.79–0.88 for the null, in 12–13 of 13 cohorts. So the leads of different clusters are less
    correlated, but they still largely carry the same information about y.
  - Bacteria collapse is below the null on NNR and close to it on the other metrics. Its leads come from different bacteria.
- Caveat: the null is matched on selection, not on effect size. The real lists' mean $\rho^2(z_l, y)$ is about 2.5–6 times the
  null's (Spearman, K = 20: 0.10–0.19 against 0.03–0.07), and shared association raises the correlation metrics with effect size
  (2026-12-17 toy: NNR 0.08 at AUROC 0.71, 0.32 at 0.90). Metrics 1–2 are therefore biased against the real lists. Metric 3 is
  not: its independent-evidence value is 1 at every effect size.
- From metric 3 to E22's metrics (user, 2026-12-20). Metric 3 was hard to read, so it was replaced by metrics 1 and 2 on the partial
  correlation $\rho_{kl \cdot y}$ of two listed genes given y (definition: `docs/stages/3_test.md`), first squared, then as
  $\lvert \rho_{kl \cdot y} \rvert$.
  - Why metric 3b disagrees (it puts SAL and SBJ clearly on the redundant side of the null). 3b was recomputed with its parts
    switched off: all genes equally strong, and the sign of $\rho_{kl \cdot y}$ ignored. Real minus null, median over cohorts
    (Spearman, K = 20; Mann-Whitney / two-part):

  | List | 3b | 3b, equal strengths | 3b, sign ignored | mean $\lvert \rho_{kl \cdot y} \rvert$ | mean $\rho_{kl \cdot y}^2$ |
  |---|---|---|---|---|---|
  | SAL | -0.25 / -0.30 | -0.26 / -0.34 | -0.20 / -0.24 | 0.14 / 0.17 | 0.04 / 0.05 |
  | SBJ | -0.22 / -0.27 | -0.21 / -0.32 | -0.14 / -0.21 | 0.08 / 0.11 | -0.00 / 0.03 |

    - Strength does not explain the gap. Sign explains about 20–35% of it: the null lists have 29–37% negative (complementary)
      pairs (genes oriented by their association with y), SAL and SBJ 0–10%.
    - The rest is the scale. In SAL and SBJ 51–55% of the pairs have a mild correlation (0.1–0.5), against 27% in the null,
      where a few strong pairs sit among near-zero ones. Squaring hides mild correlation; 3b and $\lvert \rho \rvert$ do not.
    - Reading: SAL and SBJ remove the near-copies, down to about the null level, but a broad mild correlation given y remains,
      above the null. So "SAL and SBJ are at the null" holds only on the squared scale.
- Not looked at: whether the evidence overlap of SAL leads is within a bacterium or between bacteria; conditioning on more than
  one other feature; gene lists (they equal BH's Top-K; 2026-12-17 look).

## 2026-12-20 E22: Redundancy of the discovery set  [experiment, descriptive]
- Question: are the discoveries of a method more redundant than the most significant genes under shuffled labels?
- Origin: the metrics were chosen with the user in exploratory steps (2026-12-17 look; literature search of 2026-12-17 in
  `docs/references.md`) on these same cohorts. Descriptive: no tests, no decision rule.
- Spec (`experiments/discovery_redundancy.py`; definitions in `docs/stages/3_test.md`):
  - Fixed: 15 cohorts, all samples, Mann-Whitney and two-part tests, q = 0.10, the 999 stored shuffles.
  - Methods: Identity, Bacteria collapse, Gene collapse (TreeBH); Random clusters, SAL, SBJ (TreeBH 2-level).
  - Figure, `discovery_redundancy.png`: mean pairwise and nearest-neighbour $\lvert \rho \rvert$ of the Top-20 lead genes, plain and
    given y, minus the cohort's null mean (Top-20 genes by p-value under each shuffle). K = 50 in the table.
- Behaviour test (toy data): given y, independent genes stay at chance at every strength (mean 0.06, nearest neighbour 0.15–0.16). The plain
  versions rise with strength.
- Ran: 15 cohorts, 4 at once on 48 cores, under 40 min (at most 848 s and 31.3 GB per cohort, cluster metrics of the next entry included).
  Check: the 301 real lists and 59,940 null lists equal the same-day exploratory run exactly.
- Result, redundancy minus null (`outputs/3_test/E22_discovery_redundancy/`). K = 20, medians over cohorts, Mann-Whitney / two-part (in
  brackets: cohorts above their null mean / cohorts with at least 20 discoveries):

  | List | Mean | Nearest neighbour | Mean given y | Nearest neighbour given y |
  |---|---|---|---|---|
  | Identity (BH) | 0.38 (15/15) / 0.50 (13/13) | 0.28 (15/15) / 0.35 (13/13) | 0.28 (15/15) / 0.47 (13/13) | 0.28 (15/15) / 0.34 (13/13) |
  | Gene collapse | 0.37 (14/14) / 0.50 (13/13) | 0.30 (14/14) / 0.34 (13/13) | 0.29 (14/14) / 0.47 (13/13) | 0.30 (14/14) / 0.33 (13/13) |
  | Random clusters | 0.38 (14/14) / 0.44 (13/13) | 0.26 (14/14) / 0.31 (13/13) | 0.33 (14/14) / 0.42 (13/13) | 0.25 (14/14) / 0.30 (13/13) |
  | SAL | 0.21 (12/13) / 0.21 (13/13) | 0.13 (13/13) / 0.14 (13/13) | 0.14 (11/13) / 0.17 (13/13) | 0.12 (11/13) / 0.13 (12/13) |
  | SBJ | 0.22 (13/13) / 0.20 (13/13) | 0.06 (11/13) / 0.11 (11/13) | 0.08 (9/13) / 0.11 (12/13) | 0.02 (8/13) / 0.07 (10/13) |
  | Bacteria collapse | 0.08 (6/10) / 0.02 (7/10) | −0.04 (4/10) / −0.02 (5/10) | −0.06 (4/10) / −0.03 (4/10) | −0.14 (3/10) / −0.06 (2/10) |

- Reading:
  - Clustering by correlation lowers the redundancy of the discoveries; merging at random or by gene does not. Comparing medians, SAL removes
    43–65% of Identity's excess over the null and SBJ 41–94%, depending on the metric and test. SAL stays above the null, SBJ less clearly.
  - SBJ's lead genes have lower medians than SAL's on the nearest-neighbour and given-y metrics, but not consistently within
    cohorts: lower in 6–9 of 13, median paired difference −0.04 to +0.01.
- Limitations: the null matches the selection, not the strength, and the plain versions rise with strength. Not tested: whether the
  discoveries of SAL at a lower r are as little redundant as SBJ's.

## 2026-12-20 Similarity within and between clusters from the genes themselves (within $\rho^2$, adjusted RV)  [exploratory; dropped]
- Question: the stage 1 metrics (fidelity, redundancy reduction) measure the cluster mean, which is no longer tested. Can metrics on the genes
  themselves replace them? Literature search of 2026-12-20 in `docs/references.md`. Ran with E22; code in commit 399a153 (`cluster_similarity`,
  removed afterwards); tables and figure in `outputs/1_clustering/looks/2026-12-20_within_vs_rv/e22_run/`.
- Metrics: within = mean $\rho^2$ of a gene with the genes of its own cluster; adjusted RV of two clusters (Mayer et al. 2011, 0 = chance), averaged
  over pairs of clusters, weighted by $\lvert A \rvert \lvert B \rvert$ or unweighted. SAL cut at r = 0.3 to 0.9 as a reference curve.
- Behaviour tests (toy data): 6 of 7 cases pass; a cluster split in two at high noise gives 0.008 instead of 0.013 (self-pairs weigh more in small,
  loose clusters). Weighted RV: 5 of 5 pass, without a weak background shared by all genes.
- Medians over 15 cohorts:

  | Partition | Clusters / genes | Within $\rho^2$ | Adjusted RV (per pair of genes) | Unweighted (per pair of clusters) |
  |---|---|---|---|---|
  | Identity | 1.00 | 1.00 | 0.0086 | 0.0086 |
  | Bacteria collapse | 0.0004 | 0.35 | 0.0290 | 0.0148 |
  | Gene collapse | 0.69 | 0.78 | 0.0174 | 0.0103 |
  | Random clusters | 0.20 | 0.50 | 0.0257 | 0.0133 |
  | SAL, r = 0.9 | 0.58 | 0.95 | 0.0088 | 0.0091 |
  | SAL, r = 0.7 | 0.20 | 0.74 | 0.0106 | 0.0067 |
  | SAL, r = 0.5 | 0.06 | 0.57 | 0.0136 | 0.0040 |
  | SAL, r = 0.3 | 0.01 | 0.43 | 0.0191 | 0.0026 |
  | SBJ | 0.20 | 0.62 | 0.0134 | 0.0059 |

  SBJ against SAL in the same cohort, SAL interpolated to SBJ's within $\rho^2$ (r = 0.59, 0.48–0.72): weighted RV +2% (median; SBJ higher in 9/15),
  unweighted +19% (14/15). SBJ uses 1.65 times as many clusters (more in 15/15).
- Reading: the weighted RV rises as clusters get coarser, and Identity is best on both metrics, so it cannot show that clustering removes
  redundancy. Merging lowers the mean $\rho^2$ between clusters, but the RV divides by the within similarity, which falls more (derived).
  The unweighted RV keeps the trade-off, but single-gene clusters dominate it (68–95% of the clusters in NielsenHB_2014_unique and RubelMA_2020).
  Neither version shows an advantage for Leiden over average linkage.
- Decision (user, 2026-12-21): dropped, as exploratory; only E22's discovery redundancy figure is used.

## 2026-12-20 Signed Bernoulli average linkage (SBAL) tested and dropped  [experiment, descriptive; dropped]
- Question: SAL and SBJ differ in the correlation (Spearman on abundances or $\phi$ on detections) and in the algorithm (average linkage or
  Leiden). SBAL = SAL fitted on detections (`X > 0`), r = 0.7, separates the two. Same setting as E22.
- Result (medians over 15 cohorts, SAL / SBAL / SBJ): nearly SAL's clusters (ARI 0.83), only finer (clusters / genes 0.20 / 0.26 / 0.20). Fidelity
  0.73 / 0.76 / 0.66, GO lift 1.55 / 1.53 / 1.28. Its discoveries are more redundant than SAL's: nearest neighbour minus null 0.13 / 0.16 / 0.06
  (Mann-Whitney; above SAL in 13/13 cohorts) and 0.14 / 0.19 / 0.11 (two-part; 11/13). Error rate under shuffled labels similar (medians 0.056–0.071).
- Reading: SBJ's lower medians do not come from $\phi$; with average linkage, $\phi$ raises redundancy.
- Decision (user): dropped; its code was removed before any commit. Tables and figures: `outputs/archive/bernoulli_linkage_2026-12-20/`.

## 2026-12-20 A redundancy measure on which Identity is bad: the nearest gene outside the cluster  [exploratory]
- Question (user): the adjusted RV favours Identity (E22). Which correlation measure shows that clustering removes redundancy? Literature:
  `docs/references.md`, "Measuring how much redundancy a clustering removes".
- Candidate: Hennig's separation index on $\rho^2$: for each gene the largest $\rho^2$ with a gene outside its cluster, averaged over genes. Lower = better.
  Merging can only lower it, so Identity is the worst partition by construction, as it is the best on within-cluster $\rho^2$.
- Toy (40 blocks of 20, weak shared factor; expectations fixed before): as expected. Identity 0.87, random clusters 0.87, blocks split in two 0.87, true blocks 0.08.
- Look (`outputs/1_clustering/looks/2026-12-20_nearest_outside/`; code in the scratchpad): 15 cohorts, 2,000 random genes each against all genes. Medians:
  Identity 0.79, Gene collapse 0.79, Random clusters 0.78, SAL 0.66, SBJ 0.56, Bacteria collapse 0.47; shuffled samples 0.11. SAL and SBJ are below Random
  clusters in 15/15, SBJ below SAL in 14/15.
- Biases and nulls (user question; 1,000 random genes, one random partition per method). $S$ = the measure, $S_0$ = its value with shuffled samples (0.11),
  $S_{\mathrm{rand}}$ = its value for random clusters with the method's own sizes, shuffled within bacteria.
  $S_{\mathrm{adj}} = (S_{\mathrm{rand}} - S) / (S_{\mathrm{rand}} - S_0)$: 0 = no better than random clusters of the same sizes, 1 = only chance correlation left.
  Medians over 15 cohorts: Identity 0, Bacteria collapse 0 (both by construction), Gene collapse 0.01, SAL 0.17, SBJ 0.21 (above SAL in 14/15).
- Same data used twice (BoktorJC_2023, NishiwakiH_2024). With no dependence (every gene shuffled) SAL and SBJ merge at most one pair, so there is no bias.
  On real data there is: clusters fitted on one half of the samples and measured on the other half keep only 41% and 54% of the same-half reduction
  (Identity minus method) for SAL, 70% and 83% for SBJ. The loss mixes optimism with clusters estimated from half the samples. SBJ stays below SAL.
- Status (user, 2026-12-20): set aside. Held-out evaluation makes sense in general, but our genes are sparse: on a held-out part many are almost only
  zeros, so their correlations there are unstable and not representative. The split above required only 3 detections per half, so part of its
  loss may come from this. No simple correction is known.
- Not settled: SBJ's clusters are looser, so SBJ against SAL needs SAL cut at several r, at equal within-cluster $\rho^2$. Not implemented in the repo.

## 2026-12-21 Genes without a name: how many, and what a named-genes filter would change  [exploratory]
- Question (user): should the features be restricted to known genes, before comparing cohorts of the same phenotype? Here, known = the gene has a
  name in HUMAnN's `map_uniref90_name.txt.bz2` (*named*); the filter never uses the labels.
- Looks (`outputs/3_test/looks/2026-12-21_cohort_overlap/`; code in the scratchpad), all samples, q = 0.10:
  1. Size (15 cohorts, both tests; Identity with BH, SAL and SBJ with TreeBH 2-level; `filtered_genes.csv`). 37% of the tested features are unnamed
     (median; 32–42% per cohort), and at most 5 bacteria per cohort lose all their features. Unnamed genes are about a third of the discoveries
     (medians 32–34% for every method and test). Discovered clusters with only unnamed genes, Mann-Whitney / two-part: SAL 37% / 36%, SBJ 50% / 49%
     (medians over the 13 cohorts with at least 50 discoveries).
  2. Overlap between cohorts of one phenotype (14 cohorts, 5 phenotypes, 28 ordered pairs; `pairwise_overlap.csv`). Unnamed genes are not rarer
     in the other cohort: the share of a cohort's tested features that also passes the other's prevalence filter has median 0.78 for named and 0.77
     for unnamed genes, and is higher for the unnamed ones in 16 of 28 pairs.
  3. Testing named genes only (8 cohorts, 3 phenotypes, Mann-Whitney; `known_power.csv`), discovered named genes against testing all genes:

  | Method | Cohorts with more | Median ratio |
  |---|---|---|
  | Identity | 6 / 8 | 1.07 |
  | SAL | 6 / 8 | 1.06 |
  | SBJ | 4 / 8 | 1.02 |

  4. Replication (same 8 cohorts, 16 ordered pairs, Identity, all genes tested; `known_sharing.csv`): the share of discoveries with the same direction
     and one-sided p < 0.05 in the other cohort is higher for named than for unnamed genes in 13 of 16 pairs.
- Reading: the filter is not needed to make cohorts comparable, and the gain in discoveries is small. The reason for it is interpretability.
  Common practice supports it only in part: studies test annotated functions, but no study was found that drops unnamed gene families and tests the rest
  (`docs/references.md`, "What counts as a known gene").
- Caveats: for SAL and SBJ, look 3 keeps the clusters fitted on all genes and drops their unnamed members; they must be refitted on the pool. In look 3
  WirbelJ_2018 finds fewer named genes with every method (ratios 0.99, 0.86, 0.80). Looks 3 and 4 use the labels, so they describe the filter and do not choose it.
- Decision (user): first, restrict the features to a pool of known genes and rerun E20b and E22 on it. Replaced the same day, after the next entry: keep
  the current gene set, no further filtering, no reruns.

## 2026-12-21 How to define a known gene: candidate definitions on our features  [exploratory]
- Question (user): which definition and which database should define the pool? Literature: `docs/references.md`, "What counts as a known gene".
- What "no name" means. HUMAnN's file holds 49.2 million UniRef90 families; 541 of them are named exactly "Uncharacterized protein", and none of our 608,814
  named genes is. For 80 unnamed and 80 named random genes, the UniProt name of January 2019 (the release of the gene IDs) was "Uncharacterized protein" for 80 and 0
  (`uniprot_name_check.csv`; genes with a UniParc ID, 2% of all, were left out). So *named* already means "UniProt gives it a name other than
  'Uncharacterized protein'", and the extra rule of dropping genes with only that name removes nothing.
- Look, no labels (15 cohorts, 9.5 million tested features, 997,730 genes; `outputs/3_test/looks/2026-12-21_known_gene_definitions/definitions.csv`, code in the scratchpad).
  Kept = share of a cohort's tested features, median (range); per bacterium = 10–90% quantiles of the share kept in the bacteria with at least 100 features:

  | Definition | Used by | Kept | Per bacterium | Bacteria lost, median (max) |
  |---|---|---|---|---|
  | Named | HUMAnN / UniProt | 63% (58–68) | 0.48–0.85 | 1 (5) |
  | Named, vague names dropped | – | 60% (56–65) | 0.46–0.82 | 1 (6) |
  | Any GO term | MetaWIBELE | 61% (57–64) | 0.49–0.82 | 2 (7) |
  | GO biological process | FUGAsseM (stricter there) | 27% (25–30) | 0.20–0.46 | 3 (16) |
  | Pfam domain of known function | AGNOSTOS (part of it) | 63% (60–66) | 0.53–0.83 | 1 (6) |
  | KEGG ortholog (KO) | disease studies, after regrouping | 7% (6–8) | 0.00–0.28 | 13 (53) |
  | Enzyme (EC) | disease studies, after regrouping | 15% (13–17) | 0.09–0.27 | 7 (40) |

  Vague names: "uncharacterized ...", "hypothetical", DUF, UPF, "conserved domain protein", "protein" (a hand-made list; 3.8% of the named features).
- Reading: three independent definitions (name, any GO term, Pfam domain) keep about the same share, 61–63%, and about 80% of the features with a GO term or a known Pfam domain
  are also named. KO and EC are far too sparse at gene level and favour well-studied bacteria. A name is not proof of a known function: 13% of the named features
  have neither a GO function nor a known Pfam domain, and 30% of the unnamed ones do have a known Pfam domain.
- Bias to report: the share of named genes depends on the bacterium (0.30 in *Alistipes indistinctus*, 0.98 in *Citrobacter portucalensis*), so the pool leans towards
  well-studied bacteria. Names also change over time: the pool belongs to the 2019 release.
- Collisions with the all-gene results (read in the code, not run):
  - Output folders: finished cohorts are skipped by file name, so a pool run under the names `grouped_testing` / `discovery_redundancy` would skip every cohort and report the
    all-gene tables. The pool runs need their own names in `FOLDERS`.
  - Clustering cache: the key holds the clustering, the samples and the prevalence filter, not the pool. The stored feature list is compared on loading, so partitions cannot mix
    silently, but the pool run would stop with an error. The pool must enter the key, only when used, so that the old keys stay valid.
  - E20b's checks compare Identity with E20a's all-gene counts, which must differ on the pool; they need a replacement.
- Proposal: known = named in HUMAnN's file, no hand-made list of vague names.
- Follow-up search (user question, same day): gene-level disease studies (Tierney 2021, Thomas 2019, Jie 2017, MetaWIBELE 2022) filter on prevalence and describe no annotation filter; unknown
  discoveries are read through their bacterium or their co-abundance group, the role our clusters can play. Revised recommendation: all genes stay the main analysis, the named pool is a
  secondary one.
- Decision (user, 2026-12-21): keep the current gene set, no further filtering. E20b and E22 are not rerun. Next: a power analysis across cohorts of one phenotype.

## 2026-12-21 Can cohorts of one phenotype serve as a reference for power?  [exploratory]
- Question (user): is there a standard way to estimate power from cohorts of the same phenotype, can it be used here, and what counts as a true positive?
  Literature: `docs/references.md`, "Power from cohorts of the same phenotype".
- Look (`outputs/3_test/looks/2026-12-21_power_feasibility/`, tables and code; 14 cohorts, FengQ, KarlssonFH and HMP_2019 included): Identity, BH, Mann-Whitney, q = 0.10,
  all genes. *Replicated* = same direction and one-sided p < 0.05 in the second cohort, among the discoveries tested there.
  1. Replication against 100 class-preserving shuffles of the second cohort's labels (9 pairs, `replication_null.csv`). The replicated share exceeds every shuffle in 9 of 9
     pairs (0.11–0.72; shuffle mean 0.03–0.06, 95% quantile up to 0.18). $\hat\pi_1$ (λ = 0.5) reaches 0.24–0.56 under the shuffles and exceeds their 95% quantile in
     only 4 of 9 pairs: too noisy here to define true positives.
  2. Agreement by phenotype (`pairs.csv`). Same direction, over ordered pairs with at least 1,000 discoveries: Parkinson 0.70–0.94, colorectal cancer 0.66–0.89, type 2 diabetes
     0.61–0.69, cardiovascular 0.60–0.73, IBD 0.53 (NielsenHB → HMP) and 0.81. Of the genes found by BH in both QinJ and MetaCardis, 23% have opposite directions (5,905 of 25,798).
  3. Reference set = genes found by BH in the same direction in at least 2 of the other cohorts (`reference_sets.csv`), counted where the left-out cohort tests them: Parkinson 18,057 (JoS),
     2,221 (WallenZD), 25,029 (BoktorJC), 8,701 (NishiwakiH); colorectal cancer 2,023 (WirbelJ), 7,045 (YachidaS), 4,974 (FengQ). It is empty or uninformative in type 2 diabetes
     (KarlssonFH has 1 discovery) and impossible with two cohorts. BH's recall of it: 0.07, 0.60, 0.002, 0.15; 0.71, 0.20, 0.29.
  4. Data-only power, $R(1 - \hat\pi_0 q) / (m(1 - \hat\pi_0))$ (`plug_in_power.csv`): 0.00 (KarlssonFH, BoktorJC) to 0.73 (MetaCardis).
- Toy, truth known (`toy.py`, `toy2.py`, `plug.py`; seed 42, 200 or 120 repeats):
  - Recall of a reference is not power: 0.67 against a true average power of 0.31 (many weak effects), and 0.45–0.84 for the same true power when only the reference cohort's size changes.
    The data-only estimator is also too high (0.49 against 0.30).
  - Relative power, with one reference for all methods (BH in the second cohort): the order is kept, the differences shrink (BY / BH 0.74 against a true 0.62; TreeBH / BH 0.94 against 0.89).
  - A reference made by each method for itself reverses the order (BY / BH 1.04, TreeBH / BH 1.09).
  - Recall does not see false discoveries: with one signal gene per cluster TreeBH has BH's power and recall, but a gene-level FDP of 0.20.
- Reading: the cohorts can rank procedures by relative power on strong, shared signals. They cannot give a procedure's true power. Replication also cannot tell the disease from a confounder that the
  cohorts share (e.g. medication).
- Proposal: leave-one-cohort-out on Parkinson and colorectal cancer, one fixed reference set per left-out cohort for all methods, power reported as a ratio to BH, next to the share of discoveries
  that do not replicate. More colorectal cancer cohorts are public: curatedMetagenomicData lists 8 further stool studies with at least 20 cases and 20 controls.
- Caveats: the reference uses BH on Identity, which may favour BH; the toys have independent genes or simple blocks; only plain BH was run on the cohorts; the k = 2 reference was not tested in a toy.
- Decision (user, 2026-12-22): run the leave-one-cohort-out comparison as the baseline power experiment (E23), without type 2 diabetes and IBD.

## 2026-12-22 What is a discovery, and does avoiding redundancy cost power?  [exploratory]
- Questions (user): is a discovery a gene or a cluster; which methods does the power analysis compare; is there a selection procedure that respects redundancy without losing power by dropping
  discoveries? Literature: `docs/references.md`, "Discoveries counted as signals".
- Look (`outputs/3_test/looks/2026-12-22_signal_coverage/`, tables and code): 6 left-out cohorts (4 Parkinson; WirbelJ, YachidaS), Mann-Whitney, q = 0.10, reference = BH in the same direction in at
  least 2 other cohorts (FengQ only as another cohort). Medians over the 6 cohorts.
  1. One lead gene per cluster destroys gene recall: 0.007 (TreeBH + SAL leads) against 0.179 (BH).
  2. Coverage fails as a power metric. A reference gene is covered if a reported gene of its bacterium and direction has $\rho \ge 0.7$ with it. Random genes, as many as BH's, cover 0.88 against BH's 0.63:
     they land in the large correlated blocks. Rejected.
  3. Signal-weighted recall passes. Weight of reference gene $g$: $w_g$ = 1 / (number of reference genes of its bacterium and direction with $\rho \ge 0.7$ to it, itself included), and the recall is
     $\sum_{g \in \mathrm{Ref} \cap D} w_g / \sum_{g \in \mathrm{Ref}} w_g$. A block of copies counts once in total; with independent genes it is the plain recall. BH beats equally many random genes in 6 of
     6 cohorts (ratio 1.3–6, NishiwakiH 1.4), TreeBH + SAL in 6 of 6 (NishiwakiH only 1.03). The same weights inside a list give its number of distinct signals.
  4. TreeBH, all kept genes, against BH: SAL has 0.58 of the gene recall and 0.63 of the signal-weighted recall, SBJ 0.43 and 0.52. It is the stricter cutoff, not dropped copies.
  5. TreeBH, all kept genes, against BH's top genes cut to the same number (higher in x of 6 cohorts):

     | Grouping | Distinct signals | Signal-weighted recall | Gene recall | Signals replicated |
     |---|---|---|---|---|
     | SAL | 1.39 (6) | 1.17 (5) | 0.95 (2) | 1.00 (2) |
     | SBJ | 1.30 (6) | 1.26 (5) | 1.01 (3) | 0.96 (1) |
     | Random clusters | 1.12 (5) | 0.96 (2) | 1.01 (3) | 0.99 (2) |

- Toy, truth known (2,000 blocks with within-block correlation 0.8, 300 of them signals; seed 42):
  - `toy_weighted.py`: against a reference from 2 of 3 other cohorts, both recalls order the methods as the true power does (BH, TreeBH random, TreeBH true blocks, BH cut to the same length);
    the differences shrink (TreeBH / BH 0.96 against a true 0.92).
  - `toy_equal_error.py`: at q = 0.10, 8–29% of BH's distinct signals are false, TreeBH's 6–7%. At an equal 10% of false signals, TreeBH with the true blocks finds 0.36 of the signals and BH 0.30–0.31, in
    all three settings (signal strength unrelated to, rising or falling with block size). Random clusters gain nothing (0.29–0.30).
- First reading (withdrawn, see the next point): counted in signals, handling redundancy gains power.
- **Bias check (user objection, same day): the signal-weighted recall favours our clusterings.** A true positive was always the reference gene itself, but the weights use the correlation and the level (0.7)
  that SAL is built on, in the same cohort. TreeBH, all kept genes, against BH cut to the same length, median ratio of the recall (cohorts of 6 above 1; `fair_weights.csv`):

  | Weight of a reference gene | SAL | SBJ | Random clusters |
  |---|---|---|---|
  | None (plain gene recall) | 0.95 (2) | 1.01 (3) | 1.01 (3) |
  | Each bacterium and direction counts once | 0.96 (3) | 0.97 (2) | 0.88 (2) |
  | $\rho \ge 0.7$ in the other cohorts | 1.03 (3) | 1.18 (4) | 0.87 (1) |
  | $\rho \ge 0.5$ in the left-out cohort | 1.08 (4) | 1.30 (4) | 0.87 (2) |
  | $\rho \ge 0.7$ in the left-out cohort (used above) | 1.17 (5) | 1.26 (5) | 0.96 (2) |
  | $\rho \ge 0.9$ in the left-out cohort | 0.91 (2) | 0.97 (3) | 0.99 (3) |

  SAL's advantage is largest at SAL's own setting and absent without weights. The number of distinct signals uses the same rule, so it describes redundancy and is no evidence of power.
- The toy had the same bias (error and power counted in the blocks that TreeBH was given). Scored in genes (`toy_gene_level.py`; true gene power at 5% false genes, BH / TreeBH with the true blocks / with 30% of the
  genes misplaced / random clusters): whole blocks associated 0.303 / 0.333 / 0.315 / 0.292; half of each block 0.267 / 0.272 / 0.263 / 0.254; one gene per block 0.197 / 0.191 / 0.192 / 0.189. So clusters
  help a little, and only if they are right and associated as a whole.
- Reading: with neutral scoring there is no evidence that TreeBH with our clusters has more power than BH: about equal gene recall at equal length, 0.58 (SAL) and 0.43 (SBJ) of it at q = 0.10.
- Proposal: power = plain recall of the reference genes; a true positive is a reported gene that is itself in the reference, in the same direction; no correlation in the metric. Check: each bacterium counts once.
  Redundancy (E22) is reported separately and never enters power. Compare BH, BH cut to TreeBH's length, TreeBH + SAL, TreeBH + SBJ, TreeBH + Random clusters, with all kept genes; no one-lead lists.
- Caveats: 6 cohorts, no formal test; the reference is a p-value cutoff on single genes, as in BH, so it may lean towards BH; plain recall is dominated by the largest correlated blocks, for every method.
- Decision (user, 2026-12-22): start simple. A discovery is a gene, all discovered genes count, no redundancy correction (E23).

## 2026-12-22 Cohorts for the power experiment, and a confounded cohort in the thesis set  [exploratory]
- Question (user): which further cohorts have finished gene tables (no HUMAnN runs), preferably with at least 120 samples, and which phenotypes besides Parkinson and colorectal cancer can be used?
- Search: curatedMetagenomicData (ExperimentHub) and the ASAP-MAC Parkinson table; sources in `docs/references.md`.
  - Added for E23 only: DuruIC_2024 (Parkinson, 68 cases / 66 controls), YuJ_2015 (colorectal cancer, 74 / 54), ZellerG_2014 (53 / 61), VogtmannE_2016 (52 / 52). FengQ_2015 (107 samples, dropped from the
    thesis set for its size) is used too.
  - Smaller options, not used: Parkinson QianY_2020 (80 samples), MaoL_2021 (78), BedarfJR_2017 (59); colorectal cancer ThomasAM_2019_c (80), GuptaA_2019 (60), ThomasAM_2018b (60), HanniganGD_2017 (55),
    ThomasAM_2018a (53).
  - No usable gene table: HeQ_2017 (IBD; its files hold no per-species lines), Piccinno 2025, Meta2DB (taxonomy only), Metalog.
- Out (user): IBD, type 2 diabetes, and every cohort with few discoveries (BoktorJC_2023 has 183, KarlssonFH_2013 has 1).
- **Finding: NielsenHB_2014_unique, which is in the thesis set, is confounded by country.** All 177 Danish samples are controls and every IBD sample is Spanish. The estimated share of its BH discoveries that do
  not repeat in HMP_2019 is about 0.94 with all samples and 0.21 with the Spanish samples only. MetaCardis_2020_a_IHD has the same problem more weakly: all 181 German samples are controls.
  Every earlier result that uses NielsenHB's real labels is affected (label-shuffle results are not).
- Decision: what to do with NielsenHB_2014_unique in the thesis set is open (user).

## 2026-12-22 E23: Power of the baselines and TreeBH 2-level, leaving one cohort out  [experiment]
Specification, approved by the user on 2026-12-22 and written before the run. Definitions: `docs/stages/3_test.md`, "Power across cohorts (E23)"; literature: `docs/references.md`, "Defining the true genes".
- **Question:** at $q = 0.10$, what share of the true genes does each method find in a left-out cohort, and what is its FDP, compared with BH?
- **Estimand:** the probability that a method reports, in a new cohort of the disease, a gene whose association repeats in at least two other cohorts. It is relative power on repeatable genes, not absolute power.
- **What changes:** the method only: BH (Identity); TreeBH with Bacteria collapse and with Gene collapse; TreeBH 2-level with Random clusters, SAL and SBJ.
- **Cohorts:** Parkinson and colorectal cancer. Entry rule: at least 100 samples, 40 per class and 1,000 BH discoveries (exact Mann-Whitney, $q = 0.10$), checked before any clustering.
- **True genes:** per gene and direction, the exact one-sided Mann-Whitney p-values of the other cohorts; at least two cohorts must show the gene (AdaFilter BH at FDR 10%). No clusters, no BH list.
  All Mann-Whitney p-values are the corrected exact ones; genes with more than 200 non-zero samples keep the normal approximation, and one check leaves them out.
- **Metrics:** recall of the true genes (main) and FDP against the true list; the estimated non-repeatable share $\hat F$; recall against a BH list of the same length.
- **Decision rule.** Less or more power than BH: ratio of the mean recalls outside 0.90–1.10 and Westfall-Young adjusted sign-flip $p < 0.05$. Similar: 90% bootstrap interval of the ratio inside 0.90–1.10.
  Otherwise undecided. Lower or higher error: the same sign-flip test on FDP, undecided if $\hat F$ points the other way. SAL and SBJ are also compared with Random clusters.
- **Sensitivities:** true list at 5% and 20%; the rule "found in at least 2 other cohorts" with each of the 6 methods making the list; each disease alone; each bacterium counted once; exact genes only.
  A verdict of less or more flips, and becomes undecided, if the recall ratio of any of these falls on the other side of 1; a verdict of similar flips if any ratio leaves 0.90–1.10. (Fixed here; the plan
  did not define a flip.)
- **A left-out cohort is dropped** if its true list has fewer than 100 genes, or is not longer than the 95% quantile of the lists obtained with all other cohorts but one shuffled.

Results (`outputs/3_test/E23_cohort_power/`; run 2026-12-22, code `experiments/cohort_power.py`).
- **Cohorts:** 9 left-out cohorts, 4 Parkinson and 5 colorectal cancer. VogtmannE_2016 has 0 BH discoveries and fails the entry rule (6 of its samples have no label in the source and were left out of the export). True lists: 24,989 to 75,451 genes.
- **Main result** (Mann-Whitney, $q = 0.10$, against BH; mean recall of BH 0.268). *Range* = recall ratio over the 12 sensitivity checks; FDP on the 8 cohorts where every method has checkable discoveries.

  | Method | Recall ratio (90% interval) | Adjusted p | Range | Power | FDP, method / BH | Adjusted p | Error |
  |---|---|---|---|---|---|---|---|
  | Bacteria collapse, TreeBH | 0.75 (0.65–0.80) | 0.004 | 0.61–0.93 | less | 0.68 / 0.77 | 0.008 | lower |
  | Gene collapse, TreeBH | 0.97 (0.94–0.99) | 0.023 | 0.90–1.00 | similar | 0.69 / 0.73 (9 cohorts) | 0.008 | lower |
  | Random clusters, TreeBH 2-level | 0.68 (0.57–0.74) | 0.004 | 0.56–0.93 | less | 0.66 / 0.77 | 0.008 | lower |
  | SAL, TreeBH 2-level | 0.37 (0.19–0.50) | 0.012 | 0.19–0.78 | less | 0.54 / 0.77 | 0.008 | lower |
  | SBJ, TreeBH 2-level | 0.33 (0.15–0.45) | 0.008 | 0.16–0.75 | less | 0.56 / 0.77 | 0.031 | lower |

  No result flips in a sensitivity check.
- **Against Random clusters** (all TreeBH 2-level): SAL 0.55 (p = 0.008) and SBJ 0.48 (p = 0.008) of the recall, less power in both; FDP undecided (p = 0.29 and 0.32).
- **Equal length:** against BH's top genes cut to the same number, SAL and SBJ show no difference in recall (mean difference −0.012 and −0.011, adjusted p = 0.54) or FDP (−0.09 and −0.07, p = 0.29 and 0.51). So the lost power and the lower
  FDP both come with the shorter list; there is no evidence that the clusters rank genes better or worse. (No difference found, 8–9 cohorts; not evidence of equality.)
- **Non-repeatable share** $\hat F$: 0.10 (SAL) and 0.09 (SBJ) against 0.28 for BH; Random clusters 0.12.
- **Two-part test:** the same power results (SAL 0.35, SBJ 0.32, both less); the lower FDP is not confirmed (undecided for SAL, SBJ, Random clusters and Bacteria collapse).
- **Per cohort:** SAL and SBJ find nothing in DuruIC_2024 (BH 9,061 genes). In YachidaS_2019 and ZellerG_2014 they report 1,281–2,092 genes with an FDP of 0.02–0.06 (BH 0.64 and 0.70). In YachidaS, 1,908 of SAL's 2,035 genes come from
  four species: *Parvimonas micra*, *Peptostreptococcus stomatis*, *Fusobacterium nucleatum* and *Solobacterium moorei*. (Post hoc.)
- **Next to E20b** (label shuffles, 15 cohorts, exact Mann-Whitney): SAL's mean number of false genes in a shuffle with any is 107, BH's 1,777. SAL loses about 63% of BH's recall for this.
- **BH at stricter levels** (post hoc, descriptive): mean recall 0.183 at $q = 0.05$ and 0.075 at $q = 0.01$, against SAL's 0.100 at $q = 0.10$. A stricter BH reaches SAL's recall, and its burst size there is not known.
- **Checks:** the discoveries equal E20b's in 60 of 60 comparisons; the known values of the plan (three colorectal cohorts) are reproduced exactly; one-sided p-values equal enumeration, a second implementation and Monte Carlo.
  Null checks: with all reference cohorts but one shuffled, the 95% quantile of the list size is at most 6 genes; (**this check was too easy:** it recomputed the cut on each shuffle; at the real cut many more pass, see "Can the true list be trusted under dependence?" below) $\hat F$ averages 0.93–1.02 when nothing repeats (SD of a single cohort 0.2–0.7, so read it only as an average);
  recall is at most 0.0002 on average with the left-out labels shuffled.
- **Fixed on the way:** (1) `westfall_young` returned p = 0 instead of 1 if all differences are zero; no reported table had such a value (only an old E20a pilot table). (2) $\hat F$ of a list without checkable genes was 1 instead of undefined; no verdict changed.
- **Limits.** Recall is relative power on genes that repeat across cohorts, and the differences look smaller than they are (toy). The FDP level is far above the real FDR. The left-out cohorts share reference cohorts, so the p-values are approximate. With one
  disease alone (4 or 5 cohorts) no test can reach 0.05. The two collapses use one-level TreeBH, the others 2-level, so grouping and procedure are not separated between them.
- Why Random clusters beat SAL: not a bug, see the entry "Why do Random clusters beat SAL?" below.
- Interpretation: the expected "same power, smaller bursts" does not hold at $q = 0.10$. TreeBH 2-level with our clusters gives short lists that repeat better, at 0.33–0.37 of BH's recall.
- **Sources** (added 2026-12-22). *As published:* AdaFilter BH, recall, FDP, the paired sign-flip test with Westfall-Young adjustment. *Adapted:* AdaFilter's result used as the list of true genes (one precedent found: Heller & Yekutieli, with another cut), and pooling its two directions. *Ours:* the non-repeatable share $\hat F$, which can turn an error verdict into "undecided", the 0.90–1.10 margin and the flip rule.
  So E23 is evidence about relative power, not proof.
- Decision (user, 2026-12-22): E23 stays the current design. The changes proposed after it are parked (Open questions, 7). The next step is not chosen yet.

## 2026-12-22 Why do Random clusters beat SAL? A check for a bug  [exploratory]
- Question (user): in E23 Random clusters find more true genes than SAL. Is there a bug?
- Answer: no bug found. TreeBH gives every cluster one vote, whatever its size. SAL puts a genome-wide signal in one large cluster; Random spreads the same signal over hundreds of clusters.
- Look (`outputs/3_test/looks/2026-12-22_random_clusters/`, tables and code; the 9 cohorts of E23, Mann-Whitney, $q = 0.10$).
  1. **Independent recomputation** from the definition in `3_test.md` (separate code): identical discoveries in 27 of 27 cases (9 cohorts; SAL, SBJ, Random). Random has the same cluster sizes as SAL in every bacterium.
  2. **Labels line up with genes:** the intraclass correlation of the genes' signed normal scores is 0.86–0.95 in SAL clusters and 0.56–0.77 in random ones.
  3. **Not one lucky draw:** five other random draws give nearly the same recall in every cohort.
  4. **Where SAL loses genes.** Of the true genes that only Random finds, most are lost because their cluster is not selected, although their bacterium often is. In those bacteria SAL selects 1–16% of the clusters and Random 24–82%.
     This share multiplies the level of the last step, so SAL's genes face a much stricter level.
  5. **The level explains it.** SAL's clusters tested at Random's levels reach 0.97 to 1.30 times Random's recall (8 cohorts; DuruIC has no true genes to trace).
  6. **Example,** *Roseburia intestinalis* in ZellerG_2014: 5,251 genes, 512 SAL clusters. One cluster holds 3,083 genes with median p = 0.0008. It is one vote of 512, and SAL keeps 0 genes. Random selects 74% of the clusters and keeps 2,866 genes.
     Over the cohorts, 56–77% of SAL's clusters hold a single gene.
  7. **Toy, truth known** (`toy.py`, 100 bacteria, 250 genes each). Genome = one associated cluster of 150 genes + 100 single genes: power 0.10 with the true clusters, 0.52 with random ones, 0.68 with BH. Equal clusters of 10 genes: 0.55, 0.60, 0.61.
     So even perfect clusters lose. Without signal, the mean number of false genes when there is any is 1, 9 and 12 in the first setting.
- The pattern was already in E20b's real-label counts (one-level TreeBH: Random reports more genes than SAL in 15 of 15 cohorts), not noticed there.
- Reading: power and burst size come from the same property. Random clusters and BH count the copies of one signal as separate evidence, which finds more true genes and makes larger bursts. SAL counts them once, which does the opposite.
- Consequence: "Random beats SAL" at $q = 0.10$ says nothing about the quality of SAL's clusters; the two are tested at different effective levels. A fair comparison needs equal false genes.
- Decision (user, 2026-12-22): the proposed comparison at equal false genes is parked (Open questions, 7).

## 2026-12-22 Can the true list be trusted under dependence?  [exploratory]
- Question (user): AdaFilter's guarantee does not hold under strong dependence. Are many "true" genes of E23 large groups of correlated false genes, and does this favour BH?
- Answer: the first part is partly right, the second is not supported. The lists hold bursts of false genes, on average up to 11-13% of the list, but BH's advantage stays on a list calibrated for them.
- Look (`outputs/3_test/looks/2026-12-22_true_list_dependence/`; 9 cohorts of E23, Mann-Whitney, 100 shuffles).
  1. **False genes at the real cut.** The labels of all reference cohorts but one are shuffled, which keeps the dependence between genes; no gene can then be shown by two cohorts. A gene counts as false if it passes for any choice of the unshuffled cohort (an upper bound).
     Relative to the length of the real list: mean 0.11-0.13, 95% quantile 0.21-0.26, maximum 0.29-0.76 (0.76 in JoS_2022). In 45-64% of the shuffles it exceeds 0.10. In the median shuffle one bacterium holds 17-27% of the false genes.
     So the 10% holds roughly on average, not for a given list.
  2. **Do the false genes favour BH?** On the falsely listed genes, BH's mean recall is 0.15 (0.27 on the real list), and SAL and SBJ reach 0.36 and 0.31 of BH, as on the real list (0.37, 0.33). Removing the mean or the 95% worst number of false genes gives 0.38-0.39 (SAL) and 0.33-0.35 (SBJ).
  3. **Calibrated list:** the loosest cut at which the 95% quantile of the false genes is at most 10% of the list. It keeps 8,551-27,714 genes (22-44% of the list). Recall relative to BH (0.335): Gene collapse 0.98, Bacteria collapse 0.80, Random 0.75, SAL 0.40, SBJ 0.33 (adjusted p = 0.004 for SAL and SBJ; SAL is lower in 9 of 9 cohorts).
  4. **Lists valid under any dependence are not usable:** BY has at least 100 genes in 2 of 9 cohorts, Bonferroni in none.
- Why the list can be valid without solving the thesis problem: it uses several independent cohorts, needs no power, and its cut can be set by label shuffles. In a single cohort a shuffle-based bound (JER, E20a) was already found too loose and removed.
- Limits: the cut is estimated from 100 shuffles, and the calibration is empirical, not a theorem. Shuffles say nothing about confounders shared by cohorts. The calibrated list holds stronger signals, so power on weak ones is not measured. Recall still counts every copy of a true signal; with each bacterium counted once the ratios are 0.36 (SAL) and 0.30 (SBJ).
- Decision (user, 2026-12-22): not adopted; E23's true list stays. Parked (Open questions, 7).

## 2026-12-22 A plainer true list: p <= t in at least two cohorts, t set by shuffles  [exploratory]
- Question (user): AdaFilter's $F_g$, $S_g$ plus a permutation calibration is complicated and not established as a whole. Is there a more natural estimator?
- Answer: yes. A gene is true if its exact one-sided Mann-Whitney $p \le t$ in at least two reference cohorts, in the same direction. Only $t$ is chosen, by label shuffles (all reference cohorts but one shuffled, any choice of the unshuffled one). $F_g$ and the factor $n_g - 1$ are dropped.
- Look (`plain_rule.jsonl`, `code/plain.py` in `outputs/3_test/looks/2026-12-22_true_list_dependence/`; 9 cohorts, 100 shuffles, t on a grid of 80 values up to 0.03):
  - 95% quantile of the false genes at most 10% of the list: t = 0.0011-0.0032, 10,309-26,153 genes (calibrated AdaFilter list: 8,551-27,714). Recall relative to BH: Gene collapse 0.98, Bacteria collapse 0.80, Random 0.75, SAL 0.39, SBJ 0.31.
  - Mean of the false genes at most 10% (as in SAM): t = 0.0044-0.0115, 23,289-60,648 genes; SAL 0.37, SBJ 0.32.
  - All reference cohorts shuffled: t reaches the end of the grid (0.03) in 9 of 9; this null ignores genes that are real in one cohort only, so it is too loose.
  - Westfall-Young min-p per cohort (FWER 10%, 100 shuffles), then found in at least two cohorts: 0-356 genes, at most 17 in 7 of 9 cohorts. Established, but too strict here.
- Label: counting false discoveries by shuffles is *known* (SAM, Tusher et al. 2001; quantile version, Hemerik & Goeman 2018). The shuffle scheme for "at least two cohorts" is our own and *empirical*.
- Decision (user, 2026-12-22): not adopted; E23's true list stays. Parked (Open questions, 7).

## 2026-12-22 Toy check of the shuffle cutoff  [exploratory]
- Question: with known truth and correlated genes, are false genes at most 10% of the list in about 95% of the lists? Tested as the true-list rule (p <= t in at least 2 of 3 cohorts) and as a single-cohort method.
- Look (`toy_cutoff.csv`, `code/toy_cutoff.py` in `outputs/3_test/looks/2026-12-22_true_list_dependence/`): 5,000 Gaussian genes, 60 + 60 samples, 100 shuffles, 540 repeats per setting; five settings from independent genes to blocks of up to 500 genes (correlation 0.8), with and without signal.
- Result (*empirical*): passes in all five settings. Largest share of lists with more than 10% false genes: 0.037 (true list) and 0.046 (single cohort). AdaFilter reaches 0.137, the mean version 0.115 (true list) and 0.224 (single cohort), BH 0.235, BY 0.011.
- Large blocks, single cohort: power 0.74 (shuffle cutoff), 0.85 (BH), 0.66 (BY); mean false genes when there is any 22, 87 and 8. So it lies between BH and BY. True list: power 0.79, AdaFilter 0.90.
- Limits: Gaussian, positively correlated, balanced classes, strong effects, 5,000 genes, t tests; not our sparse data. TreeBH was not in the toy.
- Decision (user, 2026-12-22): not adopted; a toy does not validate a rule. Parked (Open questions, 7).

## 2026-12-22 Can label shuffles estimate the FDR of TreeBH? A toy check  [exploratory]
- Question: the next power experiment compares methods at equal estimated FDR. Does the shuffle estimate (mean number of genes passing the real run's cutoffs under shuffled labels / number of discoveries) match the true FDR for BH and TreeBH?
- Look (`outputs/3_test/looks/2026-12-22_treebh_fdr_estimate/`): 50 bacteria of 100 genes, 60 + 60 samples, Gaussian, 100 shuffles, 225 repeats in each of five settings (no signal; independent and scattered; big clusters in 20% of bacteria; 10% of clusters anywhere; 20% of bacteria with 60% of their clusters).
- **First proposal fails for TreeBH.** Fixing only the level of the top step and rerunning the rest gives an estimate far too low when signals are scattered: 0.014 against a true 0.101 (TreeBH bacteria, independent genes, q = 0.10). At an estimated FDR of 10% the true FDR reaches 0.34.
  Reason: shuffling removes the real signals, so false genes that enter together with real ones in a selected bacterium or cluster are not counted. BH has no such steps and is fine. Also fixing the share of selected clusters does not repair it.
- **Repair ("every step").** A gene counts as false in a shuffle if it passes at any step, given the real run's cutoffs above it: (1) its bacterium passes the top level and the gene survives the steps below; (2) its bacterium was selected on the real labels and its cluster passes the real cluster cutoff; (3) its cluster was selected on the real labels and it passes the real gene cutoff. Each gene counts once. For BH it is unchanged.
  - Largest q with an estimated FDR of at most 10%: true FDR 0.024-0.084 over all methods and settings.
  - Largest q with a bad-case FDP (95% quantile) of at most 10%: at most 6.7% of the lists exceed 10%.
  - At a fixed q it is at worst about 10% too low (0.076 against 0.084, 2-level, independent genes).
- **Limit: it is not equally cautious for all methods.** Signals concentrated in few bacteria, true clusters, q = 0.10: estimate 0.019, truth 0.006; BH 0.100 and 0.088. So a comparison at equal estimated FDR can put TreeBH at a disadvantage, not at an advantage, in such settings.
- Power at an estimated FDR of 10% (BH / TreeBH 2-level true clusters / random clusters): big clusters 0.74 / 0.71 / 0.81; concentrated 0.78 / 0.89 / 0.87; 10% of clusters anywhere 0.76 / 0.78 / 0.75; independent 0.76 / 0.72 / 0.72.
- Label: *empirical*; the "every step" count is our own construction (*derived here*, no proof). Gaussian, balanced, strong effects, coarse q grid (9 values); Gene collapse was not tested.
- Decision (user, 2026-12-22): not adopted; an estimate we invented cannot judge our methods. Parked (Open questions, 7).

## 2026-12-22 A published replacement for AdaFilter: list sizes  [exploratory]
- Question (user): how to define E23's true genes better, without AdaFilter? Look at list sizes only, not at how the methods compare (`code/partial_conjunction_sizes.py` in `outputs/3_test/looks/2026-12-22_true_list_dependence/`).
- Result: Fisher's partial conjunction p-value (at least 2 of n cohorts), both directions pooled, level 10%. With BY: 2,256-13,963 genes in 7 of 9 left-out cohorts, 0 for NishiwakiH_2024 and WallenZD_2022. With BH: 1,651-55,527 genes in all 9.
  This corrects "lists valid under any dependence are not usable" above: that held for the Bonferroni form $S_g$ only.
- No published permutation method for "at least 2 of n studies" was found (see `docs/references.md`).
- Decision (user, 2026-12-22): approved as the one change to E23; run as E24.

## 2026-12-22 E24: E23 with a true list that is valid under any dependence  [exploratory]
- Question: does E23's conclusion, that SAL and SBJ have less power than BH at $q = 0.10$, hold if the true genes are defined without AdaFilter?
- **What changes:** the definition of the true genes only. Per gene and direction: drop the smallest one-sided p-value of the reference cohorts, combine the rest with Fisher's method (Benjamini & Heller 2008, at least 2 of n), then BY at 10% over both directions together (valid under any dependence). A gene that passes in both directions is left off.
- **Fixed:** E23's cohorts, methods, saved discoveries, both tests, metrics and decision rule. Nothing is tested or clustered again.
- **Baseline:** the AdaFilter list, scored on the same left-out cohorts as the new list.
- **Cohorts:** a left-out cohort needs at least 100 true genes. NishiwakiH_2024 and WallenZD_2022 have none on the new list and stay as reference cohorts only, so 7 cohorts remain (2 Parkinson, 5 colorectal cancer). Known from the list sizes; no method was scored on the new list before this spec.
- **Decision rule, fixed before the run:** E23's verdicts and flip rule, with the new list at 5% and 20%, and without the genes that lack an exact p-value, in place of the AdaFilter versions. E23's conclusion holds if SAL and SBJ both get "less power than BH" again. If not, the AdaFilter result on the same 7 cohorts tells whether the list or the lost cohorts caused it.
  The list is not changed after seeing how the methods score on it. The run stops if the null check fails: with all reference cohorts but one shuffled, a non-empty list in more than 10% of the shuffles (+ 2 SE).
- **Sources.** *As published:* the partial conjunction p-value, BY, recall, FDP, the sign-flip test. *Adapted:* using such a list as the truth. *Ours:* $\hat F$, the 0.90-1.10 margin, the flip rule. Therefore exploratory.
- **Ran:** `experiments/cohort_power.py`, about 4 minutes, `outputs/3_test/E24_power_fisher_truth/`. Deviations: none. True lists of 2,256-13,963 genes; no gene passed in both directions.
- **Checks before reading the methods:** all lists shared with E23 give exactly E23's scores (378 rows, 9 cohorts); the null check gives an empty list in every one of 3,200 cases (32 settings, 100 shuffles); recall is 0 with the left-out labels shuffled; E23's output folder is unchanged; all 129 unit tests pass.
- **Result** (Mann-Whitney, q = 0.10, 7 left-out cohorts; BH's mean recall 0.44 on the new list, 0.20 on AdaFilter's). Recall relative to BH:

  | Method | New list (90% interval) | Adjusted p | Final power | AdaFilter list, same 7 | E23, 9 cohorts | FDP (BH 0.94) | Final error |
  |---|---|---|---|---|---|---|---|
  | Gene collapse | 0.97 (0.92-0.99) | 0.047 | undecided (Parkinson 0.66) | 0.95 | 0.97 | 0.93 | undecided |
  | Bacteria collapse | 0.90 (0.74-0.97) | 0.047 | undecided | 0.74 | 0.75 | 0.91 | lower |
  | Random clusters | 0.86 (0.66-0.95) | 0.016 | less | 0.65 | 0.68 | 0.89 | lower |
  | SAL | 0.42 (0.30-0.54) | 0.016 | less | 0.26 | 0.37 | 0.71 | lower |
  | SBJ | 0.32 (0.19-0.48) | 0.016 | less | 0.23 | 0.33 | 0.79 | lower |

- **Answer:** E23's conclusion holds: SAL and SBJ have less power than BH at q = 0.10, and no check flips it (range 0.03-0.79 for SAL, 0.03-0.75 for SBJ). They also find less than Random clusters (0.49 and 0.38, p = 0.031).
- **What the list does change:** Random clusters and Bacteria collapse lose less against BH (0.86 and 0.90 instead of 0.65 and 0.74), so part of their loss in E23 was on genes that only AdaFilter lists.
- **Secondary.** Same length as BH: no detectable difference for SAL or SBJ in recall (+0.017, -0.017; p = 0.94) or FDP (-0.103, -0.028; p = 0.22, 0.72). Two-part test: SBJ less (0.34, p = 0.047), SAL undecided (0.29, p = 0.06).
  At q = 0.01 every ratio is above 1 (SAL 1.31, Random 1.31), but only WirbelJ_2018 and YachidaS_2019 carry it (recall about 0.07) and it is undecided.
- **Limits.** The FDP level cannot be read: the lists hold at most 14,000 genes and BH reports up to 95,000. FDP is defined in 6 cohorts. In the two Parkinson cohorts recall is low for every method (BH 0.14 and 0.01), so the result rests on colorectal cancer. The list "without genes that lack an exact p-value" is empty for both Parkinson cohorts. Left-out cohorts share reference cohorts.
- Decision (user, 2026-12-22): build on this list. The extension with several definitions of a discovery is specified below ("E24 extension").

## 2026-12-22 Are BH's extra genes junk?  [exploratory]
- Question (user): BH finds more genes than SAL; are the extra ones false, and why did the shuffle experiments not show a higher FDR?
- Look (`outputs/3_test/looks/2026-12-22_extra_bh_genes/`; saved arrays, Mann-Whitney, 9 left-out cohorts): the share of genes whose direction agrees with the reference cohorts (combined, weights $\sqrt{n}$). Median over cohorts: SAL 0.97, BH only (not SAL) 0.86 (range 0.73-0.95), genes BH does not find at q = 0.20 0.62.
- Reading: the extra genes repeat clearly more often than undiscovered genes, so they are not mostly junk, but they are less clean than SAL's. Correlated genes and shared confounders also raise the agreement, so this is not an FDR.
- Shuffled labels cannot answer it: without any signal the FDR is the chance of at least one discovery (E20b, mean over 15 cohorts: BH 0.039, SAL 2-level 0.056). The FDR with signals present is unknown for all methods (Open questions, 1).

## 2026-12-22 What is a signal? Counting species instead of genes  [exploratory]
- Decision (user, 2026-12-22): defining a signal better than as a single gene is the key to the thesis claim (error control per signal; correlated genes are redundant evidence).
- Question: does counting signals remove the bursts, and for which methods? Neutral unit: the species (bacterium), fixed before any clustering.
- Look (`outputs/3_test/looks/2026-12-22_species_counts/`; the 9 cohorts of E23, exact Mann-Whitney, q = 0.10, 100 label shuffles each, saved arrays). Shuffles with any discovery (BH 31 of 900, SAL 27, SBJ 38, Random 19, Bacteria collapse 26):
  mean number of false species 13.0 for BH (median 1, maximum 66) and 11.8 for Gene collapse; 1.2-1.3 (maximum 2-3) for SAL, SBJ, Random clusters and Bacteria collapse.
- Real labels: BH reports 72-215 species per cohort, SAL 0-94. Of BH's species, 18-43% rest on 1-5 genes. Whether they are false is unknown.
- Reading: BH's bursts do not disappear when species are counted; those of every procedure with a species level do. So this advantage comes from the species level of the tree, not from our clusters (Random and Bacteria collapse do as well).
- Limit: few shuffles have a discovery, and BH's mean rests on a few large ones.
- Decision (user, 2026-12-22): the species alone is too coarse. Accept that a discovery has several valid definitions and compare the methods over a set of them.

## 2026-12-22 Candidate units of discovery: coverage, size, correlation  [exploratory]
- Question: which units that do not come from our clustering can define a discovery between the gene and the species?
- Look (`outputs/3_test/looks/2026-12-22_discovery_units/`; the 9 cohorts of E23, HUMAnN's mapping files, no labels and no method scored). Medians over cohorts; Spearman correlation of 3,000 random gene pairs that share a unit:

  | Unit | Genes covered | Genes per unit | Genes sharing their unit | Median correlation |
  |---|---|---|---|---|
  | UniRef50 in a species | 100% | 1.1 | 19% | 0.37 |
  | eggNOG in a species | 17% | 1.2 | 30% | 0.66 |
  | KO in a species | 7% | 1.2 | 26% | 0.63 |
  | Pfam domain in a species | 67% | 2.6 | 77% | 0.67 |
  | Species | 100% | 3,146 | 100% | 0.55 |
  | UniRef90 family over all species | 100% | 1.4 | 43% | 0.39 |

- Reading: UniRef50, KO and eggNOG barely group anything or cover few genes. Pfam is the only function unit inside a species with real coverage and size. No annotation unit is much more correlated than two genes of one species,
  so sharing a function is not what makes genes redundant; sharing a genome is. Limit: pairs are weighted by unit size, so the rows are not adjusted for species.
- Decision on the set (user, 2026-12-22): write the spec with it, as a modification of E24. The set: gene; gene family over all species; Pfam domain in a species; species. A unit is true if it holds at least one true gene and reported if it holds at least one reported gene (Barber & Ramdas 2017).

## 2026-12-22 E24 extension: the same discoveries counted as genes, gene families, protein domains and species  [exploratory; spec approved 2026-12-22]
- Question: does E24's conclusion, that SAL and SBJ have less power than BH at $q = 0.10$, depend on what counts as one discovery?
- **What changes:** the unit in which recall and FDP are counted. Four definitions: gene in a species (E24, unchanged); gene family (UniRef90) over all species; protein domain (Pfam) in a species; species.
- **Fixed:** E24's true genes, 7 left-out cohorts, 6 methods, saved discoveries, both tests, q, comparisons. Nothing is tested or clustered again.
- **Scoring:** a unit is counted with its direction. (unit, up) is true if it holds at least one true gene that is up, and reported if it holds at least one reported gene that is up; the same for down. For single genes this is exactly E24.
  Recall = share of the true units that are reported; FDP = share of the reported units that are not true, using only genes that at least two reference cohorts test. A gene with several domains counts in each; a gene without a domain is left out at that level.
- **True units per cohort** (counted before the spec; no method scored): genes 2,256-13,963; families 1,995-10,941; domains 2,179-9,233 (78-85% of the true genes have one); species 19-37.
- **Baseline:** BH, and E24's own result at gene level.
- **Metrics:** primary, recall relative to BH at each level. Secondary: FDP; recall and FDP against a BH list with the same number of genes; recall of 100 random gene lists of the same length (large units are easy to hit).
- **Decision rule.** Each new level gets E24's verdict per method (less / more / similar / undecided) with E24's flip checks; "each bacterium once" is dropped, as it has no meaning for families and species.
  (1) The conclusion does not depend on the definition if SAL and SBJ both get "less" at all three new levels. (2) A claim of "more" at some level needs p < 0.05 after Holm over the three levels, on top of the Westfall-Young adjustment over methods.
  (3) Otherwise the answer is given per level. How the ratio changes from gene to species is described, not tested. All levels are reported, and none is added or removed after the run.
- **Sources.** *As published:* true and reported groups (Barber & Ramdas 2017), several levels for one list (Katsevich & Sabatti 2019), recall, FDP, Holm. *Adapted:* the direction of a unit; E24's list as truth. *Ours:* the 0.90-1.10 margin and the flip rule. Therefore exploratory.
- **Assumptions and limits.** The FDR of the true list holds for genes; it does not carry over to units, so a true species may rest on a false gene. With 19-37 true species, one species moves recall by 3-5 points.
  Species are the groups of Bacteria collapse and families those of Gene collapse, so these levels may favour the baselines, not our clusters. FDP is not the FDR. Redundancy is not tested.
- **Checks before reading the methods:** the gene level equals E24's `scores.csv` exactly; the unit function equals a brute-force version on small random data; E24's existing tables and figures are unchanged.
- **Runtime:** about 5 minutes (E24's scoring took 1-3 minutes per cohort, in parallel); no pilot. **Outputs:** `scores_units.csv`, `decisions_units.csv`, `final_results_units.csv`, `equal_length_units.csv` and `power_by_definition.png` in E24's folder.
- **Ran:** `experiments/power_by_unit.py`, 1 minute. Deviations: none. **Checks:** the gene level equals E24's scores exactly (756 rows); the unit function equals the brute-force version; `score_task`, refactored to share its first part, still gives E24's rows (checked on WirbelJ_2018); E24's files are unchanged.
- **Result** (Mann-Whitney, q = 0.10, 7 cohorts). Recall relative to BH (90% interval), and mean recall:

  | Method | Gene (E24) | Gene family | Domain in a species | Species |
  |---|---|---|---|---|
  | SAL | 0.42 (0.30-0.54) | 0.50 (0.34-0.64) | 0.46 (0.31-0.59) | 0.32 (0.20-0.49) |
  | SBJ | 0.32 (0.19-0.48) | 0.38 (0.22-0.55) | 0.35 (0.21-0.50) | 0.27 (0.17-0.40) |
  | Random clusters | 0.86 | 0.87 | 0.82 | 0.34 |
  | Bacteria collapse | 0.90 | 0.91 | 0.85 | 0.36 |
  | Gene collapse | 0.97 | 0.96 | 0.97 | 0.98 |
  | BH, mean recall | 0.44 | 0.45 | 0.49 | 0.88 |
  | Random gene list as long as BH's, mean recall | 0.06 | 0.08 | 0.13 | 0.99 |

- **Answer:** the conclusion does not depend on the definition (rule 1): SAL and SBJ have less power than BH at all three new levels (adjusted p = 0.016 each), and no check flips it. Rule 2 is not needed, as no method gets "more".
- **Against Random clusters:** SAL and SBJ find less for families and domains (0.43-0.58, p = 0.031); for species the difference is undecided (0.97 and 0.82).
- **The species level does not measure power well:** a random gene list as long as BH's reaches 0.99 of the true species, more than BH (0.88). Recall there rewards lists that are long and spread out.
- **Secondary.** FDP is lower than BH's at every level for SAL (-0.20 to -0.24) and SBJ (-0.15 to -0.19; undecided for families). Against a BH list with the same number of genes: no detectable difference at gene, family and domain level; fewer true species (SAL -0.24, SBJ -0.29; p = 0.031) without a detectable difference in FDP.
  Two-part test: SBJ less at every level; SAL less at the three new levels, undecided for genes.
- **Limits:** as in the spec. FDP is defined in 6 cohorts. The levels use the same discoveries and the same true genes, so they are not independent confirmations.
- Decision: (pending, user).

## 2026-12-22 Is BH's 10% also 10% of the reported species?  [exploratory]
- Question: BH controls the share of false *genes*. What share of the reported *species* is false, when real signals are present?
- Design (*ours*; a real-data simulation with partly known truth). Species with at least one true gene of E24 keep their real p-values (19-34 per cohort); all other species get the p-values of one joint label shuffle.
  Sparsity and correlation inside a species are untouched, so the cached clusters stay valid. A discovery in a shuffled species is false for certain. Discoveries in the kept species count as not false.
- Look (`outputs/3_test/looks/2026-12-22_species_level_error/`, tables and code; JoS_2022, WirbelJ_2018, YachidaS_2019, YuJ_2015, ZellerG_2014; exact Mann-Whitney, 48 shuffles, q = 0.10).
  Recall = share of E24's true genes found. Means over shuffles, then over the 5 cohorts:

  | Method | False genes | False species | Recall |
  |---|---|---|---|
  | BH | 0.059 | 0.644 | 0.483 |
  | BY | 0.002 | 0.074 | 0.058 |
  | Gene collapse, TreeBH | 0.056 | 0.639 | 0.484 |
  | Bacteria collapse, TreeBH | 0.024 | 0.028 | 0.370 |
  | Random clusters, TreeBH 2-level | 0.018 | 0.025 | 0.333 |
  | SAL, TreeBH 2-level | 0.010 | 0.033 | 0.157 |
  | SBJ, TreeBH 2-level | 0.012 | 0.039 | 0.129 |

- BH's share of false species is 0.47-0.75 in every cohort. On average BH reports 17,214 genes, of which 1,050 are false; the false ones spread over 46 of the 69 reported species.
- Simple repairs of BH (4 cohorts, without YachidaS_2019; BH there: 0.057, 0.688, recall 0.548). Keeping only species with BH discoveries in at least 10% of their genes: false species 0.064, recall 0.543; at least 1% of their genes: 0.195;
  at least 5 genes: 0.462. BH run separately inside each species: false genes 0.179, false species 0.364.
- Reading: BH holds its promise for genes and gives none for species. Every procedure with a species step repairs this, Random clusters included, so the repair is not evidence for our clusters. Bacteria collapse finds more than twice SAL's true genes.
- Limits: the species is the unit that was shuffled, so false genes or clusters inside an associated species are not seen, and the design suits methods and filters that work on whole species. Links between kept and shuffled species are broken.
  The filter has no guarantee. 5 cohorts, methods already scored on them, no formal test.
- Decision: (pending, user). Proposed as the starting point of `docs/goal_signal_level_error.md`.

## 2026-12-22 Which error estimate can be used on the real lists?  [exploratory]
- Question (user): the truth is unknown, so what does a statement like "5% of the genes are false" rest on? The numbers of the previous entry are exact counts in *constructed* data (design A), not estimates for the real lists.
- Estimator checked: the shuffle plug-in for a p-value cutoff (*known* for genes: SAM, Tusher et al. 2001; for filtered lists: the permutation version of Focused BH, Katsevich et al. 2023, no proof). Mean number of species with a gene at or below
  BH's real cutoff under shuffled labels, divided by the number of reported species; the same for genes.
- Look (`outputs/3_test/looks/2026-12-22_error_estimators/`, tables and code; WirbelJ_2018, ZellerG_2014, YuJ_2015, JoS_2022; exact Mann-Whitney, BH, q = 0.10). Design A: 24 constructed lists, each estimated from 72 other shuffles. Real lists: 96 shuffles.
  Means over the 4 cohorts:

  | Data | False genes: counted / estimated | False species: counted / estimated |
  |---|---|---|
  | Design A | 0.056 / 0.083 | 0.685 / 0.894 |
  | Real list | unknown / 0.088 | unknown / 0.788 (0.77-0.81) |

- Reading: where the count is known, the estimate is too high in all 4 cohorts (species: by 0.18-0.24). One reason is that it treats every species as not associated. So the real lists' 0.79 is probably too high as well, by an unknown amount; the problem is not an artefact
  of design A alone. A correction for the share of associated species (as Storey's $\pi_0$) is an obvious candidate; not tried.
- Limits: works for one p-value cutoff (BH), not for TreeBH (earlier toy check). Design A is itself constructed. Shuffles do not see confounding.
- Decision: (pending, user).

## 2026-12-22 E25, stage 1: how other fields define a discovery and redundancy  [literature]
Brief: `docs/goal_1_problem_definition.md` (user; its stages are approved). Sources with links and quotes: `docs/references.md`, "What one discovery is, and the error at coarser levels". *Read* = the paper's own text, in the parts used.
- **The question is old and has the same answer in four fields:** the FDR belongs to the unit that is counted, and control for a fine unit does not carry over to a coarser one.

  | Field | Fine unit → reported unit | How the reported unit is defined | Source |
  |---|---|---|---|
  | Genetics | SNP → locus | correlation between SNPs, cut fixed in advance | Brzyski 2017; Sesia 2020 (both read) |
  | Brain imaging | voxel → peak or cluster | peak or connected region above a threshold | Chumbley 2010 (read) |
  | Multi-resolution testing | variable → group, many partitions | any partition fixed before the outcome is seen | Barber & Ramdas 2017; Katsevich & Sabatti 2019 (both read) |
  | Proteomics | spectrum → protein | the protein a spectrum maps to | Reiter 2009; Nesvizhskii 2010; The 2016 (all read) |
  | Gene sets | GO term → representative term | similarity of terms, one representative per cluster | Supek 2011 (REVIGO); Katsevich 2023 (Focused BH) (both read) |

- **Proteomics is the closest case, and new to this project.** Correct spectra pile up on a few proteins, wrong ones scatter over the database, so "a 20% FDR at the peptide level translates into a 40% FDR at the protein level" (Nesvizhskii 2010, Fig. 13). Species are our proteins.
- **Is the brief's formula published? Yes, in approximate form.** Katsevich & Sabatti (2019, section 2.1): $\mathrm{FDP}_{\mathrm{grp}} \approx (\lvert S_{\mathrm{ind}} \rvert / \lvert S_{\mathrm{grp}} \rvert) \, \mathrm{FDP}_{\mathrm{ind}}$, if every false discovery falls in its own group.
  The brief's version adds the factor $V / V_s$ (false genes per false unit), which makes it exact. That factor and the bound $\mathrm{FDP}_s \le (\lvert R \rvert / R_s) \, \mathrm{FDP}_{\mathrm{gene}}$ are *derived here* (one line of algebra). It must not be presented as a new result.
- **Two meanings of a false unit exist** (The 2016): the unit is truly absent ($H_A$), or its reported evidence is wrong ($H_I$). They give "dramatically different" numbers. Ours is the first; the second is a sensitivity check.
- **Redundancy** is defined through similarity that ignores the outcome (Brzyski: a correlation "that would result in considering the signals at these two SNPs as indistinguishable", chosen a priori; REVIGO: semantic similarity) or through the outcome given the others (Sesia: conditional nulls). REVIGO treats it as a problem of reading; Brzyski and Focused BH as a problem of error.
- **Estimators found.** MAYU (Reiter 2009) corrects the plain count of chance hits for units that are truly present: the correction the last entry called "an obvious candidate". It is published, so it is used next to the shuffle plug-in.
- **Known / adapted / ours.** *Known:* group FDR, several levels at once, the approximate link, MAYU, average power. *Adapted:* correlation units from another cohort (Sesia cuts one LD dendrogram at several heights; we cut a complete-linkage tree of an independent cohort); MAYU with label shuffles in place of decoys. *Ours:* the exact link and its bound, one new estimator (below).
- Not found: an evaluation of BH-type methods at several levels on gene-level microbiome data (absence in these searches, not proof).

## 2026-12-22 E25, stage 2: formal statement, one recommendation per question  [theory]
Setting: genes $g = 1, \dots, d$ of one cohort, each with the null "not associated with $y$" (marginal, two-sided). A method reports a set $R$. A level $s$ is a partition fixed without the tested data. $R_s$, $V_s$: reported and false units; a unit is false if it is reported and holds no associated gene.
1. **When are two genes the same finding?** *Recommendation:* when they belong to one species and rise and fall together in **another** cohort. At level $r$, units come from complete linkage on $1 - \rho$ inside each species, cut at $1 - r$, so **every** pair of a unit has $\rho \ge r$ there.
   This turns similarity into a partition without chains (A like B, B like C, A unlike C puts A and C apart). The species itself is the coarsest level because readers name species, not because its genes are similar.
   *Best argument against:* high correlation does not mean one biological cause, and correlation in healthy adults of one country may not hold elsewhere. *Why the others lose:* the conditional rule needs the labels and depends on $n$ (test 5); protein domains are no partition and leave 33% of the genes out (log, "Candidate units"), and gene coordinates are not in our data.
2. **Which levels?** *Recommendation:* five, nested: gene, $r = 0.9$, $0.7$, $0.5$, species. The index means "every two genes of a unit correlate at least $r$ in the reference cohort", the same sentence for every species and cohort, because one reference cohort (JieZ_2017, 385 samples, labels unused) serves all.
   *Best argument against:* the three cuts are arbitrary and genes missing from the reference (8-28%) stay single below the species level, which can only raise the error there. Both are checked by a second reference, average linkage and leaving those genes out.
3. **Which error?** *Recommendation:* the mean FDP at each of the five levels ($\mathrm{FDR}_s$), summarised by the **largest** of the five. "Largest at most $q$" is exactly the guarantee of the p-filter (all partitions at once), so it favours no level.
   *Best argument against:* it asks for more than most readers need, and costs power whenever one level is hard; also a mean hides rare bursts. The curve is therefore always shown, with $P(\mathrm{FDP}_s > q)$ as a secondary number. Control of the worst level is lost power for a reader of one level only (p-filter lists are subsets of BH's).
4. **Which power?** *Recommendation:* gene recall, the share of the associated genes that are reported (average power), read only next to the worst-level error. A random list of $K$ genes gets $K / d$, so long scattered lists gain nothing; no correlation enters.
   *Best argument against:* copies count, so one large genome weighs more than ten small modules. Hence the three kinds of planted signal are reported separately and averaged with equal weight, and recall with each species counted once is the check.
5. **Is redundancy a goal of its own?** *Recommendation:* no. It is the cause of the error at coarser levels, and harmless if the error is controlled at every level: such a list can be read as species, units or genes without being misled, and grouping it for display costs nothing. $\lvert R \rvert / R_s$ stays a descriptive number, useful because it is visible on real lists and bounds the damage: $\mathrm{FDP}_s \le (\lvert R \rvert / R_s) \, \mathrm{FDP}_{\mathrm{gene}}$.
   *Best argument against:* a reader who follows up the first 20 genes may test one signal 20 times. That is a loss of a ranking, not of a list, and is solved by picking one gene per unit when choosing candidates.

## 2026-12-22 E25, stage 3: the six tests of every definition, on toy data  [experiment]
Code `experiments/level_definitions.py` (expected values written in the file before the first run), 192 toy cohorts of 2,400 genes, `outputs/3_test/E25_discovery_levels/tables/definition_checks.csv`. No real data and no method's real score.
Each cell: expected → observed. **✗** = breaks the requirement. *n/a* = the test has no meaning there. Levels in the toy: gene, r = 0.9, 0.7, 0.5, species.

| Definition | 1 Copies (50 of one gene) | 2 Independence | 3 Trivial lists | 4 Neutrality | 5 Labels | 6 One sentence |
|---|---|---|---|---|---|---|
| **Same finding:** species | FDP unchanged, redundancy + 50 / R_s → exact | redundancy > 1 → 9.3, FDP + 0.45 **✗** | as below | fixed names → yes | unused | "same species" |
| correlation ≥ r for every pair, other cohort (**chosen**) | unchanged; + 50 / R_s → exact | all equal gene level, 1 → exact | as below | other cohort → yes | unused; findings in a block of 8: 1 at n = 120 and 2,000 → 1.0, 1.0 | "every two genes of a unit correlate at least r in another cohort" |
| correlation in the tested data | not run | equal, 1 → exact | n/a | is SAL's own partition → **✗**; error lowest for SAL → 0.025, but also 0.024 with the neutral units, so no effect on the toy's ranking | unused | as above |
| correlation, chained | not run | equal, 1 → exact | n/a | yes | unused | pairs far below r → 0.69 in the blocks (not as expected), 0.29 in a chain **✗** |
| conditional on y | no new finding → by construction | 1 → 1.06 | n/a | no partition used → yes | findings in a block of 8 grow with n → 1.07 at 120, 8.0 at 2,000 **✗** | needs a model of y |
| protein domain | n/a | n/a | n/a | yes | unused | no partition: 33% of genes have none, many have several **✗** (saved look) |
| **False unit:** no associated gene (**chosen**) | unchanged → 0 | equal → 0 | nothing 0; everything = share of null units → 0.75 / 0.75 (species) | yes | no signal: same at every level → 0.089 at all five | "nothing in this unit is associated" |
| no associated gene *among the reported* | unchanged → 0 | equal | never below the chosen one → 0.80 against 0.75 (random list) | yes | same | truth depends on the list, so it is not a hypothesis fixed in advance |
| **Error:** FDR at each level (**chosen**) | unchanged above the gene → 0; the gene level itself moves by −0.012 | equal → 0 | random list: share of null units → 0.75 / 0.75 (species), 0.88 / 0.88 (gene) | order of the baselines equal for r = 0.7, 0.5, true blocks | 0.089 ± 0.021 at all levels, q = 0.10 | below |
| largest FDR over the levels (**headline**) | unchanged unless the gene level is the largest | equals gene FDR | 0; 0.88; 0.88 | BH worst (0.37), then BH inside species (0.17) | 0.089 | below |
| share of reported genes in false units | unchanged → −0.011 **✗** (copies of true genes dilute it) | equal | 0; share of genes | yes | 1 when anything is reported | yes |
| **Power:** gene recall (**headline**) | *should* not move; missed gene copied → −0.10 **(weakness)** | equal at all levels | random list: K / d = 0.127 → 0.129 | no partition | shuffled labels: 0 → 0.0002 | below |
| recall, each species once (check) | missed gene copied → −0.024 | – | random list 0.127 → 0.130 | species only | – | yes |
| species recall | 0 → 0 | – | random list should be low → 0.996 **✗** | yes | – | yes |
| correlation-weighted recall | 0 → −0.007 | – | 0.127 → 0.128 | weights from the tested data **✗** (favoured SAL, log 2026-12-22) | – | no |
| **Redundancy:** reported genes per unit (descriptive) | (\|R\| + 50) / R_s → exact | 1 → 1 (correlation units) | everything d / U → 8.0 (r = 0.5), 40 (species) | yes | – | "genes per reported unit" |
| nearest-neighbour ρ² (E22) | does not enter the link; 1 copy 0.37, 50 copies 0.81 **✗** | 0 → 0.106, needs a chance level **✗** | undefined for one gene | yes | – | no |

- **Dropped:** same-data clusters, chained units, the conditional rule, domains, gene-weighted error, species recall, correlation-weighted recall, NNR.
- **Kept with a recorded failure.** (a) *Species* fails independence: the species error rises even if the genes of a species are unrelated. So the species level measures what readers name, not redundancy; it stays for that reason only. (b) *Gene recall* counts copies; kept because every alternative failed a harder test, with recall per species as its check.
- **Not as I expected:** the chained rule did not fail in the toy (its blocks hold no chains; a separate chain of 10 genes, neighbours at 0.87, does show it: lowest pair 0.29 chained, 0.65 average, 0.84 every pair). Same-data clusters changed no ranking here. The price of "every pair": that chain is cut into 5 units, so close neighbours can be counted apart.
- Limit: recall is 0.99 for most methods in this toy, so it says nothing about how methods rank by power.

## 2026-12-22 E25, stage 4: FREEZE of definitions, metrics and design  [decision; written before any method was scored on them]
**Definitions.** Reference cohort JieZ_2017 (healthy and cardiovascular, 385 samples; labels unused). Levels: gene; units at $r = 0.9, 0.7, 0.5$ (complete linkage on $1 - \rho$, Spearman, inside each species, cut at $1 - r$); species. A tested gene that the reference does not hold is its own unit below the species level.
A unit is *reported* if it holds a reported gene, *false* if it is reported and holds no associated gene. $\mathrm{FDP}_s = V_s / \max(R_s, 1)$.

**Headline metrics (two; no third, as redundancy is not a goal).**
1. *Error:* $\mathrm{FDR}_s$ = mean $\mathrm{FDP}_s$ (Barber & Ramdas 2017), at all five levels; the headline is the largest of the five. "Whichever way you read the list, as genes, as groups of genes or as species, at most this share of what you name has nothing to do with the disease."
2. *Power:* gene recall = share of the associated genes that are reported (average power). "The share of the truly associated genes that the list contains."

*Reading rule:* a level **holds** for a method if the mean over the 5 cohorts is at most 0.10 + 2 SE (SE over cohorts). Power is compared among methods whose five levels hold. Secondary, never deciding: $P(\mathrm{FDP}_s > 0.10)$, genes per unit, strict false units, recall per species.

**Methods,** as published, nominal $q = 0.10$, exact Mann-Whitney: BH; BY; BH inside each species; BH keeping species with discoveries in at least 10% of their genes; TreeBH species → gene; TreeBH species → cluster → gene with SAL and with Random clusters; Focused BH with one gene per species and with one gene per SAL cluster; p-filter with gene + species, and with all five levels.
The last one is handed the units that define the error. It is the published method made for this guarantee, not a new one, but it is judged at home; the sensitivity units below are the fair view of it.

**Design A** (as in the log): species with at least one true gene of E24 keep their real p-values, all others get one joint label shuffle; 48 lists per cohort. Genes in kept species count as associated, so errors below the species level are *lower bounds*. Power: share of E24's true genes found in the right direction.

**Design B** (Wirbel et al. 2024): all labels shuffled, then a signal planted in 20 random species, one kind per list, 48 lists per cohort and kind.
- *Kinds:* whole species (all tested genes); module (one $r = 0.7$ unit of at least 20 tested genes); scattered (as many random genes of the species as its module has). Eligible species: 500 to 5,000 tested genes and at least one such module.
- *Effect:* Wirbel's moderate setting, scaling 2 and prevalence shift 0.2, the group with the signal alternating between signals (scattered: between genes). It is the same in every cohort. Real replicated genes show a median prevalence difference of 0.22 to 0.24 in the three cohorts with n < 130, 0.07 to 0.10 in the two larger ones.
- *Adapted:* a whole species or module is present in a sample if at least half of its genes are, and is exchanged between samples as one block, so its inner correlations survive. For one gene this is Wirbel's rule. Values are not rescaled to a constant sum, so unplanted genes are untouched and null.
- Clusters of the planted species are refitted on the planted data.
- *Checks before scoring:* the planted effect; p-values of unplanted genes uniform; every method with nothing planted.

**Estimators,** each compared with the counted error in A and B (12 lists per cohort and setting; bias and SD): shuffle plug-in at the BH cutoff (SAM; published); MAYU (published; shuffles instead of decoys, 10 size bins); held-out units (*ours*; errs high). Held-out units: $\hat V_s = \sum_{u\ \mathrm{not\ reported}} h_u / (B + 1 - h_u)$, with $h_u$ the shuffles (of $B$) in which unit $u$ is reported when the reported units keep their real p-values and all others get shuffled ones.
A null unit is unreported with probability $1 - \pi_u$ and then adds $\pi_u / (1 - \pi_u)$, so null units contribute $\pi_u$ on average; missed true units only add to it (*derived here*). It works for any method and level. No estimator decides which method is better.

**Sensitivity of the ranking** (fixed now): QinJ_2012 as reference; average linkage; genes missing from the reference left out; strict false units; recall per species.

**Predictions.** BH: gene level holds, species level fails in both designs; the levels between lie between. Methods with a species step repair the species level. Scattered signals are the hardest for the species-share filter. If TreeBH species → gene holds at all five levels, the case for a new method rests on power alone.
Nothing above changes after this point; flaws found later are reported as findings.

## 2026-12-22 E25, stage 5: error at every level and power of the existing methods  [experiment]
Code `experiments/level_errors.py`, `evaluation/levels.py`; outputs `outputs/3_test/E25_discovery_levels/` (`error_and_power.csv`, `by_cohort.csv`, `estimator_bias.csv`, `sensitivity.csv`, `error_by_level.png`). Five cohorts, 48 lists per cohort and signal, q = 0.10. Report: `docs/problem_definition.md`.
Every error below is the *counted* FDR (truth known) unless an estimator is named.
- **Not blind:** design A's gene and species errors were known for BH, TreeBH and the 10% filter from the earlier look. The levels between, the other methods and all of design B were not.
- **Null check of design B.** (1) Planted effect, medians: AUROC deviation 0.03 to 0.07, prevalence difference 0.04 to 0.10; 11 to 48% of the planted genes have p ≤ 0.01. This is weaker than the real replicated genes (AUROC deviation 0.04 to 0.13).
  (2) Unplanted genes, share with p ≤ 0.01 divided by 0.01: JoS 1.01, Wirbel **0.67**, Yachida 1.06, YuJ 0.90, Zeller 0.89. (3) Nothing planted, FDR (the same at every level): BH 0.027, TreeBH species → gene 0.021, SAL 0.023, 10% filter 0.008, BY 0.000, Focused BH 0.023, p-filter 0.006 and 0.015, Random clusters 0.017, **BH inside each species 0.998**.
- **Wirbel's low value is the draw, not the test.** The saved p-values equal a recomputation from their shuffles, and over all 999 shuffles the ratio is 0.94 (others 0.90 to 1.00). No random set of 48 out of 400 fresh shuffles was as quiet. So its errors are understated here. Rerun on shuffles 201 to 248 (`--first-shuffle 200`, ratio 1.02): no method's verdict changes, one more BH cell fails (scattered, r = 0.7), TreeBH species → gene has 0.074 as its largest mean error.
- **Error at every level and power** (mean of 5 cohorts; \* = above 0.10 + 2 SE; errors of A below the species level are lower bounds):

  | Method | Signal | gene | r = 0.9 | r = 0.7 | r = 0.5 | species | recall | genes |
  |---|---|---|---|---|---|---|---|---|
  | BH | A: real | 0.06 | 0.07 | 0.09 | 0.10 | 0.64* | 0.483 | 17,214 |
  |  | B: whole species | 0.07 | 0.14* | 0.28* | 0.38* | 0.72* | 0.137 | 7,567 |
  |  | B: module | 0.04 | 0.12 | 0.42* | 0.42* | 0.35* | 0.114 | 723 |
  |  | B: scattered | 0.04 | 0.07 | 0.14 | 0.18* | 0.36* | 0.097 | 613 |
  | BY | A: real | 0.00 | 0.00 | 0.00 | 0.01 | 0.07 | 0.058 | 1,426 |
  |  | B: whole species | 0.00 | 0.01 | 0.03 | 0.05 | 0.29* | 0.075 | 3,807 |
  |  | B: module | 0.00 | 0.01 | 0.10 | 0.10 | 0.09 | 0.070 | 420 |
  |  | B: scattered | 0.00 | 0.00 | 0.01 | 0.01 | 0.05 | 0.056 | 328 |
  | BH inside each species | A: real | 0.20* | 0.18* | 0.21* | 0.24* | 0.35* | 0.655 | 50,938 |
  |  | B: whole species | 0.38* | 0.43* | 0.53* | 0.58* | 0.57* | 0.314 | 26,295 |
  |  | B: module | 0.84* | 0.92* | 0.99* | 0.99* | 0.68* | 0.300 | 13,209 |
  |  | B: scattered | 0.84* | 0.86* | 0.89* | 0.89* | 0.59* | 0.256 | 12,979 |
  | BH, species with 10% of genes | A: real | 0.03 | 0.02 | 0.02 | 0.02 | 0.06 | 0.472 | 14,176 |
  |  | B: whole species | 0.02 | 0.02 | 0.03 | 0.04 | 0.04 | 0.134 | 6,976 |
  |  | B: module | 0.00 | 0.01 | 0.03 | 0.03 | 0.01 | 0.095 | 582 |
  |  | B: scattered | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.065 | 422 |
  | TreeBH species → gene | A: real | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.370 | 8,735 |
  |  | B: whole species | 0.01 | 0.00 | 0.01 | 0.01 | 0.02 | 0.124 | 6,329 |
  |  | B: module | 0.01 | 0.02 | 0.07 | 0.06 | 0.02 | 0.119 | 726 |
  |  | B: scattered | 0.04 | 0.02 | 0.02 | 0.02 | 0.02 | 0.110 | 730 |
  | TreeBH, Random clusters | A: real | 0.02 | 0.01 | 0.00 | 0.00 | 0.02 | 0.333 | 6,574 |
  |  | B: whole species | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.116 | 5,898 |
  |  | B: module | 0.01 | 0.01 | 0.05 | 0.04 | 0.02 | 0.110 | 667 |
  |  | B: scattered | 0.03 | 0.02 | 0.02 | 0.02 | 0.02 | 0.093 | 606 |
  | TreeBH, SAL | A: real | 0.01 | 0.01 | 0.00 | 0.00 | 0.03 | 0.157 | 3,626 |
  |  | B: whole species | 0.01 | 0.01 | 0.01 | 0.01 | 0.03 | 0.071 | 3,615 |
  |  | B: module | 0.01 | 0.02 | 0.05 | 0.04 | 0.03 | 0.058 | 349 |
  |  | B: scattered | 0.01 | 0.01 | 0.02 | 0.02 | 0.04 | 0.100 | 587 |
  | Focused BH, one per species | A: real | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.000 | 6 |
  |  | B: whole species | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.000 | 3 |
  |  | B: module | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.000 | 2 |
  |  | B: scattered | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.001 | 4 |
  | Focused BH, one per SAL cluster | A: real | 0.02 | 0.02 | 0.02 | 0.02 | 0.10 | 0.002 | 166 |
  |  | B: whole species | 0.02 | 0.02 | 0.03 | 0.04 | 0.21 | 0.003 | 182 |
  |  | B: module | 0.02 | 0.02 | 0.04 | 0.04 | 0.03 | 0.001 | 5 |
  |  | B: scattered | 0.02 | 0.03 | 0.06 | 0.09 | 0.23* | 0.035 | 199 |
  | p-filter, gene + species | A: real | 0.01 | 0.01 | 0.01 | 0.00 | 0.03 | 0.326 | 10,518 |
  |  | B: whole species | 0.01 | 0.00 | 0.01 | 0.01 | 0.02 | 0.126 | 6,407 |
  |  | B: module | 0.01 | 0.01 | 0.06 | 0.06 | 0.01 | 0.108 | 640 |
  |  | B: scattered | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 | 0.095 | 564 |
  | p-filter, all levels | A: real | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.207 | 5,543 |
  |  | B: whole species | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.077 | 3,895 |
  |  | B: module | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.054 | 301 |
  |  | B: scattered | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.067 | 389 |

- **BH** holds for genes and fails for species under every signal (0.35 to 0.72). Its levels between fail with planted signals only.
- **Hold in all 20 cells:** TreeBH with species → gene, Random clusters or SAL; BH with the 10% filter; both p-filters; Focused BH with one gene per species. A mean hides bursts: P(FDP > 0.10) of TreeBH species → gene is up to 0.16, of BH up to 1.0.
- **Power among them,** recall minus that of TreeBH species → gene, paired over cohorts (SE): 10% filter A +0.102 (0.063), B −0.020 (0.007); SAL A −0.213 (0.100), B −0.042 (0.014); Random clusters A −0.036 (0.038), B −0.012 (0.003); p-filter gene + species A −0.043 (0.036), B −0.008 (0.005); p-filter all levels A −0.162 (0.086), B −0.052 (0.017). BH itself: A +0.113 (0.061), B −0.002 (0.003).
- **Predictions of the freeze.** *Right:* BH holds for genes and fails for species; a species step repairs it; scattered signals are the hardest for the 10% filter (0.065 against BH's 0.097; it loses power, not validity). *Wrong:* with planted modules the worst level is r = 0.7 (0.42), not species (0.35). *Applies:* TreeBH species → gene holds everywhere, so the case for a new method rests on power.
- **Frozen sensitivities.** QinJ_2012 units, average linkage, held genes only, strict false units: the same methods hold in all four; 7 of 220 cells change verdict, all of BH or BH inside species. Recall with each species counted once: same picture, except that the 10% filter falls behind in B (0.016 against 0.082 for scattered genes) and is level with TreeBH species → gene in whole species; the p-filter with gene + species is then level with that tree or slightly above it (A 0.168 against 0.157).
- **Estimators, bias (SD) for BH's lists** over the four signals; other methods and each signal in `estimator_bias.csv`:

  | Estimator | gene | r = 0.9 to 0.5 | species |
  |---|---|---|---|
  | Shuffle plug-in (SAM) | +0.01 to +0.04 (0.05–0.07) | +0.05 to +0.13 (0.06–0.32) | +0.09 to +0.22 (0.11–0.24) |
  | MAYU (adapted) | −0.01 to +0.02 (0.05–0.07) | −0.08 to +0.03 (0.06–0.24) | −0.11 to −0.02 (0.12–0.16) |
  | Held-out units (*ours*) | +0.04 to +0.24 (0.06–0.37) | +0.08 to +0.33 (0.08–0.42) | +0.02 to +0.21 (0.23–0.32) |
  | All labels shuffled | −0.03 to 0.00 (0.05–0.07) | −0.34 to −0.04 (0.06–0.39) | −0.71 to −0.27 (0.11–0.33) |

  For TreeBH species → gene the held-out units have a bias of +0.01 to +0.02 (SD 0.04–0.06) at the species level, but up to +0.34 (SD 0.46) below it. That is not caused by empty lists: the bias stays in lists of 10 or more units.
- **Real lists** (truth unknown, mean of 5 cohorts). BH, species level (127 species): MAYU 0.44, plug-in 0.76, held-out units 0.27. BH, gene level: 0.09, 0.10, 0.11. TreeBH species → gene: 0.04 to 0.06 at every level (held-out units).
  The held-out estimate (0.27) lies below MAYU, which itself erred low, so "errs high" does not hold for it when a method reports most null units: few are left out to count. Not usable for BH above the gene level.
- **Added after the freeze, never deciding:** the row "all labels shuffled", the view of lists with 10 or more units, the Wirbel rerun. **Not used:** the left-out cohort as an estimator, because it defines the true species of A and does not exist in B.
- **Limits.** Weak planted signals (recall near 0.1 for every method). JoS_2022 carries no information on power in A (recall 0.005 for BH, as in E24). The planted modules are units of the r = 0.7 level itself. Two diseases. TreeBH has no guarantee at the levels between species and gene (largest cohort mean 0.14).
- **Conclusion.** The problem is real for BH and solved by existing methods. No new method is needed to control the error; one is justified only by power on every kind of signal. Our current lead (SAL) is valid but finds less than the plain species → gene tree in both designs.
- **What must change in goal 2's brief** (`docs/goal_signal_level_error.md`, not edited):
  1. *Levels:* five (gene, r = 0.9, 0.7, 0.5, species) instead of three; modules are the units from JieZ_2017.
  2. *Validity:* all 20 cells (5 levels × A and three signals of B), with the largest as the headline.
  3. *Table "First evidence":* replace by the table above. Stages 1 to 3 are done; the run starts at stage 4.
  4. *Baselines to beat:* TreeBH species → gene **and** the 10% filter, not the single best one, because each loses where the other wins. SAL is no longer the lead.
  5. *"Does clustering add anything?"* On these cohorts, no: SAL loses power and gains no validity. The one-vote problem is a reason to drop the cluster level, not the first target.
  6. *The conjecture on the 10% filter* is settled: it loses power for scattered genes, not validity.
  7. *Confirmation cohorts:* JieZ_2017 and QinJ_2012 define units. JieZ_2017 needs QinJ_2012's units or has to be left out.
  8. *Design B:* fix a second, stronger effect before scoring, since recall near 0.1 leaves little to compare. Use at least 100 shuffles per cohort: 48 can be an unusual draw.
  9. *Redundancy of the top 20 (E22):* drop as a metric; report genes per unit.
  10. *Scope:* ask first whether goal 2 is still worth a run, since the room above the two repairs is at most about 0.01 of recall in A and B if each is used where it is best.

## 2026-12-23 E26, stage 1: the design of goal 2, extended and checked  [experiment]
Spec: `docs/goal_signal_level_error.md`, approved by the user on 2026-12-23 by starting the run. Code: `experiments/level_methods.py` (lists, scores), `experiments/level_summary.py` (tables, decision rule, figures), `tests/test_level_methods.py`; outputs: `outputs/3_test/E26_level_methods/`.
- **Added to E25's design.** The strong signal (scaling 5, prevalence shift 0.3), "nothing planted" as a scored cell, 200 lists per cohort and cell. The first 48 lists are E25's own; both strengths plant the same genes in the same samples. The planted lists are built once and saved (`cache/planted_lists/`), so every method is scored on the same ones.
- **Units of the 13 confirmation cohorts** fitted in JieZ_2017 and QinJ_2012 into new files (`cache/reference_units/*_confirmation.npz`). No cell was computed on these cohorts.
- **Checks, before the full scoring; all pass.**
  1. *E25 reproduced:* on its 48 lists, all 145,200 error rows and 13,200 power rows are identical.
  2. *Strong above moderate in every kind, no median above 0.13.* Median AUROC deviation of the planted genes, range over the five cohorts: moderate 0.029 to 0.059, strong 0.042 to 0.090 (predicted 0.04 to 0.11). Planted genes with p ≤ 0.01: 14 to 46%, and 26 to 72%.
  3. *Unplanted genes, share with p ≤ 0.01 divided by 0.01* (allowed 0.80 to 1.20): JoS 1.03, Wirbel 0.87, Yachida 1.08, YuJ 0.92, Zeller 0.93. Wirbel's 0.67 in E25 was the draw of 48 lists, as concluded there.
  4. *Eligible species* (at least 20): 61, 120, 147, 143, 140. Share of genes that JieZ_2017 holds: 0.72, 0.84, 0.89, 0.92, 0.80.
- **Deviations.** (a) Check 1 needs the methods to run on E25's 48 lists, so the baselines were scored on those before checks 2 to 4 were complete for all cohorts. No new method existed. (b) The decision rule was coded and tested before the first full table.

## 2026-12-23 E26, stage 2: the baselines on eight cells  [experiment]
Five development cohorts, 200 lists per cohort and cell, nominal q = 0.10. FDR is the mean FDP over the lists, then over the cohorts; for B the highest of the six cells. **Bold:** above 0.10. Tables: `outputs/3_test/E26_level_methods/tables/development/`; figure: `figures/error_by_level_development.png`.

| Method | A, largest level | B gene | B 0.9 | B 0.7 | B 0.5 | B species | Nothing planted | Recall A | Recall B | B moderate | B strong |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BH | **0.65** | 0.08 | **0.19** | **0.67** | **0.66** | **0.81** | 0.03 | 0.484 | 0.193 | 0.118 | 0.267 |
| BY | 0.08 | 0.01 | 0.02 | **0.18** | **0.18** | **0.45** | 0.00 | 0.058 | 0.137 | 0.071 | 0.202 |
| BH inside each species | **0.36** | **0.85** | **0.93** | **1.00** | **0.99** | **0.68** | **1.00** | 0.655 | 0.379 | 0.290 | 0.468 |
| **The filter** (BH, 10% of genes) | 0.07 | 0.03 | 0.04 | 0.098 | 0.09 | 0.07 | 0.01 | 0.474 | 0.164 | 0.099 | 0.228 |
| **The tree** (TreeBH species → gene) | 0.03 | 0.06 | 0.05 | **0.145** | **0.13** | 0.03 | 0.02 | 0.371 | 0.196 | 0.120 | 0.272 |
| TreeBH, Random clusters | 0.03 | 0.05 | 0.04 | **0.12** | **0.11** | 0.03 | 0.02 | 0.335 | 0.182 | 0.107 | 0.256 |
| TreeBH, SAL | 0.03 | 0.02 | 0.02 | 0.06 | 0.06 | 0.04 | 0.03 | 0.157 | 0.148 | 0.079 | 0.218 |
| Focused BH, one per species | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.000 | 0.001 | 0.000 | 0.001 |
| Focused BH, one per SAL cluster | 0.10 | 0.03 | 0.04 | 0.09 | **0.12** | **0.35** | 0.02 | 0.002 | 0.029 | 0.014 | 0.043 |
| p-filter, gene + species | 0.03 | 0.03 | 0.03 | **0.145** | **0.13** | 0.02 | 0.02 | 0.329 | 0.184 | 0.112 | 0.257 |
| p-filter, all levels | 0.02 | 0.01 | 0.01 | 0.02 | 0.02 | 0.02 | 0.01 | 0.209 | 0.137 | 0.069 | 0.205 |

- **The strong signal changes E25's picture.** With strong modules the tree's FDR at r = 0.7 is 0.145 (SE 0.030, cohorts 0.07 to 0.25). It holds by the baselines' rule (0.10 + 2 SE) and would not pass the rule for a new method. The filter is at 0.098 there.
- **What a new method needs:** recall in B of at least 0.215 (1.10 × the tree's 0.196), recall in A of at least 0.427 (0.90 × the filter's 0.474), and at most 0.10 at r = 0.7 with strong modules.
- **Where the tree loses recall in B** (every fifth list): 57 to 85% of the planted genes are in species it does not select; 2 to 17% are missed inside selected species, most of them for whole-species and scattered signals. A species cut five times looser reaches 12 to 21% more of the planted genes and selects 0.4 to 1.5 null species per list.
- **Where the tree's error with strong modules comes from:** 0.08 of the 0.15 occurs in lists without a false species: null genes inside truly associated species. A module is one unit, so a few false genes weigh as much as the finding. The rest is chance species, which report 17 false units per list on average.
- **Where the tree loses recall in A:** in YuJ and Zeller, species with 10 to 20% of the replicated genes each have Simes p-values of 0.0015 to 0.0051, just above the cut. They would enter if Simes were 1.2 to 1.5 times less conservative. Under shuffled labels P(Simes ≤ c) is only 0.2 to 0.4 times c.
- **Shared noise.** Under shuffled labels 66 to 82% of the variance of a gene's Mann-Whitney z is shared by its species (species with 500 to 5,000 genes). Chance findings are therefore species-wide bursts, and a signal in part of a species is tested against noise that is mostly not its own.

## 2026-12-23 E26, stage 3: candidates 1 and 2  [method; written before either was scored]
Literature: `docs/references.md`, "Finding a species-wide signal and a gene that stands out from its species". Code: `methods/correction.py` (`narrow_question`, `filter_and_narrow`, `two_question_tree`), `methods/statistical_tests.py` (`factor_loadings`,
`species_shifts`, `beyond_shift`), inputs in `experiments/level_methods.py`; brute-force tests for each.

**Idea.** The tree asks one question per species: is any of its genes associated? The filter asks another: is a tenth of them? A signal in part of a species is missed by the filter, and by the tree because it is tested against noise that the whole species shares.
Both candidates ask two questions per species, a *broad* and a *narrow* one, and report the union. Its error is bounded by the sum of the errors of its parts, at every level (*derived here*: a false unit of the union is false in one of the parts, and the union reports at least as many units as each part):

$$
\mathrm{FDP}_s(L_1 \cup L_2) \le \mathrm{FDP}_s(L_1) + \mathrm{FDP}_s(L_2)
$$

So q is shared: q/3 for each of the three sources of false findings, namely false species in the broad question, false genes inside its true species, and the narrow question.

**Narrow question: does a gene go beyond the shift of its species?** Under shuffled labels the Mann-Whitney scores of a species share one dominant factor, $z_g = b_g W_i + \epsilon_g$, with $b_g$ the correlation of the gene's ranks with their first principal component in species $i$. As in Fan, Han & Gu (2012) the realised shift
$W_i$ is estimated from the scores (an $L_1$ fit, repeated on the genes within 2 residual SDs) and removed. A gene counts only for what exceeds its species' shift, in either direction:

$$
s_g = \frac{\max \left( 0, \; \left| z_g \right| - \left| b_g \hat W_i \right| \right)}{\sqrt{1 - b_g^2}}
$$

Its p-value $\tilde p_g$ is the share of larger scores under the cohort's label shuffles; genes with a Mann-Whitney p above 0.01 are left out. Then TreeBH as before (BH over the m species, R selected, level (q/3) R/m inside), except that inside a species the discoveries are counted in clusters of similar genes, so that many genes
of one block cannot pay for a false one elsewhere: report up to the largest t with $n_i t \le \alpha_i U_i(t)$, where $U_i(t)$ counts the cohort's own SAL clusters with a gene at or below t.

**Candidate 1, "Filter + narrow question".** The filter at 2q/3, then the narrow question at q/3 in the species where the filter reports nothing. One change to the filter.

**Candidate 2, "Two-question tree".** Candidate 1 with its broad part changed: the filter is replaced by the same question asked directly. Species p-value: Simes over the ranks from a tenth of the genes on,

$$
P_i = \min_{k \ge n_i / 10} \frac{n_i \, p_{(k)}}{k}
$$

The species with the r smallest $P_i$ are taken, for the largest r at which the false share expected from the shuffles, the mean of $\min(1, V/r)$, is at most q/3 (after Yekutieli & Benjamini 1999), both in species and in the clusters they report. Inside: the cluster-counted step above on the Mann-Whitney p-values, at q/3 divided by
the estimated share of null genes (Storey, $\lambda = 0.05$).

**Reasons, from stage 2.**
- *Narrow question:* 57 to 85% of the planted genes lie in species the tree does not select, and 66 to 82% of the variance of a gene's score is shared by its species. Removing the shared part divides the noise of a gene by 1.7 to 2.4.
- *Clusters inside:* half of the tree's 0.145 at r = 0.7 comes from null genes inside true species. One block is one unit there, so false genes must be paid for in units.
- *Broad question instead of the filter:* in A, YuJ and Zeller lose species whose Simes p-value lies just above the cut, while under shuffles the probability of a value below c is only 0.2 to 0.4 times c. Shuffles measure this slack; BH cannot use it.

**Constants, fixed now.** Share 10% (the filter's), $\lambda = 0.05$, screen p ≤ 0.01, no broad species above p = 0.05, 8 fits, 2 SD, loadings between 0.01 and 0.975, SAL clusters, 199 shuffles (the list's own shuffle is left out). They were chosen on the toy; no setting was tried on a list with known truth.

**Reading of "one change".** The brief allows "a published method, or one change to the tree or to the filter". Candidate 1 satisfies it. Candidate 2 is one change to candidate 1, so two steps from the filter; it is not one change on a strict reading, and it has more parts than any baseline. It is scored because no single change passed the toy (below).
If the strict reading is meant, only candidate 1 counts, and a success of candidate 2 is a proposal for a further experiment.

**Assumptions.** (a) Labels are exchangeable for null species: true here by construction, not for confounded real labels. (b) One dominant factor per species: the first component holds 67 to 77% of the rank variance. (c) A narrow signal is in a minority of the species' genes. (d) The cohort's own clusters resemble the units in which the error is counted.
(e) BH over species: independence or PRDS across species, as for the tree.
**Guarantee: *empirical*.** Known parts: BH under (e), the adjustment for a known factor, the union bound. Not proven: the estimated shift, the pooled null distribution, the cluster-counted step, the shuffle-set level when many species are associated.

**Toy (rejects, does not support).** Simulated scores on the real partitions of the five cohorts, 100 data sets each; ratios of recall in B.

| Rule | Largest FDR | to the tree | to the filter | lowest cell, tree | lowest cell, filter | A, filter |
|---|---|---|---|---|---|---|
| The tree | 0.17 | 1.00 | 1.20 | 1.00 | 0.86 | 0.86 |
| The filter | 0.14 | 0.84 | 1.00 | 0.65 | 1.00 | 1.00 |
| Candidate 1 | 0.09 | 1.04 | 1.24 | 0.97 | 0.93 | 0.93 |
| Candidate 1 with the tree as broad part | 0.13 | 1.02 | 1.21 | 0.94 | 0.81 | 0.81 |
| Candidate 2 | 0.11 | 1.14 | 1.36 | 1.00 | 1.08 | 1.12 |

- *Rejected single changes:* a shuffle-set level for the tree (1.02 to 1.03 × the tree); a looser step inside species (error 0.32); at most 0.05 false clusters per species (0.91 to 0.99); reporting whole clusters (error 0.49); an effective number of clusters (0.95 to 1.03); the published factor adjustment with normal p-values (0.49 with nothing planted).
- *Real shuffles, no planted list:* the narrow question spends 15 to 45% of its q/3 at its first step in four cohorts, 135% in JoS_2022 (9 events in 200 shuffles). Beyond 5 SD the adjusted scores have 2 to 10 times the normal tail in four cohorts, which is why shuffles set their p-values.

**Predictions.** Candidate 1: valid, 1.00 to 1.06 × the tree, fails condition 2. Candidate 2: 1.08 to 1.15 × the tree and at least 1.25 × the filter; largest FDR 0.08 to 0.11, at r = 0.7 with planted modules. Qualifying is about an even chance; the main risks are that error and a smaller gain from the narrow question than on the toy.

**Check of the scoring, not of the methods.** The null distributions come from shuffles of the unplanted abundances. In real use they would come from the data at hand, so for the 20 planted species they are an approximation. It is checked on a few lists by an exact recomputation.

## 2026-12-23 E26, stage 3: candidate 3  [method; written before it was scored]
Literature: `docs/references.md`, same section, "Genes and clusters reported together". Code: `methods/correction.py` (`p_filter_within`, `tree_reports`, `two_tree_reports`, `two_trees`), inputs in `experiments/level_methods.py`; brute-force tests for each.
It was designed after candidates 1 and 2 had been scored (table in the next entry): both are valid, and both find too little, 0.95 and 1.04 times the recall of the tree in B.

**Idea, "Two trees, shuffle level".** Keep the two questions, and answer each with a tree species → gene that runs at one level $a$. Label shuffles, not a formula, set that level. Report the union.
For the broad question the evidence $x_g$ of a gene is its Mann-Whitney p-value $p_g$; for the narrow one it is the adjusted $\tilde p_g$ of candidates 1 and 2, now with a null distribution per species, and genes with $p_g > 0.01$ are left out. At level $a$:
1. *Species:* species $i$ enters if its Simes p-value is at most $a$.
2. *Inside:* the generalised p-filter (Ramdas et al. 2019) with the genes and the cohort's SAL clusters as layers. It reports the largest set of genes for which both conditions hold, where $K_i$ genes and $U_i$ clusters are in the set, and cluster $C$ has $n_C$ of the species' $n_i$ genes and the Simes p-value $P_C$:

$$
x_g \le \frac{a}{\hat \pi_i} \cdot \frac{K_i}{n_i}, \qquad P_C \le \frac{a}{\hat \pi_i} \cdot \frac{n_C U_i}{n_i}
$$

3. *Level:* $a$ is the largest of 26 values between 0.0002 and 0.05 at which the shuffles predict a small enough share of chance findings. With $V_b(a)$ what the same tree reports under shuffle $b$, and $R(a)$ what it reports in the list,

$$
\frac{1}{B} \sum_{b=1}^{B} \min \left( 1, \; \frac{V_b(a)}{R(a)} \right) \le \frac{q}{4}
$$

Broad: $V$ and $R$ are counted in genes, in clusters and in species, and all three must hold. Narrow: the genes of the shuffles against the clusters of the list, which is stricter, and species against species.
Here $\hat \pi_i$ is the estimated share of null genes (Storey, $\lambda = 0.01$; for the narrow question 1).
So $q/2$ is spent on species that enter by chance, a quarter for each question. The other $q/2$ is left for false genes inside associated species, which the shuffles do not count.

**Reasons, from stage 2 and from candidate 2.**
- *Level from shuffles:* in A, YuJ and Zeller lose species just above the tree's cut, while under shuffles a Simes p-value below c is only 0.2 to 0.4 times as likely as c. BH cannot use this slack.
- *p-filter inside:* candidate 2 counted its discoveries in clusters only. On the scored lists this loses large blocks: species in Wirbel and YuJ whose 350 to 1,000 replicated genes fall into 2 to 12 clusters (recall 0.07 to 0.40, tree 0.25 to 0.92). The p-filter sets genes against genes and clusters against clusters,
  so a block pays for itself, and a stray single gene still has to pass as a cluster.
- *Two questions kept:* the narrow one carries the gain for scattered genes (candidate 2: 1.28 and 1.12 times the tree). A null per species, because the tails of the adjusted scores differ between species.
- *The filter's 10% rule is dropped:* it brought nothing once the level came from the shuffles.

**Constants, fixed now.** $q/4$ per question, 26 levels, 0.01 for both $\lambda$ and the screen, SAL clusters, 199 shuffles, and those of the shift adjustment above.

**Reading of "one change".** As for candidate 2: seen from the tree it changes the level, the step inside species and the number of questions. It is not one change. A success would be a proposal for a further experiment on a strict reading.

**Assumptions.** Those of candidates 1 and 2. **Guarantee: *empirical*.** Known: at a fixed level, without the null share, the p-filter controls the FDR of genes and of clusters inside a species under PRDS (Theorem 3.1b); the union bound; the shuffle estimate counts every species as null, so it is conservative for a fixed $a$.
Not proven: the choice of $a$ from the data, $\hat \pi_i$, and that false genes inside associated species stay within the remaining $q/2$ at the coarser levels. That last point is the weak one.

**Toy (rejects, does not support), and what it used.** The noise is the cohorts' own shuffled scores; signals are additive shifts. The first version flattered candidate 2 (1.17 times the tree; measured 1.04), so the shifts were redrawn from the measured effect of planting (by cohort, module cover, size and loading), and the changes of the clusters were matched too.
200 lists per cell and cohort; recall in B as a ratio to the tree:

| Method | Ratio, toy | Ratio, measured | Largest FDR, toy | Largest FDR, measured |
|---|---|---|---|---|
| The tree | 1.00 | 1.00 | 0.136 | 0.145 |
| The filter | 0.83 | 0.84 | 0.084 | 0.098 |
| Candidate 1 | 0.97 | 0.95 | 0.055 | 0.062 |
| Candidate 2 | 1.09 | 1.04 | 0.087 | 0.090 |
| **Candidate 3** | **1.13** | – | **0.089** | – |

- *Rejected on the toy* (more than 80 variants in all; reference in brackets, at the same calibration): $q/3$ per question, 1.21 at 0.126 [1.16 at 0.099]; $q/5$, 1.11 at 0.079 [1.14 at 0.099]; both levels chosen together, 1.19 at 0.115 [1.16 at 0.099]; stray genes estimated from the shuffles, 1.11 at 0.088 but 0.83 times the tree for weak whole species;
  one direction per species, and the adaptive support line, 0.003 to 0.006 less error each; the narrow question only where the broad one finds nothing, 1.03; $\lambda$ from 0.02 to 0.5, more error for at most 0.03 more recall; a test of the species' common factor instead of Simes, no gain.
- *A limit, empirical:* on the toy every design ends on the same curve, about 1.10 times the tree at an error of 0.08 and 1.16 at 0.10. At equal chance no species-level statistic beat Simes by more than 4%.

**What the development data already shaped.** No variant of candidate 3 was run on a list with known truth. But the toy was tuned to the planted lists of the five cohorts, and the diagnosis of candidate 2 used their truth, in A too. Its development scores are therefore not independent evidence; only the confirmation cohorts are.

**Predictions.** Largest FDR 0.09 to 0.10, at r = 0.7 with strong modules (the toy understates the scored methods by 0.003 to 0.014). Recall in B 1.08 to 1.13 times the tree and at least 1.3 times the filter; recall in A 0.40 to 0.50 (0.427 is needed). It qualifies with a chance of about one in four.

## 2026-12-23 E26, stage 3: results of the three candidates  [experiment]
**Decision: none of the three qualifies, so stage 4 runs without a new method.** Candidate 3 comes close: it is valid and finds 1.13 times the tree and 1.36 times the filter in B, but only 0.86 times the filter in A, where 0.90 is required.
Five development cohorts, 200 lists per cohort and cell, nominal q = 0.10; every candidate scored once, with the settings logged above. FDR is the mean over the lists, then over the cohorts; for B the highest of the six cells. **Bold:** above 0.10. Tables: `outputs/3_test/E26_level_methods/tables/development/`.

| Method | A gene | A 0.9 | A 0.7 | A 0.5 | A species | B gene | B 0.9 | B 0.7 | B 0.5 | B species | Nothing planted | Recall A | Recall B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **3: Two trees, shuffle level** | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.03 | 0.04 | 0.08 | 0.07 | 0.03 | 0.04 | 0.405 | 0.222 |
| **2: Two-question tree** | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.04 | 0.05 | 0.09 | 0.08 | 0.03 | 0.05 | 0.366 | 0.202 |
| **1: Filter + narrow question** | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.02 | 0.03 | 0.06 | 0.06 | 0.05 | 0.03 | 0.342 | 0.187 |
| The tree | 0.03 | 0.01 | 0.01 | 0.01 | 0.03 | 0.06 | 0.05 | **0.15** | **0.13** | 0.03 | 0.02 | 0.371 | 0.196 |
| The filter | 0.03 | 0.03 | 0.03 | 0.03 | 0.07 | 0.03 | 0.04 | 0.098 | 0.09 | 0.07 | 0.01 | 0.474 | 0.164 |
| BH | 0.07 | 0.08 | 0.100 | **0.11** | **0.65** | 0.08 | **0.19** | **0.67** | **0.66** | **0.81** | 0.03 | 0.484 | 0.193 |
| BY | 0.00 | 0.00 | 0.01 | 0.01 | 0.08 | 0.01 | 0.02 | **0.18** | **0.18** | **0.45** | 0.00 | 0.058 | 0.137 |
| BH inside each species | **0.21** | **0.18** | **0.23** | **0.25** | **0.36** | **0.85** | **0.93** | **1.00** | **0.99** | **0.68** | **1.00** | 0.655 | 0.379 |
| TreeBH, Random clusters | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.05 | 0.04 | **0.12** | **0.11** | 0.03 | 0.02 | 0.335 | 0.182 |
| TreeBH, SAL | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.02 | 0.02 | 0.06 | 0.06 | 0.04 | 0.03 | 0.157 | 0.148 |
| Focused BH, one per species | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.000 | 0.001 |
| Focused BH, one per SAL cluster | 0.02 | 0.02 | 0.02 | 0.02 | 0.099 | 0.03 | 0.04 | 0.09 | **0.12** | **0.35** | 0.02 | 0.002 | 0.029 |
| p-filter, gene + species | 0.02 | 0.01 | 0.01 | 0.01 | 0.03 | 0.03 | 0.03 | **0.15** | **0.13** | 0.02 | 0.02 | 0.329 | 0.184 |
| p-filter, all levels | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.01 | 0.01 | 0.02 | 0.02 | 0.02 | 0.01 | 0.209 | 0.137 |

The rule (needed: largest FDR at most 0.10, recall in B at least 1.10 times both, no single cell below 0.90 times either):

| Candidate | Largest FDR | B, to the tree | B, to the filter | Lowest cell, tree | Lowest cell, filter | Qualifies |
|---|---|---|---|---|---|---|
| 1 | 0.062 | 0.954 | 1.141 | 0.875 (module, strong) | 0.722 (A) | no |
| 2 | 0.090 | 1.035 | 1.238 | 0.844 (module, strong) | 0.773 (A) | no |
| 3 | 0.076 | 1.133 | 1.355 | 1.017 (module, strong) | **0.856 (A)** | no |

Recall per cell:

| Cell | The tree | The filter | 1 | 2 | 3 |
|---|---|---|---|---|---|
| A: real | 0.371 | 0.474 | 0.342 | 0.366 | 0.405 |
| Whole species, moderate | 0.123 | 0.133 | 0.120 | 0.143 | 0.128 |
| Module, moderate | 0.121 | 0.095 | 0.110 | 0.103 | 0.133 |
| Scattered, moderate | 0.115 | 0.071 | 0.118 | 0.147 | 0.175 |
| Whole species, strong | 0.270 | 0.288 | 0.271 | 0.288 | 0.275 |
| Module, strong | 0.281 | 0.213 | 0.246 | 0.237 | 0.286 |
| Scattered, strong | 0.264 | 0.182 | 0.255 | 0.296 | 0.333 |

- **Candidate 3 against the tree:** more recall in every cell (1.02 to 1.52 times) and in B in every cohort (1.08 to 1.30 times), with half the error at r = 0.7 (0.076 against 0.145). Most of the gain is in scattered genes, where the narrow question works.
- **Against the filter:** more recall in modules and scattered genes, slightly less in whole species (0.96), clearly less in A.
- **The miss in A is one cohort.** Recall of candidate 3 and of the filter: YuJ 0.19 and 0.60; Zeller 0.73 and 0.68; Wirbel 0.91 and 0.90; Yachida 0.19 and 0.19; JoS 0.01 and 0.00. In YuJ half of the replicated genes are in three species with Simes p-values of 0.0025 to 0.0047. At that level the shuffles predict 4 to 6% chance findings;
  candidate 3 allows 2.5% per question, and the narrow question, which holds the other quarter of q, finds nothing in YuJ. So the miss is the price of splitting q between two questions and two sources of error, not an error of the code.
- **Candidate 1** is valid but trades the filter's level for a narrow question that gains only in scattered genes. **Candidate 2** loses large blocks, because it counts clusters only (reasons of candidate 3).

**What was not done.** The bar in A is not moved, no fourth candidate is scored, and candidate 3 is not run on the confirmation cohorts: the brief lets only a qualified method go on. They therefore stay unseen for it.
**What limits these numbers.** Candidate 3 was designed on these five cohorts, with candidate 2's losses known, so its gain here may be optimistic. Its nulls are approximate for planted species: with exact ones recall changes by −0.004 on average (24 lists; largest −0.064), which would bring 1.13 to about 1.11. The FDP changes by at most 0.001. For candidates 1 and 2 at most one gene changes.
**Predictions.** Candidate 1 as predicted (valid, no gain; 0.95 against 1.00 to 1.06 predicted). Candidate 2 found less than predicted (1.035 against 1.08 to 1.15). Candidate 3: recall as predicted (upper end), error lower than predicted (0.076 against 0.09 to 0.10).
**Deviations.** (a) Candidates 2 and 3 are not "one change" on a strict reading, as logged before their scoring. (b) The table of the null check was extended by candidate 3; the earlier version is kept beside it (`*_candidates_1_2.csv`).

## 2026-12-23 E26, stage 4: freeze  [decision; written before any confirmation list was built or scored]
**Frozen: no new method goes on.** None of the three candidates met the rule in development, so by the brief the confirmation runs without one, and the outcome "No new method beats both" is fixed whatever it shows. Its question is now: **do the tree and the filter hold at all five levels in new cohorts?**

**Methods and settings, each at nominal q = 0.10 on exact Mann-Whitney p-values:**
- *the tree:* TreeBH species → gene, a species p-value by Simes, BH over the species, BH inside each selected one;
- *the filter:* BH over all genes, then only species in which it finds at least 10% of the genes;
- *BH* over all genes; *TreeBH, SAL:* species → SAL cluster → gene.

**Data.** Cells B (six) and 0 in the 11 planted cohorts: QinJ_2012, LiJ_2017, NielsenHB_2014_unique, RubelMA_2020, ZhuF_2020, QinN_2014, MetaCardis_2020_a, WallenZD_2022, BoktorJC_2023, NishiwakiH_2024, MetaCardis_2020_a_IHD; the two MetaCardis cohorts are averaged, so 10 values.
Cell A in FengQ_2015 and DuruIC_2024. 200 lists per cohort and cell (shuffles 1 to 200), units from JieZ_2017, already fitted. Each cohort is scored once.

**Checks before the scoring.** (1) The strong signal is larger than the moderate one in every kind, and no median AUROC deviation exceeds 0.13. (2) Unplanted genes: the share with p ≤ 0.01, divided by 0.01, is 0.80 to 1.20. (3) At least 20 eligible species. A cohort that fails (2) or (3) is left out before any method is scored on it; with fewer than 8 values left the run stops.

**Decision rule, unchanged.** A new method would have needed: valid in all seven cells (mean FDP at most 0.10 at five levels), recall in B at least 1.10 times the tree and the filter with an exact two-sided sign-flip p < 0.05 for both, and at least 0.90 times each of them in every cell of B. With no method frozen it is not applied.
The baselines are read by E25's rule: a method *holds* if its mean FDP over the 10 values is at most 0.10 + 2 SE in every cell and at every level.

**Which repair the report recommends** (the brief asks for one but does not say how to choose; this order is *ours*, fixed here before the data):
1. If only one of the two holds, that one.
2. If both hold or both fail: the one with the higher recall in B, if the exact two-sided sign-flip test over the 10 values gives p < 0.05. If both fail, the report says so first.
3. Otherwise neither is preferred, and the report says which is better for which kind of signal.
In every case the report gives design A next to it, and says so if A points the other way.

**Predictions.** BH fails, with a species-level FDR above 0.5. The tree has its largest error at r = 0.7 with strong modules, 0.09 to 0.16; about an even chance that it holds. The filter: 0.07 to 0.12, holds. SAL: 0.04 to 0.08, holds. Recall in B: the tree 1.1 to 1.3 times the filter. In FengQ and Duru every method finds little (at most 0.15).

**Code state** (uncommitted; base commit 04afaa0), first 12 digits of SHA-256: `level_methods.py` 642c5b7302f6, `level_errors.py` 5c0fb947f03f, `level_definitions.py` ff5157b81572, `methods/correction.py` 71e33d62ebf6, `methods/statistical_tests.py` af8695ab2f5c, `evaluation/levels.py` cdd4f686394a.

## 2026-12-23 E26, stage 4: the confirmation cohorts  [experiment]
**Verdict of the frozen rule: no new method beats both (none was frozen). And neither repair holds in new cohorts:** with strong modules the FDR at r = 0.7 is 0.206 for the tree (limit 0.150) and 0.149 for the filter (limit 0.143).
Scored once, with the frozen code (checksums as above). Tables: `outputs/3_test/E26_level_methods/tables/confirmation/`; figures: `error_by_level_confirmation.png`, `recall_by_cell_confirmation.png`.

**Checks before the scoring; all pass, so no cohort is left out.** (1) Median AUROC deviation: moderate 0.024 to 0.067, strong 0.034 to 0.109; strong above moderate in every kind and cohort. (2) Unplanted p ≤ 0.01, divided by 0.01: 0.91 to 1.09. (3) Eligible species: 46 to 140.

FDR over the 10 values, for B the highest of the six cells. **Bold:** above 0.10; *star:* above 0.10 + 2 SE, so it does not hold.

| Method | B gene | B 0.9 | B 0.7 | B 0.5 | B species | Nothing planted | Holds | Recall B |
|---|---|---|---|---|---|---|---|---|
| The tree | 0.08 | 0.08 | **0.21*** | **0.19*** | 0.04 | 0.04 | no | 0.243 |
| The filter | 0.04 | 0.06 | **0.15*** | **0.14*** | 0.095 | 0.02 | no | 0.202 |
| BH | 0.09 | **0.26*** | **0.72*** | **0.70*** | **0.78*** | 0.05 | no | 0.241 |
| TreeBH, SAL | 0.03 | 0.03 | **0.12** | **0.11** | 0.055 | 0.06 | yes | 0.202 |

- **Where the repairs fail:** only with strong modules, at r = 0.7 and 0.5. In the other cells their largest FDR is 0.130 (the tree, moderate modules; holds) and 0.095 (the filter). The filter's failure is marginal (0.149 against 0.143; 0.1406 against 0.1405).
- **Why there:** a planted module is one unit at r = 0.7, and the tree reports about 6 true units per list, so one false unit already makes 14%. Split of the error (every fifth list): the tree 0.11 from chance species and 0.10 from null genes inside associated ones; the filter 0.09 and 0.06; SAL 0.09 and 0.02.
- **It is worse than in development** for all three: the tree 0.206 against 0.145, the filter 0.149 against 0.098, SAL 0.118 against 0.061. For the tree the three largest cohorts are the highest (WallenZD_2022 and both MetaCardis, 0.275 to 0.312), closely followed by ZhuF_2020 (0.274, 171 samples); the lowest, BoktorJC_2023 and NishiwakiH_2024 (0.08), find least.

**The tree against the filter** (recall):

| Cell | The tree | The filter | Ratio | Tree higher in |
|---|---|---|---|---|
| Whole species, moderate | 0.145 | 0.159 | 0.91 | 1 of 10 |
| Module, moderate | 0.152 | 0.116 | 1.32 | 10 |
| Scattered, moderate | 0.175 | 0.110 | 1.60 | 10 |
| Whole species, strong | 0.313 | 0.335 | 0.93 | 0 |
| Module, strong | 0.321 | 0.248 | 1.30 | 10 |
| Scattered, strong | 0.354 | 0.242 | 1.46 | 10 |
| **B** | **0.243** | **0.202** | **1.21** | **10 (p = 0.002)** |

**Recommended repair, by the order fixed in the freeze:** both fail, so that is said first; then the tree, for its higher recall in B. *Design A points the other way:* in development the filter finds more (0.474 against 0.371). The tree's error with strong modules is also the larger one.

**Real signal in the two held-out cohorts says nothing here.** Every FDR is at most 0.042, but recall is at most 0.004 for all four methods. This is not a bug: with real labels in every species, E24's recalls come back (FengQ: BH 0.097, the tree 0.089; Duru: 0.139 and 0.000). Design A shuffles the species without a replicated gene, most of the signal goes with them, and BH's cut-off tightens.

**Sensitivities, not deciding** (largest FDR over cells and levels; the tree, the filter, SAL): units from QinJ_2012 0.101, 0.095, 0.060; average linkage 0.174, 0.131, 0.100; only genes the reference holds 0.162, 0.122, 0.086; strict false units 0.206, 0.149, 0.118; MetaCardis cohorts separately 0.214, 0.160, 0.126. Recall in B, moderate and strong: the tree 0.157 and 0.329, the filter 0.128 and 0.275.
So the failure depends on the units: the planted modules are JieZ_2017's units, and counted in QinJ_2012's units both repairs are at about 0.10. The definition is fixed and is not reopened; the point is reported as a finding.

**What changes.** The brief started from "the error problem is solved by existing methods; a new method is justified only by power". That no longer stands: with strong modules a new method is also justified by its error.
**Predictions.** Right: BH fails, SAL holds, the tree finds 1.1 to 1.3 times the filter, little is found in FengQ and Duru. Wrong: the errors were higher than predicted for the tree (0.206; 0.09 to 0.16), the filter (0.149 and failing; 0.07 to 0.12 and holding) and SAL (0.118; 0.04 to 0.08).
**Deviations.** (a) The design checks were first looked at for the finished cohorts while others were still being built; no method was involved. (b) The table `repairs` (test fixed in the freeze) was added to `level_summary.py` after the freeze and before the scoring. (c) MetaCardis_2020_a_IHD was built by two processes at once; each list depends only on its seed. (d) The split of the error and the check of FengQ and Duru were made after the scoring.

## 2026-12-23 E26, stage 5: report  [decision]
Report: `docs/report_signal_level_error.md`. Definitions of the three new methods: `docs/stages/3_test.md`; run commands: `README.md`. E25's report has a dated note that its conclusion on the repairs no longer stands in full. The full unit test suite passes (170 tests).
- **Answer to goal 2:** no new method beats both. Neither repair holds in new cohorts with strong modules. The tree is preferred over the filter by the order fixed in the freeze.
- **Recommended next step, for the user to decide:** a new experiment that tests candidate 3 unchanged on the 11 planted confirmation cohorts, with its rule fixed first. They are unseen for it. Its error may well exceed 0.10 there: 0.076 times the growth seen in the other methods (1.4 to 1.9) is 0.11 to 0.15.
- **Until then** candidate 3 must not be scored on these cohorts, not even for a look.

## 2026-12-23 E27: one combined comparison of BH, BH + 10% filter, TreeBH and TreeBH + SAL  [exploratory; spec approved 2026-12-23]
- **Question (user):** how do the four methods compare in error, power and redundancy, on the same data and at the same discovery levels? Results so far are spread over E22 to E26 with different methods, cohorts and levels.
- **Status:** descriptive. All cohorts were seen before, so there is no win/lose rule. Tables and figures show the actual value of each method, never a ratio to a baseline.
- **Methods:** as in E26, exact Mann-Whitney, nominal $q = 0.10$; also $q$ = 0.01, 0.025, 0.05, 0.20, 0.30, 0.50 to compare them at equal error.
- **Three scenarios, never averaged:**
  - *A, planted signal* (15 cohorts): the six planted cells of E26 and nothing planted, 999 shuffles each. Error and power are counted.
  - *B, real against shuffled labels* (17 cohorts). *Joint test (main):* every gene is tested with the real labels and, as a null copy, with shuffled ones; the method runs once on both. $RP$ and $SP$ are the reported units among real genes and copies. *Separate runs:* as published for RSP (Shtossel et al. 2024).
    Measures: $SP / RP$, $\mathrm{RSP}(\beta) = (\beta RP - SP) / (\beta RP + SP)$, and $RP - SP$, the estimated number of true discoveries. Averages over the 999 shuffles are taken before dividing.
  - *C, leave one cohort out* (7 cohorts, E24's true list): power is the share of the replicated genes found. Every other reported gene counts as *unconfirmed*, also inside a species with replicated genes (user).
- **Levels.** A method returns genes; a unit is reported if it holds a reported gene, true if it holds a true one, false if reported and not true. Gene; **block** (10 neighbouring positions on the genome); **domain** (Pfam, inside a species); species. A gene without a position or domain is its own unit.
  - *Why these (user):* they must come from outside. Correlation clusters judge SAL by its own idea, and a map trusted enough to score with should be the discovery itself. Blocks and domains use no abundances and no labels, and no method sees them.
  - *Positions* come from the locus tags in HUMAnN's pangenome files (ChocoPhlAn v201901_v31). This corrects E25, stage 2 ("gene coordinates are not in our data"): the order of the genes on the genome is available; strand and distances are not.
  - *Side check, full table only:* correlation clusters of JieZ_2017 at r = 0.7 (average linkage; complete, as in E26) and SAL's own clusters.
- **Redundancy:** mean absolute Spearman correlation and nearest neighbour over the Top-K (20 genes, 20 blocks, 5 species; curves for K = 10 to 1,000); genes per unit.
- **Change to the cohorts (user):** MetaCardis_2020_a_IHD is dropped, so that every cohort is one independent value.
- **Looks before this entry** (planning, labels unused unless said):
  - Two maps of correlation clusters from separate halves of the cohorts agree with an adjusted Rand index of 0.43 to 0.71 (average linkage) and 0.17 to 0.27 (complete linkage; 15 to 24 random species, two tested cohorts). Complete linkage, used in E25 and E26, therefore gives borders that mostly do not come back.
  - Similarity of two genes against their distance on the genome: the share with $r \ge 0.7$ falls from 0.61 to 0.78 for neighbours to 0.44 to 0.60 at 20 positions and is flat after that (3 cohorts). Hence windows of 10; windows of 20 are the sensitivity.
  - Coverage: a position for 85 to 88% of the genes, a Pfam domain for 67 to 69%.
  - *Scores were seen:* the four methods in blocks on 5 planted lists per cell in JoS_2022, WirbelJ_2018 and ZellerG_2014 (mean power 0.21 BH, 0.17 filter, 0.20 TreeBH, 0.17 SAL; largest FDR 0.09 for BH, at most 0.02 for the others), and the joint test at gene, cluster and species level in 3 cohorts.
- **Checks:** scores on the first 200 shuffles equal E26's rows; scenario C equals E24's at gene level; the estimates of B are compared with the count on planted data, and an estimate that misses the number of true discoveries by more than 25% there is marked "not reliable" for real labels.
- **Prediction:** blocks and domains order the methods as genes do. BH keeps its error near 10% for genes, blocks and domains and fails for species. SAL has the lowest error but finds fewer true blocks than TreeBH, except for scattered signals.
- **Saved for later changes:** all p-values, planted data sets, every gene list at every $q$, and one row of scores per data set (`experiments/full_comparison_data.py`, `experiments/full_comparison.py`).
- **Deviation from the plan, before the run:** the new planted data sets are built in a new module, not in `level_methods.py`, whose checksum is part of E26's freeze. The new builder gives E26's saved data set exactly (one shuffle, all six cells, JoS_2022).
- **Pilot (JoS_2022, 37 data sets per cell; no conclusions drawn):** R, V and gene recall equal E26 (9,176 values, largest difference $10^{-16}$), scenario C equals E24 ($10^{-16}$), BH's Top-20 redundancy equals E22 ($3 \times 10^{-8}$, single precision), and lists made again equal the saved ones.
  Changed after the pilot: the unit counts are computed faster (all pilot counts identical); figures show the chance level for power, not for FDR. The definitions did not change.
  Small pilots of ZellerG_2014 (planted) and FengQ_2015 (real labels only) passed the same checks; E22 does not cover these two. They showed that a cohort in which a method reports nothing left the averages at some $q$ only. Each power-against-error curve now uses the same cohorts at every $q$, from $q = 0.05$ on in B and C.

## 2026-12-24 E27: results  [exploratory]
All 17 cohorts are complete (999 shuffles). Tables: `outputs/3_test/E27_full_comparison/tables/`; report: `docs/report_full_comparison.md`. Values at $q = 0.10$. A: mean of 15 cohorts and six cells. B: median of 17 cohorts, joint test. C: mean of 7 cohorts (unconfirmed share: 6, because TreeBH and SAL report nothing in DuruIC_2024).

| Level | Method | A: FDR | A: highest cell | A: power | B: $SP / RP$ | B: $RP - SP$ | C: unconfirmed | C: power |
|---|---|---|---|---|---|---|---|---|
| Gene | BH | 0.07 | 0.08 | 0.23 | 0.05 | 26,468 | 0.95 | 0.44 |
| Gene | BH + 10% filter | 0.03 | 0.03 | 0.19 | 0.03 | 22,591 | 0.94 | 0.44 |
| Gene | TreeBH | 0.04 | 0.07 | 0.23 | 0.02 | 13,525 | 0.91 | 0.40 |
| Gene | TreeBH + SAL | 0.02 | 0.02 | 0.19 | 0.00 | 4,659 | 0.71 | 0.19 |
| Block | BH | 0.09 | **0.13*** | 0.27 | 0.07 | 15,334 | 0.94 | 0.45 |
| Block | BH + 10% filter | 0.03 | 0.04 | 0.22 | 0.03 | 12,540 | 0.92 | 0.44 |
| Block | TreeBH | 0.03 | 0.05 | 0.26 | 0.02 | 5,303 | 0.89 | 0.40 |
| Block | TreeBH + SAL | 0.01 | 0.02 | 0.22 | 0.01 | 1,243 | 0.72 | 0.15 |
| Species | BH | 0.56 | **0.79*** | 0.47 | 0.63 | 42 | 0.88 | 0.50 |
| Species | BH + 10% filter | 0.04 | 0.09 | 0.15 | 0.06 | 19 | 0.67 | 0.33 |
| Species | TreeBH | 0.03 | 0.03 | 0.31 | 0.02 | 15 | 0.69 | 0.24 |
| Species | TreeBH + SAL | 0.05 | 0.05 | 0.29 | 0.03 | 11 | 0.83 | 0.15 |

*Star:* above 0.10 + 2 SE. Domains follow the genes (summary table).

- **Equal error (A).** Power at a counted FDR of 0.05: genes 0.214 BH, 0.208 filter, 0.238 TreeBH, 0.216 SAL; blocks 0.248, 0.231, 0.276, 0.252. The gap between SAL and TreeBH shrinks (genes 0.044 to 0.022) but does not close: TreeBH is higher in 15 of 15 cohorts at both levels. By signal type, SAL is higher only for scattered genes (genes 0.257 against 0.231; modules 0.180 against 0.238). These values are interpolated between the seven $q$ and were computed after the results were seen.
- **Redundancy.** No method gives a less redundant list: mean $\lvert \rho \rvert$ of the Top-20 genes 0.62 to 0.63, nearest neighbour 0.85 to 0.86 (14 cohorts; shuffled labels 0.26 and 0.60); 2.1 to 2.3 genes per block. The Top-K barely differ because all methods rank by the same p-values.
- **B against A.** On planted data the joint test gives the number of true discoveries within 25% for every method and level; BH at species level is the furthest off (7.2 against 8.6). Separate runs, the published form, give 33.9 against 9.5 there: *not reliable*. For real labels the unit counts of B order the methods by list length, with BH first, unlike A.
- **C.** SAL has the lowest unconfirmed share for genes, blocks and domains, but not for species, and about half of TreeBH's power. The share varies much between cohorts (SAL, genes: 0.30 to 0.98). At species level only BH is above random lists of the same length in power.
- **Almost no signal:** in BoktorJC_2023 and LiJ_2017, $SP \ge RP$ for nearly every method, so the *mean* of $SP / RP$ over cohorts is meaningless; medians are used. The sign-flip rows for `B, error` in `sign_flips.csv` compare such means and should not be read. SAL also finds nothing in the joint test in YuJ_2015 and ZellerG_2014, where the other methods estimate 3,397 to 33,737 true genes.
- **Side check, correlation clusters** (average linkage, strong modules): FDR 0.68 BH, 0.11 filter, 0.15 TreeBH, 0.08 SAL. The failure of TreeBH in E26 therefore appears only in correlation clusters, not in blocks (0.04) or domains.

**Prediction.** Right: blocks and domains order the methods nearly as genes do; BH fails for species; SAL has the lowest error (genes, blocks, domains) and finds fewer true blocks except for scattered signals. Wrong in part: BH also exceeds 0.10 for blocks with a whole-species signal (0.106 moderate, 0.127 strong), and at species level SAL's error is above TreeBH's (0.045 against 0.032).
**Checks.** All 17 cohorts: E26 (49,600 values per planted cohort) and E24 agree to $10^{-16}$, E22 to $3 \times 10^{-8}$; nothing planted gives $V = R$ and $RP = SP$ on average (largest $\lvert t \rvert$ 1.7); lists made again equal the saved ones. Full unit suite: 186 tests pass.
**Deviations.** The check script looked for E26's confirmation scores under the wrong file name and stopped the job before the summary; the file name was fixed and the remaining checks and the summary were run afterwards. No score was affected. Two figures got new axes or titles.

## 2026-12-27 E27: joint test removed  [decision; user]
Scenario B now uses separate runs only, as published for RSP (Shtossel et al. 2024): the method runs on the real labels ($RP$), then on each shuffle alone ($SP$). The joint test is removed from code, tests, tables, figures and report. The E27 entries above stay as written; their B columns (joint test) are superseded by the values below.
- **Reason (user):** real and shuffled p-values in one list are dependent by structure, because they come from the same abundances. *Our position:* the joint test was an estimate checked on planted data, without a proof.
- **Values at $q = 0.10$** (median over cohorts, $RP - SP$; BH, filter, TreeBH, SAL): genes 71,128, 59,218, 30,574, 12,601; blocks 33,669, 28,722, 14,981, 4,131; species 148 (*not reliable*), 41, 26, 33.
- **Consequence:** $SP / RP$ is no longer called an estimated error. On planted data it is far below the counted error (total false / total reported): BH genes 0.013 against 0.108, BH species 0.016 against 0.723, TreeBH genes 0.006 against 0.037. RSP(0.10) is at least 0.92 for every method and level, so it does not separate the methods. $RP - SP$ stays within 25% of the count for all methods at the four main levels, except BH species (34 against 10).
- **So** the error is judged by scenario A alone, with C as support. That BH fails for species rests on A.
- **Unchanged:** A, C and redundancy, and the values of the separate runs (compared with the tables from before). The exploratory sign-flip tests of $SP / RP$ are dropped.
- **Kept on disk, no longer read:** the saved lists and counts of the joint test (`*_with_copies*`).

## 2026-12-27 E27: no "not reliable" marks  [decision; user]
Figures and tables show the values only; the reader interprets them. The 25% rule and its marks ("not reliable" in figure 3, "?" in the summary table) are removed, and the third row of figure 3 is now labelled $RP - SP$, not "estimated true discoveries". No value changed. The comparison with planted data stays in `estimate_check.csv` and in the report.

## 2026-12-27 E27: random level removed from figure 2  [decision; user]
The line for random gene lists is no longer drawn in the power row of figure 2 (planted signal). At species level it is high by construction, because one true gene is enough to find a species and random genes spread over nearly all species, so it is not a useful reference for lists that concentrate on few species. The FDR next to it shows what a long, unselective list costs. No value changed; the random level stays in the full table and in figure 4.

## 2026-12-27 E27: random level removed from figure 4  [decision; user]
For the same reason as in figure 2, the line for random gene lists is no longer drawn in figure 4 (leave one cohort out), and the sentence based on it is removed from the report. This supersedes "and in figure 4" in the entry above. No value changed; the random level stays in the full table.

## 2026-12-27 E27: scenario C only for colorectal cancer  [decision; user]
Scenario C now uses the five colorectal cancer cohorts. JoS_2022 and DuruIC_2024 (Parkinson) are removed from figures 4, 5 and 7, the tables and the report.
- **Reason (user):** the Parkinson part was unsuccessful for reasons outside the methods, and the scenario should cover one phenotype.
- **Decided after seeing the results,** so the removed values stay on record (gene power; BH, filter, TreeBH, SAL): JoS_2022 0.008, 0.005, 0.005, 0.004; DuruIC_2024 0.139, 0.114, 0, 0. JoS_2022 is low for every method. In DuruIC_2024 the methods differ: TreeBH and SAL report nothing, BH finds 655 replicated genes.
- **New means** (power / unconfirmed; BH, filter, TreeBH, SAL): genes 0.59 / 0.94, 0.59 / 0.92, 0.56 / 0.90, 0.26 / 0.66; species 0.59 / 0.87, 0.41 / 0.65, 0.33 / 0.65, 0.20 / 0.80. The order of the methods for genes is as before.
- **Consequence:** with 5 cohorts the smallest possible two-sided sign-flip p-value is 0.0625.
- **Unchanged:** A and B, which keep the Parkinson cohorts. The saved scores of the two cohorts stay on disk.

## 2026-12-27 E27: scenario C removed from figure 5  [decision; user]
Figure 5 (power against error over $q$) no longer shows scenario C. The unconfirmed share does not have to grow with $q$, and with 5 cohorts one of them can bend the whole line (SAL's hook comes from lists of 1 and 10 genes in ZellerG_2014 and YuJ_2015 at $q = 0.05$). Scenario C at $q = 0.10$ stays in figures 4 and 7, and its values for every $q$ in `full.csv.gz`.

## 2026-12-27 E27: figure 7 removed  [decision; user]
Figure 7 (TreeBH and TreeBH + SAL side by side, per cohort; versions for blocks and genes) and its code are removed. It showed values that are also in figures 2, 3, 4 and 6 and in the tables, so no result is lost. Scenario C is now drawn in figure 4 only.

## 2026-12-27 E27: correction on DuruIC_2024
Two entries above ("E27: results" and "scenario C only for colorectal cancer") say that TreeBH reports nothing in DuruIC_2024. That is wrong. With the real labels at $q = 0.10$ TreeBH reports 1,491 genes of one species. None of them is tested by at least two of the other Parkinson cohorts, so scenario C could not confirm any of them and counted the list as empty. TreeBH + SAL does report nothing. No value changes: the power of both is 0 and the unconfirmed share undefined. The report is corrected.

## 2026-12-27 E27: new names for two levels  [decision; user]
"Block" is now called *genomic window* and "domain" *protein domain* in the figures, the report and the stage doc. Code, tables and the entries above keep `block` and `domain`. The definitions and values are unchanged.

## 2026-12-27 E27: figures show only genes and species  [decision; user]
Genomic windows (`block`) and protein domains (`domain`) are removed from all figures, because they follow the gene level. One difference stays in the tables and the report: with whole-species signals the FDR of BH is above 0.10 for windows (0.106 moderate, 0.127 strong) but not for genes (0.075, 0.084). The definitions, tables and values are unchanged.

## 2026-12-27 E27: scenario A uses the same 15 cohorts everywhere  [decision; user]
FengQ_2015 and DuruIC_2024 never got planted data (in E26 they were kept for real labels), but they were still counted under "nothing planted" (17 cohorts). They are now left out there too, so every part of scenario A has the same 15 cohorts.
- **Effect:** only the values for "nothing planted" change. Median error at $q = 0.10$, 17 → 15 cohorts: BH 0.031 → 0.033, filter 0.014 → 0.014, TreeBH 0.023 → 0.028, SAL 0.030 → 0.045.
- **Unchanged:** scenario B keeps 17 cohorts, scenario C its 5, which include FengQ_2015.

## 2026-12-27 E27: power and FDR of the K best (figures 2 and 4)  [exploratory; user's request]
**Why.** Lists differ in length, so power and FDR of whole lists mix the quality of a ranking with the number of discoveries. Figures 2 and 4 get a second version for the K best units of every list, in the same form. My first objection (data sets with short lists would have to be dropped) does not hold: a list with fewer than K units counts as a whole.
**Definition.** `docs/stages/3_test.md`, "The K best of every list". K = 1,000 genes and 10 species: the largest round numbers that every method reaches in all five colorectal cancer cohorts, fixed before the values of all cohorts were seen (but after looks at a few cohorts). All K from 1 to 100,000 are saved.
**Checks.** At the largest K, error and power equal the saved values of the whole lists in all 95 cohort-cell pairs (difference below 1e-15), except QinN_2014 with strong whole-species signal, where one list of BH and one of the filter exceed 100,000 genes (difference 1e-5). 186 unit tests pass.
**Planted signal, medians over 15 cohorts (moderate / strong).**

| | BH | BH + 10% filter | TreeBH | TreeBH + SAL |
|---|---|---|---|---|
| Gene FDR@1,000, module | 0.035 / 0.022 | 0.012 / 0.009 | 0.023 / 0.015 | 0.015 / 0.006 |
| Gene FDR@1,000, scattered | 0.038 / 0.019 | 0.015 / 0.010 | 0.032 / 0.017 | 0.015 / 0.007 |
| Gene power@1,000, module | 0.081 / 0.142 | 0.068 / 0.120 | 0.087 / 0.146 | 0.053 / 0.126 |
| Gene power@1,000, scattered | 0.094 / 0.147 | 0.069 / 0.116 | 0.103 / 0.149 | 0.101 / 0.147 |
| Species FDR@10, whole species | 0.403 / 0.224 | 0.058 / 0.052 | 0.030 / 0.024 | 0.035 / 0.033 |
| Species FDR@10, module | 0.332 / 0.306 | 0.021 / 0.027 | 0.030 / 0.027 | 0.037 / 0.035 |
| Species FDR@10, scattered | 0.211 / 0.083 | 0.020 / 0.031 | 0.024 / 0.017 | 0.030 / 0.020 |

With whole-species signal, gene power@1,000 is about 0.02 for every method, which is its ceiling K / T.
**Leave one cohort out (all lists have exactly K units), medians over 5 cohorts, unconfirmed share:** genes 0.864, 0.868, 0.868, 0.477; species 0.60, 0.50, 0.80, 0.90 (BH, filter, TreeBH, TreeBH + SAL). The gene advantage of SAL comes from YuJ_2015 (0.477 against 0.868 for TreeBH) and ZellerG_2014 (0.342 against 0.697); the other three cohorts differ by at most 0.02.
**Reading.** (1) BH's species error is not only a matter of long lists: among its ten best species the FDR is still above 0.10 in five of six planted scenarios. (2) Lists of planted data are often shorter than K (module, moderate: 523 genes for TreeBH, 328 for SAL), so there the lengths are not equal and the lower power of SAL still reflects its shorter lists. (3) SAL's replicated genes are concentrated in few species: best for genes, worst for species.
**Not made.** Figure 3: with real labels every method reports exactly K. Figure 5 compares at equal error. Figure 6 already uses the K best.

## 2026-12-28 E27: new figure 4, one panel per cohort  [decision; user]
Figure 4 now shows, for each of the five colorectal cancer cohorts, the power and the unconfirmed share among the k best genes, up to the shortest list (always TreeBH + SAL). It replaces both earlier versions (whole lists; K = 1,000 genes and 10 species). Reason: averages over five very different cohorts hide the signal, and lists of different length are not comparable. Species are no longer drawn; all values for species and whole lists stay in `tables/cohorts_C.csv` and `tables/cohorts_at_k.csv.gz`.
**New step 8** (`--step curves`): exact counts at about 200 values of k. They equal the saved counts of step 7 wherever both have the same k.
**Replicated genes at the shortest list (power / unconfirmed share).**

| Cohort | k | BH | BH + 10% filter | TreeBH | TreeBH + SAL |
|---|---|---|---|---|---|
| WirbelJ_2018 | 47,538 | 0.77 / 0.95 | 0.81 / 0.95 | 0.86 / 0.95 | 0.55 / 0.97 |
| YachidaS_2019 | 1,976 | 0.16 / 0.42 | 0.16 / 0.41 | 0.16 / 0.40 | 0.19 / 0.30 |
| YuJ_2015 | 2,586 | 0.10 / 0.82 | 0.10 / 0.82 | 0.10 / 0.82 | 0.16 / 0.70 |
| ZellerG_2014 | 1,262 | 0.15 / 0.74 | 0.16 / 0.71 | 0.16 / 0.71 | 0.32 / 0.43 |
| FengQ_2015 | 11,653 | 0.004 / 1.00 | 0.004 / 1.00 | 0.004 / 1.00 | 0.09 / 0.90 |

**Read with care.** The end point is set by TreeBH + SAL itself, and the figure does not show that the other methods find more genes later (whole lists: TreeBH 0.09 to 0.95, TreeBH + SAL 0.09 to 0.55). For species at equal length, TreeBH + SAL is lowest or tied for lowest in all five cohorts.

## 2026-12-28 E27: new figure 2, power against true discovery rate  [decision; user]
Figure 2 is now one row of three panels (planted scenario: whole species, module, scattered genes), genes only, at q = 0.10: x = 1 − FDR, y = power, one dot per cohort (15; mean of moderate and strong), median, and the ellipse that holds the central half of a fitted normal. It replaces the four earlier versions (moderate and strong, whole lists and K best). No longer drawn, but kept in `tables/cohorts_A.csv.gz` and `tables/cohorts_at_k.csv.gz`: species, "nothing planted", false genes inside the true species, the K best.
**Medians, 1 − FDR / power.**

| Planted scenario | BH | BH + 10% filter | TreeBH | TreeBH + SAL |
|---|---|---|---|---|
| Whole species | 0.918 / 0.24 | 0.968 / 0.24 | 0.987 / 0.22 | 0.995 / 0.16 |
| Module | 0.931 / 0.21 | 0.976 / 0.18 | 0.963 / 0.23 | 0.984 / 0.15 |
| Scattered genes | 0.926 / 0.21 | 0.975 / 0.16 | 0.942 / 0.23 | 0.974 / 0.23 |

**Note.** The ellipse was dropped for E12-type figures because a fitted normal at 95% reaches past the data; here it holds only 50% and the dots are drawn. Overlap of ellipses is not a test: the cohorts are paired.

## 2026-12-29 From a tree to overlapping groups: MetaCyc pathways as parents  [exploratory]
**Why (user).** TreeBH + SAL needs a tree, species → cluster → gene. Groups such as pathways overlap, so the hierarchy is a DAG. Ideas to look at: DAGGER, and Focused BH as a filter at one level. No labels were used below, unless said.
**Coverage of our tested genes** (HUMAnN 3.9 files, pathway file without subreactions). A reaction for 13 to 15% and a pathway for 7 to 10% of the genes (17 cohorts: 27,858 to 82,738 genes in 821 to 897 pathways); KO 7 to 8%; GO biological process 27 to 28% (3 cohorts each). In JoS_2022 a gene with a pathway is in 4 of them (median; 79% in more than one), and a pathway has 196 genes from 69 species (medians). (Species, pathway) units have 3 genes in the median, too few to test.
**Overlap and truth.** If 5, 10 or 20 whole pathways of JoS_2022 carry a signal, 156, 265 or 411 of its 870 pathways hold a true gene. E27's planted data cannot be reused: its signal sits in species, and 510 to 723 pathways would hold a true gene.
**Toy:** pathways and overlap of JoS_2022, synthetic independent normal p-values (shift 3), 20 pathways with a signal in all, 10% or 5 of their genes, no clusters, 60 runs, q = 0.10 (largest SE of the FDP 0.021).

| Method | Gene power | Gene FDP | Pathways reported (whole pathway) |
|---|---|---|---|
| BH | 0.68 / 0.36 / 0.11 | 0.08 / 0.10 / 0.10 | |
| DAGGER | 0.66 / 0.22 / 0.03 | 0.01 / 0.02 / 0.05 | 337 |
| TreeBH, genes copied under each pathway | 0.83 / 0.50 / 0.22 | 0.04 / 0.09 / **0.20** | 412 |
| Focused BH on pathways, then BH inside | 0.66 / 0.32 / 0.12 | 0.01 / 0.03 / 0.08 | 148 |

**Reading.** DAGGER tests a gene only if *all* its pathways are selected, so one unrelated pathway blocks it. Copying the genes removes this, but a false gene gets one chance per pathway and the pooled gene list has no guarantee. Focused BH with fixed groups of overlapping pathways reports one pathway per group; that lowers the number of chances. The toy has independent p-values: it can reject an idea, not validate it.
**SAL inside every pathway** (JoS_2022, across species): 15 CPU seconds, 137,378 clusters, 2.4 genes per cluster (SAL inside species: 4.0); 15% of the clusters with at least two genes span several species.
**Leave one cohort out:** 345 to 1,724 of E24's replicated genes have a pathway (labels used; list sizes only).

## 2026-12-29 E28: pathways as overlapping parents: Focused BH + TreeBH + SAL against six baselines  [exploratory; spec approved 2026-12-29]
- **Question (user):** can the method be generalized to overlapping groups with few changes, and how does it compare with the baselines in error, power and redundancy?
- **Status:** descriptive, no win/lose rule, as E27. All cohorts were seen before.
- **What changes against E27:** the hierarchy. Pathways → clusters → genes replaces species → clusters → genes. **Fixed:** cohorts, exact Mann-Whitney p-values, the 999 shuffles, nominal $q = 0.10$ (and 0.01 to 0.50), strengths of the planted signal.
- **Family (user):** only genes with a MetaCyc pathway, for every method, BH included.
- **Method** (definitions: `docs/stages/3_test.md`, E28). Every gene is copied under each of its pathways, which makes the DAG a tree of copies; a gene is reported if one of its copies is kept.
  1. SAL (r = 0.7) inside each pathway, across species (user); Simes p-value per cluster, then per pathway from its clusters.
  2. Focused BH over the pathways (user), one per group of overlapping pathways. Groups: average linkage on 1 − Jaccard index of the tested genes, cut at 0.5; fixed before any label is read.
  3. BH over the clusters of a kept pathway and over the genes of a kept cluster, at the levels of TreeBH.
- **Seven methods:** BH; BH + 10% filter (pathways in which BH reports at least 10% of the genes); TreeBH and TreeBH + SAL on the copies; Focused BH and Focused BH + SAL; DAGGER (pathway → gene, baseline only: user).
- **Guarantees.** *Known:* the FDR of the kept pathways (Katsevich et al. 2023, Theorem 1: monotone filter, Simes p-values of PRDS genes). *Not covered as stated:* Simes over cluster p-values, and the pooled gene list. Scenario A judges both.
- **Scenarios:** A, planted signal (15 cohorts): 10 pathways of 10 different groups, 50 to 2,000 genes each, with a SAL cluster of at least 10; whole pathway, one cluster, or as many scattered genes; moderate and strong; and nothing planted. B, real against shuffled labels, separate runs (17 cohorts). C, leave one cohort out (5 colorectal cancer cohorts), with E24's rule applied to the pathway genes only.
- **Levels:** gene; pathway; pathway group. A pathway is true if it holds a true gene (user), which is the hypothesis its Simes p-value tests.
- **Choices (ours, shown to the user with the plan):**
  - A method that selects pathways is scored on the pathways it keeps, BH on all pathways with a reported gene. The second rule for every method is in the tables.
  - A whole pathway is planted species by species, all in one direction, because the implantation exchanges samples in which the genes occur together. Scattered genes alternate in direction.
  - Optional reactions of a pathway count; no smallest pathway size.
- **Redundancy:** reported pathways per reported group.
- **Prediction.** (1) Genes: BH and TreeBH come close to 0.10 or above it for one cluster and scattered genes; both Focused BH methods and DAGGER stay below. (2) Power: TreeBH highest, DAGGER lowest, Focused BH near BH. (3) Pathways: BH far above 0.10; the selecting methods below. (4) SAL costs power when one cluster carries the signal and gains for scattered genes, as in E27.
- **Checks before any score:** E27's saved TreeBH and TreeBH + SAL lists come back exactly when species are the parents; limiting cases and brute force in the unit tests; with nothing planted, every reported unit is false.
- **Scale:** pilot JoS_2022, 37 data sets per cell; then 999 per cell if that takes at most a night on 48 cores.

## 2026-12-30 E27, figure 2: FDR instead of 1 − FDR  [decision; user]
Figure 2 of E27 now has the counted FDR on the x axis, linear like the power; up and to the left is better. Same data, same medians (1 minus the values in the entry of 2026-12-28). The two planted-signal figures of E28 have the same form.

## 2026-12-30 E28: results  [exploratory; descriptive]
**Question.** Can TreeBH + SAL be generalized to groups that overlap, and what do Focused BH, SAL and DAGGER each add?
**Ran.** The approved spec: 17 cohorts, 999 data sets per cell, 48 cores, 8 h 19 min. `outputs/3_test/E28_pathway_comparison/`; report: `docs/report_pathway_comparison.md`. $q = 0.10$. A: means over 15 cohorts and six planted signals; B: medians over 17 cohorts; C: means over 5 cohorts.

| Method | A: gene FDR (highest) | A: gene power | A: pathway FDR (highest) | A: group power | B: pathways / groups reported | C: gene power | C: unconfirmed |
|---|---|---|---|---|---|---|---|
| BH | 0.07 (0.08) | 0.29 | 0.17 (0.43) | 0.64 | 752 / 333 | 0.59 | 0.89 |
| BH + 10% filter | 0.02 (0.03) | 0.12 | 0.02 (0.03) | 0.15 | 468 / 221 | 0.45 | 0.83 |
| TreeBH | 0.06 (0.10) | 0.32 | 0.05 (0.05) | 0.60 | 690 / 314 | 0.56 | 0.88 |
| TreeBH + SAL | 0.06 (0.11) | 0.31 | 0.05 (0.06) | 0.60 | 703 / 313 | 0.51 | 0.86 |
| Focused BH | 0.03 (0.05) | 0.28 | 0.02 (0.03) | 0.58 | 262 / 262 | 0.36 | 0.80 |
| Focused BH + SAL | 0.03 (0.05) | 0.27 | 0.03 (0.03) | 0.58 | 260 / 260 | 0.25 | 0.78 |
| DAGGER | 0.02 (0.03) | 0.27 | 0.00 (0.00) | 0.53 | 243 / 106 | 0.04 | 0.84 (3 cohorts) |

**Answer** (*empirical*)
1. **The generalization works.** With copies of the genes, every selecting method keeps the pathway FDR at or below 0.06. The gene FDR of TreeBH + SAL is 0.11 for moderate scattered genes, above 0.10 + 2 SE: copies give a gene several chances, as feared in the spec.
2. **Focused BH shortens the pathway list, it does not find genes better.** It reports one pathway per group with nearly the group power of TreeBH (0.58 against 0.60). For genes it is a stricter TreeBH: less FDR and less power in 15 of 15 cohorts, and the same power at a counted FDR of 0.05 (0.307 against 0.309).
3. **SAL costs power** (15 of 15 cohorts, with and without Focused BH) without lowering the gene FDR. At a counted FDR of 0.05, one cluster: 0.23 against 0.26; scattered genes: 0.28 against 0.27. Same pattern as E27.
4. **DAGGER fails on real labels.** Good with planted signal, but no gene in YuJ_2015 and ZellerG_2014.

**Predictions.** (1) Partly wrong: TreeBH reaches 0.10 only for scattered genes, not for one cluster (0.05 to 0.06), and BH stays at 0.05 to 0.06 for both. Focused BH and DAGGER stay below, as predicted. (2) Right, except that the 10% filter, not DAGGER, has the lowest power. (3) Right only for whole pathways (BH 0.35 and 0.43); for the other signals BH has 0.04 to 0.07. (4) Right.
**Why genes are lost on real labels** (exploratory, `tables/lost_replicated_genes.csv`, 5 cohorts). Focused BH misses 1,244 replicated genes that TreeBH finds: 1,070 (86%) are in a kept pathway but fail its stricter level $q R / m$, because $R$ is 198 to 327 instead of 551 to 763; 135 (11%) are only in a pathway that a similar one replaced; 39 have no pathway in a kept group. DAGGER selects 0 to 243 pathways where TreeBH selects 551 to 763, because its cutoff for a pathway is about 0.001 (one budget for all pathways and genes). Blocking comes on top: of the replicated genes with a selected pathway, 41% (WirbelJ_2018), 65% (YachidaS_2019) and 44% (FengQ_2015) have all of them selected.
**What this does not show.** (a) On real labels TreeBH selects 690 of about 880 pathways (median): one associated gene makes a pathway non-null, so "selected" says little about the pathway. (b) Only 7 to 10% of the tested genes have a pathway. (c) C covers five colorectal cancer cohorts; more than half of the pathways hold a replicated gene, so it is read for genes only. (d) Planted clusters hold rarer genes, so "one cluster" has a weaker effect at the same planned strength. (e) All cohorts had been used before.
**Checks.** With nothing planted every reported unit is false, and the FDR is 0.01 to 0.04. The pilot's data sets come back identically. E27's lists come back exactly with species as parents (438 lists).
**Deviations.** The check "DAGGER without edges gives BH" cannot be written for a two-layer function; brute force and a comparison with the authors' code replace it. Replicated genes: 720 in WirbelJ_2018, against 425 of E24's list, because BY now runs over the pathway genes only. Added after the results: power at equal FDR, and the table of lost genes.
**Recommendation.** Drop SAL and DAGGER for overlapping groups. Use Focused BH when the pathway list is the result, and TreeBH when the genes are. Next step not chosen; the first candidate is a stricter pathway hypothesis, see (a).

## 2026-12-30 Fault in the five Parkinson cohorts (ASAP-MAC)  [data; user decision]
**Finding.** In JoS_2022, WallenZD_2022, BoktorJC_2023, NishiwakiH_2024 and DuruIC_2024, the species present in the gene table of a sample are those of *another* sample for 82 to 96% of the samples: 0.94 to 0.98 of them are present in that other sample's MetaPhlAn profile, 0.48 to 0.68 in its own. Abundance and depth follow the sample itself, so the labels are right, but 34 to 46% of the species above 0.1% are zero by mistake.
**Origin** (*empirical* for the mismatch, which is also in the publishers' own files; the cause was read in their public code, not rerun). HUMAnN keeps only the species of the profile it is given. The 2025 versions of the pipeline (`seandavi/curatedMetagenomicsNextflow`) paired reads and profiles by queue position instead of sample id. They pair by id since October 2026; the published tables have not changed.
**Consequence.** Real-label results of these cohorts are unreliable in every earlier experiment. Leave one cohort out in E27 and E28 (scenario C) used colorectal cohorts only and is not affected; the Parkinson half of E23 and E24 is. The planted results of E27 and E28 keep the same picture without these cohorts (gene FDR changes by at most 0.003).
**All 12 cMD cohorts of E29 pass** the same check: the best matching profile is the sample's own in 97.5 to 100% of the samples (by presence of the species, `datasets/acquisition/flat_tables.py`).
**Decision (user):** new experiments use the 12 cMD cohorts. The five are marked in `datasets/catalog.py` (`WRONG_ZEROS`). A repair needs HUMAnN to be rerun on the raw reads.

## 2026-12-30 E29: TreeBH against flat abundance tables, for species, pathways and Pfams  [exploratory; descriptive; plan approved 2026-12-30]
- **Question:** at each discovery level (species, MetaCyc pathway, Pfam), does TreeBH find more true units than the standard flat table, and at what error? A *unit* is one species, one pathway or one Pfam.
- **Claim type:** discovery and error rate, against planted truth (A), shuffled labels (B) and other cohorts (C). No win/lose rule, as in E27 and E28.
- **What changes:** the baseline. It now tests one total abundance per unit instead of single genes.
- **Methods:** Flat + BH; TreeBH (Simes per unit, BH over the units); TreeBH + SAL. Each also with BY at every step (Simes times $H_n$, BY over the units). Exact Mann-Whitney, $q = 0.10$ (also 0.01 to 0.50).
- **Data:** 12 cMD cohorts. One gene table for all methods, genes of unknown species included; no method can use those at species level. Units: those that pass the prevalence filter in the flat table and hold a tested gene, fixed without the labels.
- **Flat table:** published MetaPhlAn and HUMAnN tables with real or shuffled labels. After planting it is computed again from the changed genes: sum per species, HUMAnN's rules without MinPath per pathway, sum per Pfam.
- **A, planted signal** (implantation, Wirbel et al. 2024), labels shuffled, half of the targets higher in cases. Targets: 10% of the species, 5% of the pathways, 10% of the Pfams. A *copy* is a unit inside one species.

| Level | Scenario | What changes in a target | Strength |
|---|---|---|---|
| Species | whole species | all its genes | moderate, weak |
| Species | low-abundance species | all its genes; detected in under 25% of the samples | moderate |
| Species | strain change | 50 neighbouring genes on the genome, inside the carriers of the species | moderate |
| Pathway, Pfam | whole unit | its copies in all known species | weak |
| Pathway, Pfam | one copy | its copy in one species, at least 5 genes | moderate |
| Pathway, Pfam | mixed copies | three quarters of at least 4 copies one way, the rest the other | moderate |

- **Strengths:** moderate = abundance times 2, 20% of the carriers exchanged (as published); weak = times 1.5, 10% (*ours*).
- **Truth:** target (true), linked (shares changed genes with a target; reported separately), untouched (false). FDR leaves the linked units out; the strict FDR counts them as false.
- **B:** units reported with the real labels (RP), under 999 shuffles (SP), and the chance of any report.
- **C:** 5 colorectal cohorts, replicated units by E24's rule, from the flat tables and from the genes, side by side.
- **Sources:** implantation, 10% of the features and the moderate strength *as published*; shares for pathways, scenarios for pathways and Pfams, strain change and weak strength *ours*, based on `docs/references.md` (search 2026-12-30) and a look at real labels (`outputs/3_test/looks/2026-12-30_real_signal/`).
- **Scale:** pilot on WirbelJ_2018, then 200 data sets per cell in 12 cohorts after approval.
- **Set aside:** Focused BH and DAGGER (user).
- **Choices made while coding** (not in the plan, all *ours*):
  - A unit is not drawn as a target if earlier targets already took more than half of the genes it would change; a shared gene is changed with the first target only.
  - Whole species: a sample has the species if any of its genes is non-zero.
  - Strain change: samples are exchanged only among the carriers of the species, so that the rest of the species does not change.
  - A pathway has a copy in a species only if HUMAnN's published table reports it there in some sample.
  - The pilot has 40 data sets per cell, not 37 (files hold 5).
- **SAL clusters are not unique when correlations tie** (found while checking E29's faster refit). Sparse genes often have exactly equal correlations; average linkage merges one of them first, and rounding decides which.
  - *Before E29* the precision followed the stored gene table: single in WirbelJ_2018, double in FengQ_2015, ZellerG_2014, YuJ_2015 and YachidaS_2019 (others not checked). A nudge of 3e-8 changes some clusters of the old code itself.
  - *E29* uses single precision for every cohort. Species whose clusters equal E27's: 192 of 192 (WirbelJ), 205 of 205 (YachidaS), 208 of 227 (FengQ), 226 of 249 (ZellerG), 200 of 206 (YuJ); in the others the adjusted Rand index is 0.63 to 1.00.
  - *Effect:* none on the reported species. TreeBH + SAL gives the same list at q = 0.10 with either clusters in 200 of 200 label sets of each of the five cohorts. The choice never uses the labels, so it does not affect validity.

### E29 pilot, WirbelJ_2018 (2026-12-30)
- **Ran:** 40 data sets per cell (400 in all, 242 s on 48 cores), 999 shuffles, scenario C against the four other colorectal cohorts. 192 species, 424 pathways, 6,443 Pfams. Tables: `outputs/3_test/E29_level_benchmark/pilot/tables/`. One cohort, so no claim.
- **Checks:** rebuilt against published pathways, median Spearman 0.988 to 0.991 (five cohorts); species lists of TreeBH equal E27's in 532 of 532 comparisons per cohort; 9 planted data sets recomputed from scratch, all p-values equal (units of at most 4,000 genes, up to 250 per level).
- **A, power at q = 0.10** (largest counted FDR of any method and cell 0.094, SE 0.016):

| Level | Scenario | Flat + BH | TreeBH | TreeBH + SAL |
|---|---|---|---|---|
| Species | whole species, moderate | 0.27 | 0.24 | 0.23 |
| Species | whole species, weak | 0.13 | 0.09 | 0.09 |
| Species | low-abundance species | 0.00 | 0.00 | 0.00 |
| Species | strain change | 0.00 | 0.03 | 0.03 |
| Pathway | whole unit, weak | 0.30 | 0.25 | 0.18 |
| Pathway | one copy | 0.01 | 0.20 | 0.18 |
| Pathway | mixed copies | 0.58 | 0.90 | 0.89 |
| Pfam | whole unit, weak | 0.53 | 0.29 | 0.28 |
| Pfam | one copy | 0.04 | 0.18 | 0.17 |
| Pfam | mixed copies | 0.69 | 0.83 | 0.84 |

- **Species bloom** (only whole species change): share of the linked pathways reported, Flat 0.03, TreeBH 0.84; of the linked Pfams, 0.04 and 0.52.
- **B, real labels** (units reported; chance of any report under shuffling at most 0.09): species 38, 63, 73; pathways 35, 410, 409 of 424; Pfams 896, 3,687, 3,677 of 6,443 (Flat, TreeBH, TreeBH + SAL).
- **C, pathways:** TreeBH finds all 21 replicated totals, but it reports 410 of 424, so it would find nearly any list. Unconfirmed share 0.95 (Flat 0.83).
- **Read with care:** (1) TreeBH's null, no associated gene in the unit, is almost never true for a pathway, which holds a median of 933 tested genes. (2) In "whole unit" and "mixed copies" the median target pathway has 17% and 22% of its genes changed, because only copies that HUMAnN reports are planted (Pfams: 53% and 52%). (3) Whole unit is weak and mixed copies moderate, so the two are not comparable with each other. (4) Low-abundance targets have a median of 20 carriers, too few for any method in this cohort.
- **Decision (user, 2026-12-30):** before the full run, add two other ways to combine p-values, as equal methods in every table and figure.

### E29, four methods added (2026-12-30, after the first pilot)
- **Added:** TreeBH-CCT and TreeBH-PC, each with and without SAL. Definitions: `docs/stages/3_test.md`. Everything else stays the same: genes, clusters, planted data sets, BH over the units. No BY version of the new ones.
- **Why:** the first pilot showed that TreeBH reports 410 of 424 pathways, because its null hypothesis (no associated gene) is almost never true there. PC asks for at least 10% of the genes. The threshold was fixed after seeing that pilot and before computing any PC result; it is E27's 10% and is not tuned.
- **Where PC is Simes** ($r = 1$, five cohorts): over genes, 1 to 4% of the species, 1 to 2% of the pathways, 26 to 31% of the Pfams; over SAL clusters, 23 to 32%, 1 to 3% and 29 to 35%.
- **SAL precision:** `average_levels(signed=True)` now always ranks in single precision, for every experiment from here on. Refitting E26 to E28 can therefore break some ties differently from their saved clusters.

### E29 second pilot, WirbelJ_2018, seven methods (2026-12-30)
- **Ran:** labels, planting and scores again, 446 s on 48 cores; same 40 data sets per cell. All p-values of the first five methods equal the first pilot's. Tables and figures: `outputs/3_test/E29_level_benchmark/pilot/`. One cohort, so no claim.
- **Power at q = 0.10:**

| Level | Scenario | Flat | TreeBH | + SAL | CCT | CCT + SAL | PC | PC + SAL |
|---|---|---|---|---|---|---|---|---|
| Species | whole species, moderate | 0.27 | 0.24 | 0.23 | 0.27 | 0.24 | 0.14 | 0.02 |
| Species | whole species, weak | 0.13 | 0.09 | 0.09 | 0.12 | 0.11 | 0.01 | 0.00 |
| Species | strain change | 0.00 | 0.03 | 0.03 | 0.04 | 0.03 | 0.00 | 0.00 |
| Pathway | whole unit, weak | 0.30 | 0.25 | 0.18 | 0.29 | 0.23 | 0.00 | 0.00 |
| Pathway | one copy | 0.01 | 0.20 | 0.18 | 0.21 | 0.19 | 0.00 | 0.00 |
| Pathway | mixed copies | 0.58 | 0.90 | 0.89 | 0.90 | 0.89 | 0.00 | 0.00 |
| Pfam | whole unit, weak | 0.53 | 0.29 | 0.28 | 0.33 | 0.32 | 0.00 | 0.00 |
| Pfam | one copy | 0.04 | 0.18 | 0.17 | 0.19 | 0.18 | 0.00 | 0.00 |
| Pfam | mixed copies | 0.69 | 0.83 | 0.84 | 0.84 | 0.84 | 0.16 | 0.16 |

- **Real labels**, units reported (Flat, TreeBH, + SAL, CCT, CCT + SAL, PC, PC + SAL): species 38, 63, 73, 77, 94, 4, 1; pathways 35, 410, 409, 410, 412, 1, 1; Pfams 896, 3,687, 3,677, 4,014, 4,052, 29, 36.
- **CCT** gains up to 0.05 power over Simes, mostly for whole units, and is no more specific. Largest counted FDR 0.110 (CCT + SAL, mixed copies of pathways); shuffled labels: any report in at most 5%.
- **PC** almost never reports. It drops the $r - 1$ smallest p-values, so more than 10% of the genes must be clearly significant one by one, not just associated. Of the changed genes in mixed copies of pathways only 18% reach $2.4 \cdot 10^{-4}$, the level BH needs for a first pathway. Checked against the definition by brute force, so this is the method and not an error. It depends on the sample size (125 here).
- **Decision (user, 2026-12-30):** full run on all 12 cohorts, PC kept at 10%.

### E29 results, 12 cohorts, seven methods (2026-12-31)
- **Ran:** 200 data sets per cell and cohort (24,000), 999 shuffles, about 8 hours on 48 cores. Tables and figures: `outputs/3_test/E29_level_benchmark/`; report: `docs/report_level_benchmark.md`.
- **Interruption:** YuJ_2015 passed the 200 GB cap twice (one species has a group of 77,139 correlated genes, 24 GB per clustering). Fix: the workers share a memory budget for large matrices (`matrix_memory`). It changes only when a clustering starts; ten planted files recomputed with it are identical.
- **Checks:** rebuilt against published pathways, median Spearman 0.986 to 0.995 per cohort; species sums against MetaPhlAn 0.859 to 0.960. TreeBH and TreeBH + SAL give E27's species lists in 532 of 532 comparisons in each of the 12 cohorts; SAL clusters equal E27's in 2,218 of 2,267 species (the rest are ties, see above).
- **Measure added after the run:** `fdr_all`, untouched / all reported units, the error that BH controls. The planned FDR leaves linked units out of the denominator and is not held at q by BH; the first figure had drawn the line q = 0.10 on it. The figures now use `fdr_all`; both are in the tables. No earlier number changed.
- **A, mean power at q = 0.10:**

| Level | Scenario | Flat | TreeBH | + SAL | CCT | CCT + SAL | PC | PC + SAL |
|---|---|---|---|---|---|---|---|---|
| Species | whole species, moderate | 0.32 | 0.30 | 0.27 | 0.34 | 0.31 | 0.19 | 0.08 |
| Species | whole species, weak | 0.16 | 0.12 | 0.11 | 0.15 | 0.13 | 0.04 | 0.01 |
| Species | low-abundance species | 0.01 | 0.02 | 0.02 | 0.04 | 0.03 | 0.01 | 0.01 |
| Species | strain change | 0.00 | 0.04 | 0.03 | 0.05 | 0.03 | 0.00 | 0.00 |
| Pathway | whole unit, weak | 0.34 | 0.31 | 0.28 | 0.35 | 0.31 | 0.00 | 0.00 |
| Pathway | one copy | 0.02 | 0.17 | 0.15 | 0.20 | 0.17 | 0.00 | 0.00 |
| Pathway | mixed copies | 0.51 | 0.78 | 0.76 | 0.80 | 0.78 | 0.07 | 0.02 |
| Pfam | whole unit, weak | 0.56 | 0.34 | 0.34 | 0.37 | 0.36 | 0.04 | 0.03 |
| Pfam | one copy | 0.04 | 0.18 | 0.17 | 0.19 | 0.18 | 0.00 | 0.00 |
| Pfam | mixed copies | 0.67 | 0.83 | 0.82 | 0.84 | 0.84 | 0.34 | 0.33 |

- **TreeBH against Flat, paired over cohorts:** higher in 12 of 12 cohorts for strain change, one copy and mixed copies at both levels (Wilcoxon p = 0.0005 each); lower in 12 of 12 for weak whole species and weak whole Pfams (p = 0.0005); no clear difference for weak whole pathways (6 of 12, p = 0.47). Descriptive p-values, not corrected for the number of comparisons.
- **SAL** does not help: its mean power is below TreeBH's in nine of ten scenarios and equal (within 0.001) in the tenth.
- **FDR over all reported units:** mean at most 0.100 for every method and scenario (Flat 0.103 when nothing is planted). Leaving linked units out, 0.16 (TreeBH) to 0.21 (CCT + SAL) for mixed copies of pathways; Flat 0.10.
- **Shuffled labels, any report:** median at most 0.10. CCT at species level is above q in 5 of 12 cohorts, up to 0.141 (SE about 0.01): its tail is approximate. TreeBH at most 0.074.
- **Species bloom:** share of linked pathways reported, Flat 0.06, TreeBH 0.81; linked Pfams 0.08 and 0.53.
- **Real labels, median share of units reported** (Flat, TreeBH, CCT, PC): species 0.21, 0.17, 0.28, 0.04; pathways 0.14, 0.91, 0.94, 0.00; Pfams 0.26, 0.54, 0.62, 0.00.
- **C, share of reported units that replicate** against the share expected from a random list (computed after the run):

| Level | True list | Random list | Flat | TreeBH |
|---|---|---|---|---|
| Species | replicated total | 0.07 | 0.28 | 0.31 |
| Species | replicated gene | 0.13 | 0.36 | 0.46 |
| Pathway | replicated total | 0.05 | 0.18 | 0.05 |
| Pathway | replicated gene | 0.79 | 0.91 | 0.87 |
| Pfam | replicated total | 0.07 | 0.16 | 0.10 |
| Pfam | replicated gene | 0.26 | 0.30 | 0.50 |

- **PC depends on sample size** and is all or nothing. Power for mixed Pfam copies: 0.02 to 0.16 up to 128 samples, 0.87 with 767. Real pathways reported: none in 7 of 12 cohorts (at most 1 in WirbelJ), 278 to 437 in RubelMA, QinN, NielsenHB and MetaCardis.
- **Conclusion:** TreeBH finds localized and mixed changes that the totals miss, and the totals are better when a whole unit shifts weakly. At pathway level TreeBH's list is not selective: a pathway holds a median of about 930 tested genes, so "at least one gene is associated" is nearly always true.
- **Figures (user, 2026-12-31):** the two summary figures are replaced by figures in the form of E27 and E28: planted signal (1, 2a, 2b, one per level), real against shuffled (3), leave one cohort out (4a to 4c, one per level), power against error (5, planted scenarios only, not averaged, FDR on a linear axis). Changed later the same day (user): figure 4 shows only the list of replicated totals, and its lines go on over all checkable units, with the marker at the end of the list at q = 0.10; the list by genes stays in the tables (`cohorts_C.csv`, `cohorts_curves.csv`). Figure 3 has no row RP − SP any more (user). Figure 5 no longer shows real against shuffled labels (values in `cohorts_B.csv`), and each of its panels has its own axis ranges (an exception to the shared-range rule, user). Because the list of totals favours Flat, figure 4 alone does not decide between the methods. The CCT methods are also left out of the figures (user, same day); the figures show Flat + BH, TreeBH and TreeBH + SAL.
- **CCT against Simes (descriptive, after the run; without SAL):** at equal q CCT has 0.006 to 0.043 more power, but also a higher counted FDR (species 0.03 to 0.09-0.10). At equal counted FDR of 0.10 (interpolated over q, mean over the cohorts that reach it) the difference is -0.003 to 0.004 for species, 0.008 to 0.014 for pathways and 0.006 to 0.018 for Pfams. Any report under shuffling, species: CCT above 0.10 in 5 of 12 cohorts (largest 0.141), Simes at most 0.074. Simes stays the main version. The PC methods are left out of all figures (user, same day) and stay in the tables. The share of units reported in the species bloom is only in the tables.
- **Limitations:** exploratory; cohorts used before; "whole unit" is weak and "mixed copies" moderate, so they cannot be compared with each other; pathway and Pfam scenarios, weak strength and shares are *ours*; low-abundance targets stay out of reach except in MetaCardis (0.18); after planting, the species table is a gene sum, not MetaPhlAn; C has 5 cohorts of one disease, with 4 to 35 replicated pathways each.
- **Decision:** open.

## Open questions (ranked)
1. **No ground-truth validation.** None of the current metrics measures FDR or power.
   - Recommended: a semi-synthetic simulator that keeps the real X of one cohort, so the real
     sparsity and dependence are preserved, and plants a label signal on chosen features or
     clusters, so the truth is known.
   - This is the prerequisite for any "valid" or "more powerful" claim.
2. **Is MW/BY close to its level under this dependence?** Answered by E20a: BY holds for every pipeline; BH exceeds
   q in the three most unbalanced cohorts (asymptotic p-values too small in the tail, κ > 1). Closed by E20a run 3:
   with exact permutation p-values (exact MW, two-part) every pipeline holds, BH included, and the tails pass.
3. **Normal reference p-value** disagrees badly with the permutation p. Treat it as
   unreliable unless explained.
4. **Cross-cohort comparisons** need a paired test over cohorts (e.g. Wilcoxon signed-rank
   on per-cohort differences), not means alone.
5. **KarlssonFH_2013 and YeZ_2018** have no discoveries under any method. It is unclear
   whether that reflects no signal or low power.
6. **Stage 1, parked** (not ranked among themselves):
   - The E6 dominance analysis (rule agreed in E6), once the method list is final.
   - How many neighbours PC1 ρ² needs as the bacterium grows (E7c limitation): k vs 2k
     self-consistency on slices of growing d.
   - The λ global-factor caveat (S6): the top-PC projection fix.
   - Per-bacterium NMF "strain partition" (E5 latent-rank check).
   - Attaching Bernoulli-join singletons to the nearest cluster (E5).
7. **Power experiment, parked** (user, 2026-12-22; exploratory, at most one at a time, each compared with E23):
   - A true list whose cut is set by label shuffles (ours).
   - A shuffle estimate of TreeBH's FDR, the "every step" count (ours).
   - Comparing the methods at equal estimated FDR instead of equal $q$; it needs an established FDR estimate for TreeBH first.
   - BY, and a single-cohort shuffle cutoff, as extra methods.
   - The bursts of BH at the stricter $q$ that gives SAL's recall.
