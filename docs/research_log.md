# Research log

This is the record of what was tested, what came out, and what was decided. Read it before
proposing a new step, and append to it after each experiment (see the `experiment-step`
skill). The technical protocol lives in `README.md`; this file records the reasoning.

Entries E1–E4 were reconstructed on 2026-11-23 from git history and the saved tables in
`outputs/archive/pre_refactor_2026-11/*/tables/`. Their numbers were recomputed from those tables; their questions and
decisions are inferred and should be corrected where wrong.

## Current state (2026-11-29)
- **Pipeline:** four stages, clustering → selection → test → correction (refactor of
  2026-11-23). Stage 1 (clustering) is the current focus; stages 2–4 have no stage doc yet.
- **Stage 1 procedures** (E5 decision, E7b; see `docs/stages/1_clustering.md`): Identity,
  Bacteria collapse, Gene collapse, Bernoulli-join, Bernoulli-join - bacteria, Block
  co-clustering, Ward ρ² - bacteria and PC1 ρ² - bacteria (levels |ρ| 0.5 / 0.7 / 0.9),
  Random control. Aggregations: mean, medoid, detected fraction.
- **Stage 1 metrics:** redundancy reduction (RR, from λ), fidelity, compression, genus
  purity, GO lift. RR and fidelity are threshold-free and compare across cohorts.
- **Stage 1 status:** the 16-cohort run (E6) with all 9 procedures finished on 2026-11-26.
  Results are not analysed yet, by choice: the method list is still exploratory.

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
    2026-11-29, unchanged). Outputs in `outputs/ward_variants/`.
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
  - Code: `scripts/ward_variants_cb.py` (copied from the scratchpad on 2026-11-29, unchanged). Tables: `outputs/ward_variants/tables/candidates*.csv`.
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
  - Code: `scripts/ward_variants_coarse.py`. Tables: `outputs/ward_variants/tables/coarse_levels*.csv`.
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
- **Coarser levels on JoS_2022** (pilot of the E7c levels, `outputs/scratch/coarse_levels_pilot/`). The 0.5 / 0.7 / 0.9
  rows match E6 exactly. At r = 0.4 and 0.3 both RR and fidelity fall (RR 0.495 → 0.463 → 0.413), so on JoS
  r = 0.5 is better than both coarser levels. In E6, the RR gain from 0.7 to 0.5 grows with n (−0.02 to 0.05 in the
  six smallest cohorts, 0.11–0.23 in the six largest). Verdict: no fixed r suits all cohorts.
- **Chance level by shuffling** (each feature's samples permuted independently; M_j = largest |ρ| with a partner of
  the same bacterium). The shuffle SD of ρ is exactly 1/√(n − 1), but the tail is far heavier than normal, from
  sparse co-detection: the 95% level is 0.405 instead of 0.323 (848-feature bacterium) and 0.529 instead of 0.394
  (53k features). Within a bacterium 98.8% of real pairs exceed the chance level. Verdict: use the shuffle, not the
  normal formula.
- **Fixed 0.5 vs adaptive vs fitted-fixed** (`outputs/scratch/shuffle_levels_ward/`). Adaptive: each bacterium cut at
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

## Open questions (ranked)
1. **No ground-truth validation.** None of the current metrics measures FDR or power.
   - Recommended: a semi-synthetic simulator that keeps the real X of one cohort, so the real
     sparsity and dependence are preserved, and plants a label signal on chosen features or
     clusters, so the truth is known.
   - This is the prerequisite for any "valid" or "more powerful" claim.
2. **Is MW/BY close to its level under this dependence?** Under the global null the FDR
   equals P(≥1 discovery).
   - Per-shuffle discovery counts are cached (`cache/stages/<dataset>/full/shuffles/<key>/counts.npy`; the refactored pipeline
     reports this rate as `null_any_discovery_rate` in `discoveries.csv`),
     so the fraction of shuffles with ≥1 discovery can be checked against 0.10 per method and
     cohort without recomputation.
   - This is cheap and should come first.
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
