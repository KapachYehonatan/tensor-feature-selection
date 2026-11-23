# Research log

This is the record of what was tested, what came out, and what was decided. Read it before
proposing a new step, and append to it after each experiment (see the `experiment-step`
skill). The technical protocol lives in `README.md`; this file records the reasoning.

Entries E1–E4 were reconstructed on 2026-11-23 from git history and the saved tables in
`outputs/archive/pre_refactor_2026-11/*/tables/`. Their numbers were recomputed from those tables; their questions and
decisions are inferred and should be corrected where wrong.

## Current state (2026-11-23)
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
