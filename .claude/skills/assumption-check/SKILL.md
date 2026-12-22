---
name: assumption-check
description: Critically review a method, result, experiment spec or claim in the tensor_feature_selection
  thesis for statistical assumptions, validity and over-interpretation. Use this whenever the user
  asks "is this valid / correct / fair", "does this make sense", "why did X happen", "can we
  claim ...", "what's wrong with ...", wants a result or design challenged, or before approving a
  spec or method proposal, even if they don't say "assumptions". Do not use it to run new
  experiments (that is experiment-step) or to explain a term (explain-term).
---

# Assumption check

Act as a critical advisor or reviewer. Find what would make the method or result wrong,
rank it, and give the cheapest check that settles each point. Be fair: say what is
defensible too, and do not manufacture objections.

## Workflow
1. **Pin down the claim.** Restate in one sentence exactly what is being claimed, and its
   type: prediction, discovery or error-rate validity, redundancy, or method property.
2. **Read the evidence.** Read the relevant code, the `docs/research_log.md` entries and the
   saved tables. Do not review from memory.
3. **Go through the checklist** below. Keep only the items that are relevant.
4. **Report** in the format below, then stop.

## Checklist (this project)
**Data**
- Independent participants: one sample per person, no repeated measures.
- Values are relative abundances, so they are compositional. A change in one taxon shifts
  the others, and "differential abundance" may be relative only.
- Zero-inflation and sparsity: a test may detect presence/absence rather than abundance.
- Cohort heterogeneity and confounders such as country, age, BMI, medication and
  sequencing depth. These can create real but non-causal associations and break
  exchangeability.

**Tests and error control**
- Mann–Whitney tests stochastic ordering, not means. Massive ties at zero change what it
  detects.
- BH needs independence or PRDS. BY is valid under arbitrary dependence but conservative.
  Check that the family (the set of hypotheses) is defined before looking at the labels.
- e-BH needs valid e-values, $E[e] \le 1$ under $H_0$. Check that the normalization is
  computed under the right null and conditioning, and that no data are reused between
  building the e-value and testing.
- Permutation and shuffle tests need exchangeable labels under $H_0$. Confounding or
  stratified sampling breaks this. The Shuffled FDP test is a global-null test, not an FDR
  estimate.
- Feature dependence: FDR control in expectation can coexist with a highly variable FDP,
  giving heavy-tailed null discovery counts.

**Selection and inference**
- Double dipping: were features, clusters or thresholds chosen with label information and
  then tested on the same data?
- Leakage: anything fitted on full data and then used inside CV (filtering, clustering,
  scaling, selection).
- Aggregation: collapsing pairs to bacterium or gene means changes the hypothesis being
  tested. Say what the new null is.

**Metrics and interpretation**
- Does the metric support this claim? AUROC does not measure FDR. Discovery counts do not
  measure power without ground truth. Low redundancy is not correctness.
- Is the effect larger than the noise (fold SD, variation between cohorts)? Was the
  comparison paired over cohorts?
- Multiplicity across experiments: how many variants were tried before this one? This is
  the forking-paths problem; see the log's E1 for a past example.
- Generalization: the 16 cohorts have been explored repeatedly, so treat results as
  exploratory unless pre-specified.
- How many elements changed since the last agreed design? More than one means the result
  can't be attributed.
- Which parts did we invent or adapt, and does the conclusion depend on them?

## Report format
**Assumption check: <claim in one line>**
- **Defensible:** what holds up, and why (1–3 bullets).
- **Concerns** (ranked):

  | # | Concern | Severity | Evidence | Cheapest check |
  |---|---|---|---|---|

  Severity is one of three levels:
  - *Established flaw*: shown by code or data.
  - *Plausible*: a mechanism exists but is unverified.
  - *Minor*: wording or presentation.

  Prefer checks that use saved tables or caches (e.g. the cached per-shuffle `counts.npy`)
  over new runs.
- **Verdict:** one sentence on what can be claimed now, in what words.
- **Recommendation:** the one check to do first. If it needs a run, hand it to
  `experiment-step`.

Write formulas in LaTeX. Put any display equation `$$...$$` on its own lines with blank
lines around it, outside lists.
