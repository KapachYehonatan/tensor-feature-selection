---
name: method-proposal
description: Design a new feature-selection or multiple-testing method (or a substantial variant) for
  the tensor_feature_selection thesis, from motivation and baselines through a formal definition,
  assumptions and guarantees, to a ground-truth test plan. Use this whenever the user proposes or
  asks for a new method, statistic, e-value, clustering/aggregation scheme or correction ("what if
  we ...", "I have an idea for ...", "can we design ...", "how should we handle dependence ..."),
  even if they don't call it a proposal. Do not use it for tuning an existing setting (that is
  experiment-step).
---

# Method proposal

A new method must earn its complexity. It has to fix a documented failure, beat or match
the simplest baseline, state its assumptions, and be validated where the truth is known
before any real-data claims. Write the proposal, then STOP for approval.

## Workflow and template
Before writing, read `docs/research_log.md` and the code of the closest existing method
(`methods/`). Then reply with:

**Proposal: <method name>**

1. **Motivation:** the specific, documented problem this fixes. Cite the log entry or table,
   e.g. "Gene-collapsed discoveries are highly redundant: median |corr| 0.404 (E3)". If the
   problem is not documented yet, the first step is an `experiment-step` that documents it.

2. **Baseline first:** the simplest existing or standard method that might already solve
   the problem. Candidates include collapsed MW/BY, the join filter, BH vs BY, Lasso or
   stability selection, and knockoffs (sibling repo `../Microbiome_Knockoffs`).
   - Give its current number, or how to get it cheaply.
   - If the baseline already solves the problem, say so and stop.

3. **Definition:** in LaTeX, written as follows:
   - the data model and what a "null feature" means;
   - $H_0$ per feature, or per group or cluster;
   - the statistic, or the e-value / p-value;
   - the selection rule;
   - the error rate targeted (FDR, FWER, or prediction only).

   Put display equations on their own lines, with blank lines around them and outside
   lists. Use only simple commands (`\frac`, `\sum`, `\hat`, `\left( \right)`, `\mathrm`).

4. **Assumptions:** a table with one row per assumption, covering:
   - what it requires;
   - whether it plausibly holds here (sparsity, zero-inflation, compositional data,
     (bacterium, gene) dependence, confounding);
   - what breaks if it fails.

5. **Guarantee:** what is provable (e.g. FDR ≤ q under arbitrary dependence via e-BH),
   with a proof sketch or a citation. If nothing is provable, say "empirical only"; the
   simulation then carries all the weight.

6. **Complexity:** time and memory, given p ≈ 10^5–10^6 sparse pairs. It must never need the
   dense tensor or a full p × p matrix.

7. **Ground-truth test plan:** semi-synthetic simulation before real data.
   - Keep the real X of 1–2 cohorts, to preserve their sparsity and dependence.
   - Plant the label signal on known features or clusters, at several signal strengths, plus
     one global-null setting.
   - Metrics: empirical FDR and power (TPR), with SE over replicates, and the number of
     replicates.
   - Compare against the baseline(s) from step 2.
   - If no simulator exists yet, building it is its own `experiment-step`, run first.

8. **Real-data step:** what the follow-up `experiment-step` would compare, and with which
   primary metric.

9. **Risks:** the 1–3 most likely reasons this method fails, and the early signal that
   would show it.

End with: "Approve this proposal, or what should change?" Do not implement in the same turn.

## After approval
- Run a quick correctness check first: a unit test or toy case where the answer is known
  (e.g. validity of the e-value under the null on a tiny permuted dataset). Add it to
  the test file of its stage (`tests/test_<stage>.py`) if it guards a guarantee.
- Then run the simulation, then the real data, each through `experiment-step` and each
  logged.
- Implement in the existing layout: a new option in the module of its stage
  (`methods/clustering/`, `selection.py`, `statistical_tests.py` or `correction.py`), combined
  into a `Method` in an experiment definition in `experiments/`. Keep the code
  simple, with docstrings giving array shapes and axes.
