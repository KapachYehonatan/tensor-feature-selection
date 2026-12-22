---
name: experiment-step
description: Plan, run, report and log one experiment in the tensor_feature_selection thesis
  as a pre-specified, honestly reported step. Use this whenever the user asks to test, compare,
  evaluate or benchmark something (a method, variant, threshold, dataset, metric or setting),
  asks "does X work / help / beat Y", wants to run or rerun an experiment, or wants a claim for
  the thesis, even if they don't say "experiment". Do not use it for quick exploratory looks or
  brainstorming (use explore), pure refactors, plotting style or explaining an existing result
  (use assumption-check for critical review).
---

# Experiment step

One question → one spec (what we test, how, with which metrics, decided how) → approval →
run → honest report → log entry → stop. This keeps each step judgeable, prevents drifting into
unplanned variants (forking paths inflate false positives), and builds the thesis on a written
chain of evidence.

## When to use
Use it for anything whose result could become a claim or drive a final decision, and follow
all stages. Quick looks and brainstorming belong to the `explore` skill.

## Stage 0: context (always)
Read `docs/research_log.md` and the relevant `outputs/<stage>/<step>/tables/` tables. In 2–4 lines,
say:
- what is already known about this question;
- which baseline numbers exist (with the entry number);
- whether existing caches or tables can answer it without running anything.

If they can, say so and propose answering from them.

State the last experiment's decision. If it is pending, ask for it and stop.

## Stage 1: spec (then STOP)
Reply with only this, then ask "Approve this spec, or what should change?":

**E<n>: <short title>**
- **Question:** one sentence.
- **Claim type:** one of the following.
  - Prediction (AUROC).
  - Discovery / error-rate validity (FDR, power). This needs ground truth or a null.
  - Redundancy (pairwise |corr|).
  - Computational (time, memory).
- **What changes:** exactly one element compared with the last agreed design (method, setting,
  data, metric, definition of truth or comparison point). Name its levels.
- **What stays fixed:** "README protocol" plus any exceptions.
- **Baseline(s):** the simplest existing method answering the same question, with its
  logged number if one exists, and why it is the right comparison.
- **Data:** cohorts (and why these), n, and any exclusions.
- **Metrics:** one primary and at most 3 secondary, as a table:

  | Metric | Supports the claim that… | Cannot show… |
  |---|---|---|

- **Decision rule:** what result means yes / no, fixed before running. For example:
  - a paired Wilcoxon signed-rank over cohorts on the per-cohort difference, two-sided,
    p < 0.05, *and* a median difference larger than a stated meaningful size;
  - in simulation, empirical FDR ≤ q + 2 SE over replicates.
- **Sources:** for the truth definition, error estimate, primary metric and decision rule: the
  citation, and *as published*, *adapted* or *ours*. The primary metric and anything the decision
  rule uses must be *as published*. If that is impossible, say so and label the experiment
  exploratory.
- **Assumptions:** what must hold for this design to answer the question (one line each).
- **Runtime and scale:** an estimate, with what it is based on.
  - About a few minutes: run full-scale directly.
  - About 30 minutes or more: pilot first (which subset), then the full run.
- **Outputs:** exact files. Figures go in `outputs/<stage>/<step>/figures/` and tables in
  `outputs/<stage>/<step>/tables/`. Nothing else.

Quick checks needed to write the spec (counts, file shapes, runtime of one stage) are fine.
Looking at the outcome comparison itself is not.

## Stage 2: run (after approval only)
- **Short run:** run the approved spec full-scale.
- **Long run:**
  1. Pilot on the approved subset.
  2. Check that the baseline reproduces its logged value. A mismatch is a bug until shown
     otherwise.
  3. Check that the numbers are plausible.
  4. Report the pilot in 3–5 lines and STOP.
  5. Run the full job with `setsid nohup .venv/bin/python -m experiments.run_limited experiments.<name>
     > /dev/null 2>&1 < /dev/null &` and report the PID (`setsid`: the run survives the session closing).
- Reuse caches. Never refit expensive stages just to get around a cache mismatch.
- If something forces a deviation (a bug, a resource limit, missing data), stop and report
  it. Do not silently swap in another test, metric or subset. New ideas that come up while
  running are noted as possible next steps, not run.
- Before a major code change, run the unit tests or a toy case first.
- The code that produces the result lives in the repo (`experiments/` or `scripts/`), not
  in the scratchpad, so the log entry stays reproducible.

## Stage 3: report (fixed template)
**E<n> result: <short title>**
- **Question:** copied from the spec.
- **Ran:** data and n actually used, runtime, and any deviations (or "none").
- **Result:** a small table with the primary metric per method, the baseline included,
  shown to 3 decimals, plus the decision-rule statistic.
- **Answer:** one sentence that applies the decision rule and is matched to the strength of
  the evidence.
- **What this does not show:** e.g. AUROC says nothing about FDR; fewer discoveries is not
  fewer false discoveries; cohorts were already explored.
- **Secondary metrics:** each one, even if unremarkable.
- **Recommendation:** one next step (or "stop here"), with one sentence of why, grounded in
  this result and the log.

## Stage 4: log
Append to `docs/research_log.md` and update "Current state" or "Open questions" if they
changed:

```
## <YYYY-MM-DD> E<n>: <title>  [experiment]
- Question:
- Spec: changed / fixed / baseline / data / metrics / decision rule (link experiments/<name>.py)
- Result: primary metric + decision statistic, link outputs/<stage>/<step>/
- Conclusion: one sentence
- Limitations:
- Decision: what the user chose next (fill in when known)
```

Then stop and wait for the user.

## Rules
- Never change the metric, test, cohorts or decision rule after seeing results. A new
  analysis is a new step, labelled exploratory if it was not pre-specified.
- Report null results exactly like positive ones.
- Keep three things distinct: predictive Top-K rankings, full-data discoveries, and FDR
  guarantees. Only ground truth (simulation) or a valid null measures error rates.
- Compare across cohorts with paired, per-cohort differences, not means alone. Mention the
  fold SD when interpreting AUROC differences.
- State mistakes as soon as they are found, including in earlier log entries, and correct
  the log.
- Give one recommendation, not a menu.
