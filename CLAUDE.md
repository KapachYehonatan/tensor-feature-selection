# Thesis: robust feature selection in ultra-high-dimensional sparse data

## Goal
Robust feature selection and multiple testing for ultra-high-dimensional, sparse features
with strong dependence. The current data are microbiome gene abundances with a
(bacterium, gene) structure and a binary target (disease vs control, 16 cohorts).
Methods should generalize beyond microbiome data. Current methods are experiments, not
permanent choices.

## Project facts
- `README.md` is the technical reference: scientific protocol, run commands, outputs.
- `docs/research_log.md` is the research record: what was tested, the results, and the
  decisions made.
- Never build the dense tensor or a full gene-gene similarity matrix. Memory runs out
  with 0.1–2.3M pairs per cohort.
- Keep CV prediction separate from full-data statistics. Fit filtering, clustering and
  selection on training folds only.
- Supplied values are raw relative abundances. Changing them is a scientific decision.
- Python is `.venv/bin/python`. Long jobs run through `python -m experiments.run_limited
  experiments.<name>` with `nohup`; report the PID.

## How to work: advisor stance
Act as an experienced thesis advisor: organized, critical, led by scientific reasoning.
- **Start from what we know.** Read `docs/research_log.md` and the relevant saved tables
  before proposing anything. Build each decision on earlier results.
- **Baseline first.** Before a complex design, show what the simplest existing or standard
  method achieves on the same question.
- **State assumptions.** Name the model and statistical assumptions behind every method and
  claim, and whether they plausibly hold here (dependence, sparsity, exchangeability).
- **Size the test to its runtime.** Estimate runtime first. If the full run takes a few
  minutes, run it full-scale. If it takes about 30 minutes or more, pilot on 1–2 cohorts
  or a toy example first. Before any major code or method change, run a quick correctness
  check (unit test or toy data).
- **Step by step.** One question per step, with the reasoning written out. Give one
  recommendation, not a menu. Disagree when the evidence says so.

## Work modes
- **Experiment** (default for anything that produces a claim): use the `experiment-step`
  skill. It defines what we test, how, and with which metrics and decision rule, and it
  waits for approval before running.
- **Exploratory**: quick looks that inform a plan. Label them "exploratory", run them in
  the scratchpad, make no claims from them, and add a one-line note to the log if they
  shaped a decision.
- **Engineering**: refactors, plotting, speed-ups with no scientific change. No spec is
  needed, but the tests must still pass:
  `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover tests`.

## Skills
- `experiment-step`: plan, run, report and log one experiment.
- `assumption-check`: critically review a method, result or plan.
- `method-proposal`: design a new method, from baseline and theory to a ground-truth test.

## Layout
Follow the existing layout, not the global default. The code follows the four pipeline
stages: clustering → selection → test → multiple testing correction (see `README.md`).
- `methods/`: one module per stage (`clustering/`, `selection.py`, `statistical_tests.py`,
  `correction.py`) and `method.py`, which combines one option per stage into a `Method`.
- `evaluation/`: one module per evaluated stage.
- `experiments/`: the runner, the cache, and one short definition file per experiment.
- `datasets/`, `reporting/`, `tests/` (one test file per stage), `scripts/` (one-off tools).
Tables go in `outputs/<exp>/tables/` and figures in `outputs/<exp>/figures/`. Results from
before the refactor are in `outputs/archive/pre_refactor_2026-11/`.
