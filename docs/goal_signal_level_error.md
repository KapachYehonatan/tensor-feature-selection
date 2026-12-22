# Goal: error control for the signals people read, not only for genes

This file is the brief for an autonomous run. By starting the run the user approves the stages below, so the "wait for
approval" stops in `CLAUDE.md` and the skills do not apply to them. Everything else in `CLAUDE.md` still applies.

## The problem
BH at 10% promises that about 10% of the reported *genes* are false. Readers interpret the list as *species* and *groups
of genes*, and BH promises nothing about those. One strong species adds thousands of correlated true genes to the
list, which leaves room for many false genes, and those spread over many unrelated species.

First evidence (research log, 2026-12-22, "Is BH's 10% also 10% of the reported species?"; 5 cohorts, q = 0.10):

| Method | False genes | False species | Recall of true genes |
|---|---|---|---|
| BH | 0.06 | 0.64 | 0.48 |
| TreeBH, species → gene (*Bacteria collapse*) | 0.02 | 0.03 | 0.37 |
| TreeBH, species → SAL cluster → gene (current lead) | 0.01 | 0.03 | 0.16 |

## The question
Which procedure controls the FDR at 10% for species, gene modules and genes at the same time, and finds the most true
genes while doing so? Does clustering correlated genes add anything to a plain species → gene tree?

"Clustering adds nothing" is a complete and acceptable answer. The run is judged on whether the answer can be trusted,
not on whether our method wins.

## What is already known (do not claim otherwise)
- BH is not invalid here: with exact p-values it holds its gene-level FDR under shuffled labels (E20a).
- SAL's smaller bursts of false genes (E20b) come with a stricter effective level. At equal list length SAL and BH do
  not differ in recall (E23). The bursts were measured without any true signal.
- SAL finds 0.42 of BH's true genes (E24). Cause: every cluster has one vote, so a genome-wide signal in one large
  cluster competes with hundreds of single-gene clusters (log, "Why do Random clusters beat SAL?").
- TreeBH's top 50 genes are BH's top 50. Lower redundancy comes from reporting one gene per cluster, not from TreeBH.
- A cheap filter also repairs the species level: keep species with BH discoveries in at least 10% of their genes
  (false species 0.06, almost no recall lost; 4 cohorts, no guarantee). It should fail when only a small part of a
  species is associated. That is a conjecture, to be tested in design B.

## Two designs with known truth
**A. Real signal, shuffled background.** As in the log entry: species with replicated genes keep their real labels, all
others get one joint label shuffle. It has real effect sizes, but it sees only false species.

**B. Planted signal.** All labels are shuffled, then a signal is planted in the abundances of chosen genes, following a
published signal-implantation protocol (start from Wirbel et al. 2024, *Genome Biology*; read it before citing it).
Every gene that was not planted is null. Three kinds of signal, always reported separately:
1. whole species;
2. a module: genes of one species that are correlated in *another* cohort;
3. scattered genes: random genes of one species, as many as in 2.

Planting changes correlations, so refit the clusters of the planted species. Set the effect sizes from real cohorts, and
fix them before any method is scored.

**Modules used for counting errors** also come from another cohort, never from the cohort being tested and never from
the partition a method uses. Check first how many genes can be matched across cohorts, and say what happens to the rest.

## Metrics (fixed; do not add, drop or redefine after seeing scores)
- **Validity:** mean FDP at each of the three levels. A unit is false if it holds a reported gene and no true gene
  (Barber & Ramdas 2017). A level holds if the mean FDP over cohorts is at most 0.10 + 2 standard errors. A method is
  valid if all three levels hold in both designs and for all three kinds of signal.
- **Power (primary):** share of the true genes found at nominal q = 0.10, averaged over the three kinds of signal in B
  with equal weights. It is compared only among valid methods.
- **Secondary, descriptive:** recall of true modules; how often the gene FDP exceeds 0.10 and the 95% quantile of false
  genes; E22's redundancy of the top 20.

## Baselines
BH; BY; BH inside each species; BH with the 10% species filter; TreeBH species → gene; TreeBH species → cluster → gene
with SAL and with Random clusters; Focused BH; the p-filter (Barber & Ramdas 2017). The current method is a baseline
like the others.

## Stages
1. **Expose the problem.** Move design A into the repo with tests, reproduce the table above, and score all baselines.
2. **Build design B.** Checks before any method is scored: planted genes reach the intended effect, the p-values of genes
   that were not planted are uniform, and BH holds its gene-level FDR.
3. **Baseline table** on the development cohorts, both designs.
4. **Develop.** At most 3 new procedures, each one change from the best valid baseline, each with a written reason and
   either a cited guarantee or the label *empirical*. The one-vote problem is the obvious first target. Unsuccessful
   ones stay in the log.
5. **Freeze.** Write into the research log the one chosen procedure, its settings, the comparison and the decision
   rule. Then run the confirmation cohorts **once**.
6. **Report** (below).

**Development cohorts:** JoS_2022, WirbelJ_2018, YachidaS_2019, YuJ_2015, ZellerG_2014.
**Confirmation cohorts:** the other 12 of `COHORTS`, design B only (all labels are shuffled there, so confounded real
labels do not matter). No result of design A or B may be computed on them before stage 5; checking file sizes, runtimes
and gene matching is allowed.

**Decision rule for stage 5.** The new procedure is better if it is valid on the confirmation cohorts, its power is at
least 1.10 times that of the best baseline that was valid in development, and the paired sign-flip test over cohorts
gives p < 0.05. If no new procedure looks promising, confirm the best valid baseline against SAL and BH instead.

## Rules
- No choice of q per method from its measured error; every method runs at nominal q = 0.10.
- A failed check stops the stage until it is explained. Report every method and setting that was scored.
- If stages 1–3 show that BH's error is fine at the module level, or that no baseline is valid, say so and continue
  with what that implies. Do not change the metrics to recover a problem.
- Long jobs: `experiments.run_limited`, at most 48 cores, a pilot first, saved per cohort so they can resume.
- Do not commit, push, delete earlier outputs or change earlier log entries. New code follows the layout and test rules
  of `CLAUDE.md`.
- Stop and ask only if finishing needs new data, a change of the metrics or the decision rule, or more than 48 cores.

## Deliverables
- Log entries for each stage, written when the stage ends, with deviations.
- Code in `experiments/`, tests passing, tables and figures in `outputs/3_test/<step>/`.
- Two main figures: false genes, modules and species per method; power of the valid methods for each kind of signal.
- `docs/report_signal_level_error.md`, at most 2 pages, for the user and their thesis advisor: the problem, the evidence,
  the answer to both parts of the question, what was not shown, and one recommended next step.
