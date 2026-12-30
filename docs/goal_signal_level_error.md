# Goal 2: a method that controls the error at every level and finds more true genes

**Status: approved 2026-12-23 (the user started the run). Results: log entries E26 and `docs/report_signal_level_error.md`.**

This file is the brief for an autonomous run (log entry E26). By starting the run the user approves the stages below, so
the "wait for approval" stops in `CLAUDE.md` and the skills do not apply to them. Everything else in `CLAUDE.md` applies.

## The question
Is there a method that controls the FDR at 10% at all five levels **and** finds more true genes than both
- **TreeBH species → gene** ("the tree"), and
- **BH, keeping only species with discoveries in at least 10% of their genes** ("the filter")?

**"No new method beats both" is a complete and acceptable answer.** The run is judged on whether the answer can be trusted.
Clustering is optional: a method may use clusters of genes or not. SAL is a baseline, not the lead.

## Where we start (E25, `docs/problem_definition.md`)
Five development cohorts, nominal q = 0.10, 48 lists per cell. *Largest FDR*: over the five levels (B: and the three signals).

| Method | Largest FDR, A | Largest FDR, B | Recall, A: real | B: whole species | B: module | B: scattered |
|---|---|---|---|---|---|---|
| BH | **0.64** | **0.72** | 0.483 | 0.137 | 0.114 | 0.097 |
| The tree | 0.03 | 0.07 | 0.370 | 0.124 | 0.119 | 0.110 |
| The filter | 0.06 | 0.04 | 0.472 | 0.134 | 0.095 | 0.065 |
| TreeBH, SAL | 0.03 | 0.05 | 0.157 | 0.071 | 0.058 | 0.100 |

- **The error problem is solved by existing methods.** A new method is justified only by power.
- **Neither repair is best everywhere.** The tree loses with real signal, almost all of it in YuJ_2015 and ZellerG_2014.
  The filter loses power, not validity, when only scattered genes of a species are associated. It has no guarantee.
- **The room may be small.** Where each repair is at its best it already reaches BH's recall within about 0.01. BH is not
  an upper bound, but a gain over both has to come from more than choosing between them.
- **Clustering added nothing on these cohorts:** the SAL tree finds less than the plain tree and is no more valid.
- TreeBH has no guarantee at the levels between species and gene. There its control is an observation.

## Fixed definitions (E25; not reopened)
- **Levels:** gene; units at r = 0.9, 0.7, 0.5 (complete linkage in JieZ_2017, labels unused); species. A gene that
  JieZ_2017 does not hold is a unit of its own below the species level.
- **Error:** $\mathrm{FDR}_s$ at the five levels, summarised by the **largest**. A unit is false if it is reported and
  holds no associated gene.
- **Power:** gene recall.
- **Descriptive only, never deciding:** $P(\mathrm{FDP}_s > 0.10)$, highest cohort mean, genes per unit, recall with each species counted once.

## Data with known truth
**A. Real signal** (E25, unchanged). Species with a replicated gene (E24's list) keep their labels, all others share one
label shuffle. It sees false species only, so its errors below the species level are lower bounds.

**B. Planted signal** (Wirbel et al. 2024; E25's code). All labels are shuffled, then a signal is planted in 20 species: the
whole species, one module, or as many scattered genes. Each kind is planted at two strengths, the same in every cohort:

| Strength | Abundance scaling | Prevalence shift | Median AUROC deviation of the planted genes |
|---|---|---|---|
| moderate (E25) | 2 | 0.2 | 0.03 to 0.07 (measured) |
| **strong (new)** | **5** | **0.3** | 0.04 to 0.11 (predicted) |
| *real replicated genes* | | | *0.04 to 0.13 (measured)* |

*Why this setting.* It is the strongest one in the paper's grid (scaling 1 to 20, shift 0 to 0.3) with a scaling below 10,
the range the authors call most realistic. The prediction is a rough one from E25's saved effects, with no new run (*derived here*):

$$
\mathrm{AUROC} - \frac{1}{2} = \frac{p_1 - p_0}{2} + p_1 p_0 \left( \theta - \frac{1}{2} \right)
$$

Here $p_1, p_0$ are the shares of non-zero samples in the two groups, and $\theta$ is the probability that a non-zero value of
the first group exceeds one of the second. The shift scales the first term; the scaling raises $\theta$ (log-normal values assumed).

**0. Nothing planted.** All labels shuffled. A method must also hold here: BH inside each species does not (E25: 0.998).

**Cells.** A *cell* is one kind of data: A, the six of B (3 kinds × 2 strengths), and 0.

**Shuffles: 200 lists per cohort and cell,** the project's shuffles 1 to 200. In E25 the FDP of the tree varied between lists
with an SD of up to 0.27 (YachidaS_2019), so 200 lists give one cohort's mean an SE of at most 0.02 (48 lists: 0.04). For averages
over cohorts 100 would do; 200 protects the single cohort from an unusual draw, as in WirbelJ_2018.

## Cohorts
- **Development (5):** JoS_2022, WirbelJ_2018, YachidaS_2019, YuJ_2015, ZellerG_2014. Cells A, B and 0.
- **Confirmation, planted signal (11):** the other cohorts of `COHORTS` without JieZ_2017, which defines the units. Cells B
  and 0. All labels are shuffled, so confounded real labels do not matter. The two MetaCardis cohorts come from one study
  and are averaged into one, which leaves **10 independent values**.
- **Confirmation, real signal (2):** FengQ_2015 and DuruIC_2024. Cell A.

No cell may be computed on a confirmation cohort before stage 4. File sizes, runtimes, gene matching, the fit of the units
and the number of eligible species may be checked.

## What can be claimed, and from what
**The formal claim is about planted signal only.** Design A needs a list of replicated genes. Outside the development
cohorts only FengQ_2015 and DuruIC_2024 have one (WallenZD_2022 and NishiwakiH_2024 have no replicated gene in E24;
BoktorJC_2023 and VogtmannE_2016 have too few discoveries). Two cohorts allow no test, and these two are weak evidence:
- E24 already scored BH, the tree and SAL there. Recall was 0.10 (BH) and 0.09 (tree) in FengQ_2015, 0.14 and 0.00 in DuruIC_2024.
- They are not independent of development: each served as a reference for the other cohorts' lists, and the reverse.

So real signal can **support** the claim but not confirm it. It counts as support only if both hold:
1. *Development:* mean recall in A is higher than that of the tree and of the filter.
2. *The two held-out cohorts:* in each, the FDR is at most 0.10 at all five levels; and the mean recall over the two is
   higher than that of the tree and of the filter.

## Decision rule (fixed now)
Every method runs at nominal q = 0.10. *Recall in B* = mean over the six cells of B with equal weight, one value per cohort.

**Validity of a new method:** in every cell and at each of the five levels, the mean FDP over the cohorts is at most 0.10. This is
stricter than E25's reading rule (0.10 + 2 SE), so a method cannot buy recall with error inside the margin. Baselines are read by E25's rule.

**From development to confirmation.** At most one new method goes on. It must
1. be valid in all eight cells;
2. have a recall in B of at least 1.10 times that of the tree **and** of the filter;
3. have a recall of at least 0.90 times that of each of them in every single cell of A and B.

If several qualify, the one with the highest recall in B goes on. Five cohorts cannot give p < 0.05 in a two-sided sign-flip
test (smallest p: 0.0625), so no test is made here.

**In confirmation, a new method beats both** if, over the 10 values,
1. it is valid in all seven cells (B and 0);
2. its recall in B is at least 1.10 times that of the tree and of the filter, and the exact two-sided sign-flip test gives p < 0.05
   for **both** comparisons (no correction for two tests is needed, because both must pass);
3. its recall is at least 0.90 times that of each of them in every cell of B.

The test is published; the two margins are *ours*. They only add conditions to it, so they cannot create a success. A baseline
that turns out not to hold stays in the comparison, and its failure is reported.

| Outcome | What the report may say |
|---|---|
| Passes, real signal supports it | It controls the error at five levels and finds more than both **with planted signal** (11 cohorts); real signal points the same way (7 cohorts, two diseases) |
| Passes, real signal does not | The same for planted signal only, with the result for real signal in the same sentence |
| Fails, or none qualified in development | **No new method beats both.** The report recommends one of the two repairs and says when the other is better |

A method that only equals the better repair everywhere has not beaten both. It is described, not counted as a success.

## Stages
1. **Extend the design.** Add the strong signal, cell 0 as a scored cell, 200 lists, and the seeds of the new cohorts. Fit the units for the
   genes of the 13 confirmation cohorts into a new file; E25's file stays as it is. *Checks before any method is scored:*
   - E25's numbers are reproduced on its own 48 lists;
   - the strong signal has a larger median AUROC deviation than the moderate one in every kind, and no median above 0.13;
   - unplanted genes: the share with p ≤ 0.01, divided by 0.01, is between 0.80 and 1.20 in every cohort;
   - 20 eligible species in every cohort, and the share of genes that JieZ_2017 holds.
   For confirmation cohorts the second and third check run at the start of stage 4. A confirmation cohort that fails the third or
   fourth is left out before any method is scored on it. Fewer than 8 values left: stop and ask.
2. **Baseline table.** The eleven methods of E25 on the development cohorts, all eight cells.
3. **Develop.** Search the literature first and record it. Then **at most 3 candidates**; every setting that is scored counts as
   one. A candidate is a published method not yet scored, or one change to the tree or to the filter. Each needs, before it is scored:
   a written reason based on stage 2, its assumptions, and a cited guarantee or the label *empirical*. A toy may reject a
   candidate; it cannot support one. A candidate sees only the abundances, the labels and the species names of the tested
   cohort. It never sees JieZ_2017's units, because they define the error.
4. **Freeze, then confirm once.** Write the chosen method, its settings and this decision rule into the log. Then run the 13
   confirmation cohorts once: the new method, the tree, the filter, BH and SAL. If no candidate qualified, run the same
   without a new method. The question is then whether the tree and the filter hold at all five levels in new cohorts.
5. **Report** (below).

*Sensitivities of the confirmation, never deciding:* units from QinJ_2012 (that cohort left out), average linkage, only genes the
reference holds, strict false units, the MetaCardis cohorts counted separately, each strength alone.

*Runtime,* from E25's logs (0.7 s per list with 9 processes, up to twice that in large cohorts; five cohorts at once): about 1 hour
for stage 2 and 1 to 2 hours for stage 4, plus the units and p-values. Pilot on one cohort first.

## Rules
- No choice of q per method from its measured error.
- Levels, metrics, cells, cohorts, margins and the number of candidates do not change after stage 1. A flaw found later is reported as a finding.
- Report every candidate and setting that was scored, also the unsuccessful ones.
- A failed check stops the stage until it is explained.
- Long jobs: `experiments.run_limited`, at most 48 cores, saved per cohort so they can resume.
- No commits, no pushes, no deleted outputs, no edits to earlier log entries. New code follows the layout and test rules of `CLAUDE.md`.
- Stop and ask only if finishing needs new data, a change of anything fixed here, or more than 48 cores.

## Deliverables
- A log entry for each stage, written when the stage ends, with deviations.
- Code in `experiments/` and `methods/` with brute-force unit tests; outputs in `outputs/3_test/E26_<name>/`.
- Two main figures: error at the five levels per method; recall per cell for the new method, the tree and the filter.
- `docs/report_signal_level_error.md`, at most 2 pages, for the user and their thesis advisor: the question, the answer in the wording of
  the outcome table, the evidence, what was not shown, and one recommended next step.
