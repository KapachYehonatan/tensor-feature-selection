# Goal 1: define the problem, before any method

This file is the brief for an autonomous run. By starting the run the user approves the stages below, so the "wait for
approval" stops in `CLAUDE.md` and the skills do not apply to them. Everything else in `CLAUDE.md` still applies.

**Outcome:** a formal problem statement, a small set of metrics that follow from it, and evidence of where current methods
fail on them. **No new method is proposed, sketched or tuned in this run.** Methods come in goal 2
(`docs/goal_signal_level_error.md`), after the user approves the definitions.

## Why
"BH reports redundant discoveries" and "BH inflates false discoveries" have both been used as the motivation of this
thesis, without a definition of a discovery or of redundancy. The definitions decide which method looks best, so they
must be fixed first, and for reasons that do not depend on which method they favour.

## Starting point: a proposal to test, not a conclusion
**Setting.** Genes $g = 1, \dots, d$, each with a null hypothesis (no association with $y$); a method reports a set $R$.

**Level.** A level $s$ is a partition of the genes that says which genes count as the same finding. Levels are nested,
from single genes (finest) to species (coarsest) or beyond. A unit of level $s$ is reported if it holds a reported gene,
and false if it is reported and holds no associated gene. This is group FDR (Barber & Ramdas 2017), read at many levels
instead of one or two (Katsevich & Sabatti 2019).

**Error at level $s$.** $R_s$ = number of reported units, $V_s$ = number of false ones, $\mathrm{FDP}_s = V_s / R_s$ and
$\mathrm{FDR}_s$ its mean. The result is a curve over $s$, not one number.

**Redundancy at level $s$.** The number of reported genes per reported unit, $\lvert R \rvert / R_s$.

**The link** (*derived here*, plain algebra). With $V$ the number of reported genes in false units:

$$
\mathrm{FDP}_s = \frac{V}{\lvert R \rvert} \cdot \frac{\lvert R \rvert / R_s}{V / V_s}
$$

So the error at level $s$ is the share of genes in false units, times the redundancy of the whole list, divided by the
redundancy of its false part. Redundancy alone does no harm. The error grows when true findings are repeated more often
than false ones.

**First evidence** (*empirical*; saved tables of the look "Is BH's 10% also 10% of the reported species?", BH at q = 0.10,
medians over 5 cohorts). Counted in design A, which is constructed data: 7% of the genes, 18% of the correlation clusters
and 70% of the species are false. These are not estimates for the real lists. The clusters are SAL's own, so the middle
value is only an indication.

## Questions to settle
1. **When are two genes the same finding?** Compare at least these:
   - *similarity:* they rise and fall together (correlation; needs no labels);
   - *conditional:* the second adds nothing about $y$ once the first is known (needs labels);
   - *biological:* same species, same function, neighbours on the genome.
   Similarity is not transitive (A like B, B like C, A unlike C), so say how it becomes a partition.
2. **Which family of levels?** What does the index $s$ mean to a reader, and is it comparable across species and cohorts?
   Where does it come from, so that it is not the clustering a method uses on the same data?
3. **Which error?** FDR at every level, the worst level, or a few chosen in advance? Mean FDP, or also its tail?
   What is lost by asking for control at all levels?
4. **Which power goes with it?** It must not reward long, scattered lists (species recall did: a random list got 0.99)
   and must not weight genes by correlation (this favoured SAL; log, 2026-12-22).
5. **Is redundancy a goal of its own,** or only the cause of the error at coarser levels? If it is a goal, state what a
   reader loses when a list is redundant but its error is controlled at every level.

## Estimates: say where every error number comes from
The truth is unknown on real data. A definition (what we want to know) and its estimator (how we approximate it) are
therefore kept apart, and every reported number names its estimator. None of these is "the FDR of the real list":

| Source | What it gives | What it misses |
|---|---|---|
| All labels shuffled | How often, and how badly, a method errs when nothing is associated; exact | Everything about lists that hold true signals |
| Design A | Counted false units in constructed data | False genes inside the kept species; depends on which species are kept |
| Design B | Counted false units and power, full truth | Whether planted signals resemble real ones |
| Left-out cohort | Share of discoveries that do not repeat in other cohorts | It is not the FDR: a true gene can fail to repeat, and a shared confounder repeats |
| Shuffle plug-in at BH's real cutoff | An error estimate for the real list, at any level | Too high in design A (species 0.89 against a counted 0.69); not for TreeBH |

**New estimators are welcome,** above all one for the real lists of any method at any level. Each one needs: the quantity
it estimates, its assumptions, whether it should err high or low, and a comparison with the counted error in designs A
and B, reported with its bias and spread. A new estimator is labelled *ours*, is shown next to a published one, and does
not decide which method is better.

## Tests every definition must pass
Write the expected value first, then check it on toy data with known truth.
1. **Copies:** adding exact copies of a gene leaves the error at every level above the gene unchanged for the same
   reported units, and raises redundancy in the expected way.
2. **Independence:** if no genes are related, all levels agree with gene-level FDR and redundancy is 1.
3. **Trivial lists:** nothing reported, everything reported, one gene per unit, a random list.
4. **Neutrality:** no definition uses the partition of a compared method on the same data. Report how the ranking of the
   baselines changes under other reasonable choices.
5. **Labels:** if a definition uses the labels, show that this does not make shuffled data look like signal.
6. **Readability:** each headline metric can be explained in one sentence to a microbiologist.

A definition that fails is revised or dropped, and the failure is recorded.

## Stages
1. **Literature.** How do other fields define a discovery and redundancy: genetics (loci, credible sets), imaging (clusters
   against voxels), multi-resolution testing, gene-set analysis? Start from `docs/references.md`; read the sources used.
   State what is known, what is adapted and what is ours. Check whether the link above has been published.
2. **Formal statement.** Answer the five questions with one recommendation each and the best argument against it.
3. **Tests** of the definitions on toy data. Choose at most 3 headline metrics: one for error, one for power, and one
   for redundancy if question 5 says it is needed. The error and power metrics must be published ones.
4. **Freeze** the definitions and metrics in the research log.
5. **Expose the problem.** Only now score existing methods as published: BH, BY, BH inside each species, BH keeping species
   with discoveries in at least 10% of their genes, TreeBH species → gene, TreeBH with SAL and with Random clusters,
   Focused BH, the p-filter. All at nominal q = 0.10, on two designs with known truth:
   - *A:* replicated species keep their real labels, all other species share one label shuffle (in the log);
   - *B:* all labels shuffled, then a signal planted with a published protocol (start from Wirbel et al. 2024, *Genome
     Biology*; read it first) at several levels: whole species, correlated groups defined in another cohort, scattered
     genes. A cannot see errors inside a species, so B is needed. Check that the p-values of unplanted genes are uniform.
   Compare every error estimator used, old or new, with the counted errors of A and B.
6. **Report** (below).

## Rules
- Cohorts: JoS_2022, WirbelJ_2018, YachidaS_2019, YuJ_2015 and ZellerG_2014 only. The other 12 of `COHORTS` are kept for
  goal 2: no method is scored on them. Using one without its labels, to define correlated groups, is allowed; name it.
- Definitions are not changed after stage 4. If stage 5 shows a flaw, report it as a finding.
- "Current methods are fine at this level" is a valid result. So is "a cheap existing method already solves it".
- Label every statement *known*, *derived here*, *conjecture* or *empirical*.
- Long jobs: `experiments.run_limited`, at most 48 cores, a pilot first, saved per cohort.
- No commits, no pushes, no deleted outputs, no edits to earlier log entries.
- Stop and ask only if finishing needs new data, more cohorts or more than 48 cores.

## Deliverables
- `docs/problem_definition.md`, at most 4 pages, for the user and their thesis advisor: the setting, the definitions, why
  these and not the alternatives, the metrics, one figure of error against level for the existing methods, where they
  fail and where they do not, and **the claim a new method would have to prove**, in one sentence.
- Log entries per stage; new symbols in `docs/stages/notation.md`; literature in `docs/references.md`.
- Code in `experiments/` and `evaluation/` with brute-force unit tests; outputs in `outputs/3_test/<step>/`.
- A list of what must change in goal 2's brief. Do not edit that brief.
