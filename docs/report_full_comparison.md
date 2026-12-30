# BH, BH + 10% filter, TreeBH and TreeBH + SAL: one combined comparison (E27)

**Answer.** TreeBH is the best overall choice of the four. It keeps the error below 10% at every level we count, and at equal error it finds the most true genes and genomic windows with planted signal. SAL makes TreeBH stricter: fewer false discoveries, but also fewer true ones, and no less redundant lists. SAL helps only when the signal sits in scattered genes. BH must not be used to claim species: more than half of its reported species are false.

The study is descriptive. All cohorts had been used before, so nothing here is a confirmation.

## What was compared
Every method starts from the same Mann-Whitney p-values, at nominal $q = 0.10$, and returns a list of genes. We count that list at four levels:
- **gene;**
- **genomic window:** the genes of one species within 10 neighbouring positions on the genome (`block` in the tables);
- **protein domain:** the genes of one species that share a part of their protein, a Pfam domain (`domain` in the tables);
- **species.**

A unit is reported if one of its genes is reported, and false if none of its genes is truly associated. Windows and protein domains come from genome and protein databases, so no method was built on them. They give nearly the same picture as genes, so the figures show only genes and species.

| Scenario | Data | What it gives |
|---|---|---|
| A. Planted signal | shuffled labels, signal added to 20 species; 15 cohorts, 999 shuffles | FDR and power, counted |
| B. Real against shuffled | each method runs on the real labels ($RP$ units reported), then on shuffled labels alone ($SP$ reported); 17 cohorts, 999 shuffles | $RP - SP$, the discoveries beyond chance; $SP / RP$, **not** an FDR estimate |
| C. Leave one cohort out | real labels, scored against genes that replicate in the other cohorts of the disease; 5 colorectal cancer cohorts | power; share of unconfirmed discoveries |

## Results

| Level | Method | A: FDR (highest) | A: power | B: $SP / RP$ | B: $RP - SP$ | C: unconfirmed | C: power |
|---|---|---|---|---|---|---|---|
| Gene | BH | 0.07 (0.08) | 0.23 | 0.0009 | 71,128 | 0.94 | 0.59 |
| | BH + 10% filter | 0.03 (0.03) | 0.19 | 0.0009 | 59,218 | 0.92 | 0.59 |
| | TreeBH | 0.04 (0.07) | 0.23 | 0.0007 | 30,574 | 0.90 | 0.56 |
| | TreeBH + SAL | 0.02 (0.02) | 0.19 | 0.0001 | 12,601 | 0.66 | 0.26 |
| Genomic window | BH | 0.09 (**0.13**) | 0.27 | 0.0010 | 33,669 | 0.92 | 0.59 |
| | BH + 10% filter | 0.03 (0.04) | 0.22 | 0.0011 | 28,722 | 0.90 | 0.59 |
| | TreeBH | 0.03 (0.05) | 0.26 | 0.0006 | 14,981 | 0.87 | 0.55 |
| | TreeBH + SAL | 0.01 (0.02) | 0.22 | 0.0001 | 4,131 | 0.67 | 0.21 |
| Species | BH | **0.56** (**0.79**) | 0.47 | 0.0037 | 148 (too high) | 0.87 | 0.59 |
| | BH + 10% filter | 0.04 (0.09) | 0.15 | 0.0007 | 41 | 0.65 | 0.41 |
| | TreeBH | 0.03 (0.03) | 0.31 | 0.0012 | 26 | 0.65 | 0.33 |
| | TreeBH + SAL | 0.05 (0.05) | 0.29 | 0.0013 | 33 | 0.80 | 0.20 |

A and C are means over cohorts, B is the median. "Highest" is the worst of the six kinds of planted signal; bold means above 0.10. Protein domains behave like genes and are in `summary.csv`.

![Planted signal](../outputs/3_test/E27_full_comparison/figures/2_planted_signal.png)

One dot is one cohort (mean of moderate and strong signal); up and to the left is better. Overlapping ellipses do not mean equal methods: cohorts differ a lot in power, which stretches every ellipse. For modules, TreeBH + SAL has less power than TreeBH in all 15 cohorts.

**1. BH is safe for genes, not for species.** False genes are few but spread over many species. With planted signal, a list holds about 34 species, of which 72% are false.

**2. SAL lowers both error and power.** With planted signal its gene FDR is 0.02 against 0.04 for TreeBH, and its power 0.19 against 0.23. This is not only a matter of strictness. At the same counted FDR of 0.05, TreeBH finds more true genes (0.24 against 0.22) and windows (0.28 against 0.25), in all 15 cohorts.

**3. SAL helps when the signal is scattered.** At an FDR of 0.05:

| Signal | TreeBH: gene power | TreeBH + SAL: gene power |
|---|---|---|
| Module of correlated genes | 0.24 | 0.18 |
| Scattered genes | 0.23 | 0.26 |

A module is one cluster, so SAL gives it one vote among many null clusters.

**4. No method gives a less redundant list.** The 20 best genes have a mean absolute correlation of 0.62 to 0.63 with every method, against 0.26 with shuffled labels. Lists hold 2.1 to 2.3 genes per window. SAL uses clusters to decide, but still reports single genes.

![Power against error](../outputs/3_test/E27_full_comparison/figures/5_power_against_error.png)

**At equal list length, planted signal.** The table `cohorts_at_k.csv.gz` also scores only the 1,000 best genes or 10 best species of every list (a shorter list counts as a whole). Among BH's ten best species the FDR is still 0.08 to 0.40 (medians per signal), so its species error does not come only from long lists.

**At equal list length, leave one cohort out.** The figure keeps the k best genes of every method, up to the shortest list in the cohort (always that of TreeBH + SAL), so all methods have the same number of genes at every point. TreeBH + SAL finds the most replicated genes at the end of the panel in four of five cohorts, for example 0.32 against 0.16 for TreeBH in ZellerG_2014, and the fewest in WirbelJ_2018 (0.55 against 0.86). The other three methods nearly coincide. The figure does not show what the longer lists find afterwards: over the whole list, TreeBH + SAL has less power than TreeBH in all five cohorts. For species it has no advantage at equal length.

![Leave one cohort out](../outputs/3_test/E27_full_comparison/figures/4_leave_one_cohort_out.png)

## Do the three scenarios agree?
- **They agree** that SAL finds fewer genes, windows and protein domains than TreeBH (A, B and C), and that its lists hold the smallest share of false (A) or unconfirmed (C) ones there.
- **Only A shows that BH fails for species.** B cannot show it, see below.
- **They disagree on BH and the filter.** With real labels (B, C) both find at least as many genes as TreeBH; with planted signal (A) the filter finds fewer. Real disease signal often covers whole species, which favours them; it is also the one planted signal where the filter beats TreeBH in power. This explanation is a conjecture.
- **For species, C reverses the picture for SAL:** 80% of its species are unconfirmed, against 65% for TreeBH.

## What this does not show
- **C is noisy.** It has 5 cohorts, and SAL's unconfirmed share for genes runs from 0.30 to 0.97. The list of replicated genes is short, so "unconfirmed" does not mean false.
- **C covers colorectal cancer only.** Two Parkinson cohorts were scored as well and then left out, after their results were seen: with two cohorts and few hits they cannot compare methods. Gene power was at most 0.01 for every method in JoS_2022. In DuruIC_2024 it was 0.14 for BH and 0.11 for the filter, and 0 for TreeBH and TreeBH + SAL: TreeBH reported 1,491 genes, all of one species that fewer than two of the other cohorts test, and TreeBH + SAL reported nothing.
- **B counts confounders as signal.** In BoktorJC_2023 and LiJ_2017 there is almost no signal, so their values mean nothing.
- **B does not measure the FDR.** On shuffled labels alone there is no signal, so BH uses a stricter cutoff and reports almost nothing. The false discoveries that real signal lets in are missed. On planted data $SP / RP$ is 0.013 for BH genes, where the true error is 0.108, and RSP is therefore close to 1 for every method. $RP - SP$ is within 25% of the truth for every method and level in the table, except BH species (34 against 10).
- **TreeBH is not safe for every way of grouping genes.** With strong planted modules and correlation clusters as units, its FDR is 0.15 (SAL: 0.08). This agrees with E26.
- **The planted signal may not look like real disease signal.**

## Where to find the rest
All figures are in `outputs/3_test/E27_full_comparison/figures/`, and all values, with standard errors, in `tables/full.csv.gz`. Definitions: `docs/stages/3_test.md`. Checks and predictions: the E27 entries in `docs/research_log.md`.
