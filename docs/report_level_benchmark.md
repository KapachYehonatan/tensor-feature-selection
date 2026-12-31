# TreeBH against flat abundance tables: species, pathways and Pfams (E29)

**Answer.** TreeBH and the standard flat table find different things.
- **TreeBH finds changes in part of a unit:** one species' copy of a pathway, or copies that move in different directions. The flat total misses many of these.
- **The flat table is as good or better when a whole unit shifts weakly.**
- **At pathway level TreeBH's list is not useful by itself.** It reports about 91% of all pathways on real labels, and they replicate hardly more often than randomly chosen ones.
- **SAL and other ways to combine p-values do not change this.**

The study is descriptive. All cohorts had been used before, so nothing here is a confirmation.

## What was compared
A *unit* is one species, one pathway or one Pfam. All methods see the same gene table and the same units, use exact Mann-Whitney tests, and select units by BH at $q = 0.10$.

| Method | P-value of a unit |
|---|---|
| Flat + BH | test of its total abundance |
| TreeBH | Simes over its genes |
| TreeBH-CCT | Cauchy combination over its genes |
| TreeBH-PC | partial conjunction: at least 10% of its genes are associated |
| each TreeBH method + SAL | the same, with correlation clusters between gene and unit |

| Scenario | Data | What it gives |
|---|---|---|
| A. Planted signal | shuffled labels, signal added to 10% of the species, 5% of the pathways or 10% of the Pfams; 12 cohorts, 200 data sets for each of 10 kinds of signal | power and FDR, counted |
| B. Real and shuffled labels | 12 cohorts, 999 shuffles | number of reported units; chance of any report without signal |
| C. Leave one cohort out | 5 colorectal cancer cohorts | share of reported units that replicate |

## Results

**1. Power depends on the kind of signal** (mean over 12 cohorts):

| Level | What changes | Flat | TreeBH | + SAL | CCT | CCT + SAL | PC | PC + SAL |
|---|---|---|---|---|---|---|---|---|
| Species | whole species, moderate | 0.32 | 0.30 | 0.27 | 0.34 | 0.31 | 0.19 | 0.08 |
| Species | whole species, weak | 0.16 | 0.12 | 0.11 | 0.15 | 0.13 | 0.04 | 0.01 |
| Species | low-abundance species, moderate | 0.01 | 0.02 | 0.02 | 0.04 | 0.03 | 0.01 | 0.01 |
| Species | 50 neighbouring genes, moderate | 0.00 | 0.04 | 0.03 | 0.05 | 0.03 | 0.00 | 0.00 |
| Pathway | whole unit, weak | 0.34 | 0.31 | 0.28 | 0.35 | 0.31 | 0.00 | 0.00 |
| Pathway | copy in one species, moderate | 0.02 | 0.17 | 0.15 | 0.20 | 0.17 | 0.00 | 0.00 |
| Pathway | mixed copies, moderate | 0.51 | 0.78 | 0.76 | 0.80 | 0.78 | 0.07 | 0.02 |
| Pfam | whole unit, weak | 0.56 | 0.34 | 0.34 | 0.37 | 0.36 | 0.04 | 0.03 |
| Pfam | copy in one species, moderate | 0.04 | 0.18 | 0.17 | 0.19 | 0.18 | 0.00 | 0.00 |
| Pfam | mixed copies, moderate | 0.67 | 0.83 | 0.82 | 0.84 | 0.84 | 0.34 | 0.33 |

"Mixed copies" means three quarters of a unit's copies move one way and the rest the other. TreeBH beats Flat in all 12 cohorts for the 50-gene, one-copy and mixed scenarios. Flat beats TreeBH in all 12 for weak whole species and weak whole Pfams.

![Planted signal, species](../outputs/3_test/E29_level_benchmark/figures/1_planted_species.png)

![Planted signal, pathways](../outputs/3_test/E29_level_benchmark/figures/2a_planted_pathways.png)

![Planted signal, Pfams](../outputs/3_test/E29_level_benchmark/figures/2b_planted_pfams.png)

One dot is one cohort; up and to the left is better. The FDR counts all reported units (point 2).

![Power against error](../outputs/3_test/E29_level_benchmark/figures/5_power_against_error.png)

Every panel has its own axis ranges, so heights cannot be compared between panels. The order of the methods hardly depends on the counted FDR, with one exception: for whole pathways Flat leads below an FDR of about 0.05 and TreeBH above it. The figures show Flat and the two Simes versions; the values of the CCT and PC methods are in the tables.

**2. The error is controlled, for the hypothesis that each method tests.** Counted over all reported units, the mean FDR is at most 0.10 for every method and scenario. Units that only share changed genes with a planted unit count as true here, because they do hold changed genes. If they are left out of the list, the false share for mixed pathway copies is 0.10 for Flat, 0.16 for TreeBH and 0.21 for CCT + SAL.

**3. TreeBH is not selective for pathways.**

| Share of units | Flat | TreeBH |
|---|---|---|
| Pathways reported on real labels (median cohort) | 0.14 | 0.91 |
| Pathways reported because a species carrying them changed | 0.06 | 0.81 |
| Reported pathways whose total replicates (0.05 for a random list) | 0.18 | 0.05 |

A pathway holds a median of about 930 tested genes, so "at least one gene is associated" is almost always true. This is not a calibration error: with shuffled labels TreeBH reports any pathway in about 3% of the cases.

**4. For species and Pfams TreeBH's list carries information.** Its species replicate about as often as those of Flat (0.31 against 0.28 by totals, 0.46 against 0.36 by genes; random list 0.07 and 0.13). For Pfams it depends on the definition: TreeBH leads by genes (0.50 against 0.30, random 0.26), Flat by totals (0.16 against 0.10, random 0.07).

**5. The way p-values are combined matters less than expected.**
- *CCT* gains up to 0.04 power over Simes at the same q and is no more selective. At the same counted FDR (0.10, without SAL) the gain is at most 0.02 for pathways and Pfams and practically zero for species (−0.003 to 0.004). At species level it reports something in up to 14% of the shuffles, above 10% in 5 of 12 cohorts, because its p-value is approximate; Simes stays below 8%. Simes is therefore the main version here, which also keeps E27 to E29 comparable. This comparison was made after seeing the results.
- *PC* is all or nothing. It reports no pathway in 7 of 12 cohorts and most pathways in four others. It needs many genes that are each clearly significant, so it depends on the sample size.
- *SAL* lowers power slightly or leaves it unchanged.

![Real against shuffled labels](../outputs/3_test/E29_level_benchmark/figures/3_real_against_shuffled.png)

![Leave one cohort out, species](../outputs/3_test/E29_level_benchmark/figures/4a_leave_one_cohort_out_species.png)

The same figure for pathways and Pfams: `4b_leave_one_cohort_out_pathways.png` and `4c_leave_one_cohort_out_pfams.png`. A unit is true here if its total abundance replicates in the other cohorts, which favours Flat, because Flat tests that total. The marker is the end of the list at q = 0.10; the thin line after it only shows the ranking.

For lists of equal length, Flat ranks pathways better by totals: among the 100 best pathways it finds 0.50 to 0.83 of the replicated ones, TreeBH 0.00 to 0.67, and Flat leads in all five cohorts. By genes (tables only) the order can differ: among the 1,000 best Pfams TreeBH finds 0.29 to 0.49 of the replicated ones and Flat 0.14 to 0.31, with TreeBH ahead in four of five cohorts. For pathways the list by genes says little, because 79% of all pathways are on it.

## What this does not show
- **Whole and mixed scenarios cannot be compared with each other:** the first is weak, the second moderate.
- **The pathway and Pfam scenarios are our own.** We found no published benchmark that plants whole pathways or Pfams.
- **After planting, the species table is a sum of genes, not MetaPhlAn** (median correlation per cohort 0.86 to 0.96). B and C use the published tables.
- **C is small:** five cohorts, one disease, and 4 to 35 replicated pathways per cohort. The random-list comparison was added after the run.
- **Low-abundance species stay out of reach** of every method, except in the largest cohort.

## Where to find the rest
Figures: `outputs/3_test/E29_level_benchmark/figures/`; values: `tables/`. Definitions: `docs/stages/3_test.md`. Design, checks and choices: the E29 entries in `docs/research_log.md`.
