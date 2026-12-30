# What counts as one discovery, and how to count the false ones

**Question.** A method tests 560,000 to 920,000 genes of gut bacteria for association with a disease and promises that at most 10% of the genes it reports are false. Readers do not read genes. They read species ("*F. nucleatum* is enriched") and groups of genes that rise and fall together. What does the 10% mean for them?

**Why it can fail.** Suppose a list holds 1,000 genes: 900 true ones from 3 species, and 100 false ones spread over 60 other species. Of the genes, 10% are false. Of the 63 species named, 60 are false: 95%. The true genes pile up in a few species, the false ones scatter.

## 1. Definitions
**Setting.** A cohort has $d$ genes, each in one species. Gene $g$ has the null hypothesis "its abundance is not associated with the disease". A method returns a list $R$ of genes, $V$ of them false.

**Level.** A level $s$ is a partition of the genes into units, fixed without the tested data. We use five, from fine to coarse:

| Level | One unit is |
|---|---|
| gene | one gene |
| $r = 0.9$, $0.7$, $0.5$ | genes of one species of which **every two** correlate at least $r$ (Spearman) in another cohort |
| species | all genes of one species |

The other cohort is JieZ_2017 (385 samples, disease labels unused); the units come from complete-linkage clustering. The 8 to 28% of genes it does not hold stay single below the species level.

**One discovery** at level $s$ is one unit that holds at least one reported gene. $R_s$ is their number. It is **false** if none of its genes is associated (*known*: Barber & Ramdas 2017); $V_s$ is the number of false ones, and

$$
\mathrm{FDP}_s = \frac{V_s}{\max(R_s, 1)}, \qquad \mathrm{FDR}_s = E[\mathrm{FDP}_s]
$$

**Redundancy** at level $s$ is $\lvert R \rvert / R_s$, the reported genes per discovery. It links the error of genes to the error of units:

$$
\mathrm{FDP}_s = \mathrm{FDP}_{\mathrm{gene}} \cdot \frac{\lvert R \rvert}{R_s} \cdot \frac{V_s}{V}
$$

In the example: $0.10 \cdot (1000 / 63) \cdot (60 / 100) = 0.95$. The approximate form, without the last factor, is published (Katsevich & Sabatti 2019). The exact form and the bound $\mathrm{FDP}_s \le \mathrm{FDP}_{\mathrm{gene}} \cdot \lvert R \rvert / R_s$ are *derived here*, in one line of algebra. So redundancy is not an error in itself. It is what lets a correct gene error hide a wrong unit error.

## 2. Why these definitions and not others
Every candidate was put through six tests on toy data before any real method was scored (copies of a gene; independent genes; trivial lists; neutrality; shuffled labels; one plain sentence). The full table is in the research log, E25 stage 3.

| Rejected | Reason |
|---|---|
| Correlation in the tested cohort | favours the methods that cluster on that same correlation |
| "Adds nothing given the other genes" | depends on sample size: a block of 8 equal genes gives 1 finding at $n = 120$ and 8 at $n = 2000$ |
| Protein domains | not a partition; 33% of the genes have none |
| Chained clusters (A like B, B like C) | puts genes together that correlate at only 0.29 |
| Recall of species | a random list of genes scores 0.996 |

**Kept with a known weakness.** *Species*: its error rises even when the genes of a species are unrelated, so it measures what readers name, not redundancy. *Gene recall*: copies of a gene count, so large genomes weigh more.

## 3. Metrics
1. **Error:** $\mathrm{FDR}_s$ at the five levels, summarised by the **largest**. *Whichever way you read the list, as genes, groups of genes or species, at most this share of what you name has nothing to do with the disease.*
2. **Power:** gene recall. *The share of the truly associated genes that the list contains.*

A level **holds** if the mean over the cohorts is at most 0.10 plus two standard errors. Power is compared only among methods whose five levels all hold. Redundancy is not a third goal: if the error holds at every level, grouping the list for display costs nothing.

## 4. The test
Eleven methods, all at nominal $q = 0.10$ with exact Mann-Whitney p-values, on five cohorts (JoS_2022, WirbelJ_2018, YachidaS_2019, YuJ_2015, ZellerG_2014). Two designs in which the false genes are known and can be counted:
- **A, real signal.** The 19 to 34 species with a gene that replicates in other cohorts of the same disease keep their data. All other species get shuffled labels. All genes of a kept species count as associated, so the errors below the species level are lower bounds. Power: the share of the replicated genes that is found.
- **B, planted signal** (Wirbel et al. 2024). All labels are shuffled, then a signal is planted in 20 species: in the whole species, in one module (one $r = 0.7$ unit), or in as many scattered genes.

Each cell is a mean over 48 label shuffles, then over the five cohorts. Definitions, metrics and methods were frozen before any score was computed.

## 5. Where existing methods fail, and where they do not
![Error against level](figures/error_by_level.png)

Counted FDR, the largest of the five levels (B: and of the three kinds of signal), and gene recall. *Fails*: cells above the limit, out of 20 (5 levels × 4 signals).

| Method | Largest FDR, A | Largest FDR, B | Fails | Recall, A | Recall, B |
|---|---|---|---|---|---|
| BH | **0.64** | **0.72** | 10 | 0.48 | 0.116 |
| BY | 0.07 | **0.29** | 1 | 0.06 | 0.067 |
| BH inside each species | **0.35** | **0.99** | 20 | 0.66 | 0.290 |
| BH, then only species with 10% of their genes found | 0.06 | 0.04 | 0 | 0.47 | 0.098 |
| TreeBH, species → gene | 0.03 | 0.07 | 0 | 0.37 | 0.118 |
| TreeBH, species → random clusters → gene | 0.03 | 0.05 | 0 | 0.33 | 0.106 |
| TreeBH, species → correlation clusters (SAL) → gene | 0.03 | 0.05 | 0 | 0.16 | 0.076 |
| Focused BH, one gene per species | 0.01 | 0.02 | 0 | 0.00 | 0.000 |
| Focused BH, one gene per SAL cluster | 0.10 | **0.23** | 1 | 0.00 | 0.013 |
| p-filter, gene + species | 0.03 | 0.06 | 0 | 0.33 | 0.110 |
| p-filter, all five levels | 0.02 | 0.01 | 0 | 0.21 | 0.066 |

Focused BH names one gene per unit by design, so its recall is low by construction. All statements here are *empirical*.
- **BH fails above the gene level.** It holds for genes (0.04 to 0.07). For species its error is 0.35 to 0.72. The levels between fail only with planted signals (up to 0.42); with real signal they stay at 0.07 to 0.10, as lower bounds.
- **Published or simple methods already repair this.** TreeBH species → gene holds in all 20 cells and in B loses nothing against BH (recall difference +0.002, SE 0.003).
- **No repair is best everywhere.** With real signal TreeBH finds 0.11 less than BH (SE 0.06), almost all of it in two cohorts. The 10% filter keeps BH's power there, but loses a third of it for scattered genes (0.065 against 0.097), and has no guarantee.
- **Clustering correlated genes does not help.** The tree with SAL clusters does not find more than the plain tree in any cohort, in A or in B (mean of the three kinds).
- **BH inside each species** has an error of 1.0 when nothing is associated: every species spends its own 10%.

The set of methods that hold is the same with another reference cohort (QinJ_2012), average linkage, only genes the reference holds, and the stricter definition of a false unit.

## 6. Estimating the error when the truth is unknown
Estimate minus counted error for BH's lists: range of the mean over the four signals (range of the SD over lists).

| Estimator | Genes | Units, $r = 0.9$ to $0.5$ | Species |
|---|---|---|---|
| Shuffle plug-in (SAM, published) | +0.01 to +0.04 (0.05–0.07) | +0.05 to +0.13 (0.06–0.32) | +0.09 to +0.22 (0.11–0.24) |
| MAYU (proteomics, published; adapted) | −0.01 to +0.02 (0.05–0.07) | −0.08 to +0.03 (0.06–0.24) | −0.11 to −0.02 (0.12–0.16) |
| Held-out units (*ours*, exploratory) | +0.04 to +0.24 (0.06–0.37) | +0.08 to +0.33 (0.08–0.42) | +0.02 to +0.21 (0.23–0.32) |
| All labels shuffled (the usual null check) | −0.03 to 0.00 (0.05–0.07) | −0.34 to −0.04 (0.06–0.39) | **−0.71 to −0.27** (0.11–0.33) |

The usual null check misses the problem completely: with nothing associated BH's error is 0.03 at every level. On the real lists of the five cohorts, which name 127 species on average, BH's estimated share of false species is 0.44 by MAYU, which erred low above, and 0.76 by the plug-in, which erred high. No estimator is precise enough for a single list, and none was used to compare methods.

## 7. Limits
Five cohorts, two diseases. The planted signals are weaker than the replicated real ones, so recall in B is low for every method. In JoS_2022 the replicated genes are hardly visible (recall 0.005 for BH). WirbelJ_2018's shuffles were unusually quiet; a rerun on 48 others changed no method's verdict. TreeBH's published guarantee does not cover the units between species and gene; there its control is only an observation (largest cohort mean 0.14, at $r = 0.7$). *Conjecture*: the same holds in other cohorts.

## 8. What a new method would have to prove
No new method is needed to control the error at the levels people read: TreeBH species → gene already does. What is missing is one method that does well on every kind of signal. The room is small: the better of the two repairs already reaches BH's own recall in each design (A: 0.47 against 0.48 with the filter; B: 0.118 against 0.116 with the tree).

**Update (E26, 2026-12-23).** This no longer stands in full. With a stronger planted signal in ten new cohorts, both repairs exceed the limit when whole modules are associated (FDR at r = 0.7: 0.21 for TreeBH species → gene, 0.15 for the 10% filter). See `docs/report_signal_level_error.md`.

**The claim:** at nominal $q = 0.10$, the new method keeps the FDR at or below 10% at all five levels in both designs, and finds a larger share of the associated genes than both TreeBH species → gene and BH with the 10% species filter, with real and with planted signal.
