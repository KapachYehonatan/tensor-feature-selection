# Stage 3: Test (and its held-out replication)

Each cluster feature $z_k$ of a feature set is tested for association with $y$; stage 4 corrects over the family of
tested columns. Notation: [notation.md](notation.md).

## Test and correction in the folds (E18)
Per outer fold and feature set (the folds of the nested CV in [2_selection.md](2_selection.md)):
1. **Discoveries.** A two-sided asymptotic Mann-Whitney test of every column on the outer training rows (tie and
   continuity corrected, as `scipy.stats.mannwhitneyu`), then BY at $q = 0.10$ over all tested columns.
2. **Held-out evidence.** For each discovery, a one-sided Mann-Whitney p-value on the outer test rows, in the
   direction of its training effect (the sign of $U - n_1 n_0 / 2$ on the training rows). A column constant on the
   test rows is untestable and left out.
3. **Replication rate.** Per cohort, the held-out p-values of the 25 outer folds are pooled into $\hat\pi_1 =
   1 - \hat\pi_0$, with Storey's estimate (Storey 2002)

$$
\hat\pi_0 = \min\left( 1, \frac{\#\{ p > \lambda \}}{(1 - \lambda) M} \right)
$$

at $\lambda = 0.5$, where $M$ is the number of pooled held-out p-values. It is defined only for $M \ge 20$.

**Estimand.** $\hat\pi_1$ estimates, conservatively, the share of discoveries whose effect is non-null on new
samples in the training direction. Under the null, a held-out p-value is uniform, so $\hat\pi_0$ is biased upward
when the alternatives' p-values also exceed $\lambda$ (*known*). $\hat\pi_1$ is therefore a lower bound.
- It is not an FDR estimate. A true but weak effect can fail to replicate on about 150 test rows, and a
  replicated effect can still be a confounded one.
- It favours sets whose discoveries have strong effects. Resolution (raw features per discovered column) is reported
  next to it, so a coarse set that replicates well is not read as better without that cost.

## Global null (E20a)
A pipeline is a feature set, a test and a correction at $q = 0.10$, all on the full data of a cohort
(`experiments/global_null.py`).

**Tests.**
- Mann-Whitney: as above, two-sided, asymptotic, tie and continuity corrected.
- Pooled t: the Student two-sample statistic $t_k$ with pooled variance ([2_selection.md](2_selection.md), "Pooled
  t"), referred to the $t$ distribution with $n - 2$ degrees of freedom, two-sided, as
  `scipy.stats.ttest_ind(equal_var=True)`. A column with zero pooled variance gets $t_k = 0$, so $p_k = 1$. The
  reference distribution assumes near-normal columns; our columns are mostly zeros, so its calibration is part of
  what E20a checks.

**Corrections.**
- BH (Benjamini & Hochberg 1995): reject the $k$ smallest p-values for the largest $k$ with $p_{(k)} \le q k / m$.
  FDR $\le q$ under independence or positive regression dependence (PRDS) of the null p-values (*known*).
- BY (Benjamini & Yekutieli 2001): BH at $q / H_m$, $H_m = \sum_{i=1}^{m} 1/i$; FDR $\le q$ under any dependence
  (*known*).

The runs of E20a also held a hierarchical BH on four trees (H-FDR). It was dropped on 2026-12-15 and replaced by the
grouped testing of E20b (below); the old definition is in git (b8ceb76).

**The global null.** The labels are permuted ($B = 999$ class-preserving permutations, the cached protocol of
`label_permutations(y, "<cohort>/full_data", 999, 42)`). Partitions and the prevalence filter use no labels, so every
column of every feature set is independent of the permuted $y$ and null. A discovery is any rejected column,
and every discovery is false: $\mathrm{FDP}_b = \mathbf{1}(R_b \ge 1)$ on permutation $b$, so

$$
\mathrm{FDR} = P(R \ge 1)
$$

estimated per cohort $c$ by $\hat P_c = \#\{ b : R_b \ge 1 \} / B$ (binomial SE 0.0095 at 0.10).

**Tail calibration.** For thresholds $t \in \{10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}\}$,

$$
\kappa(t) = \frac{\sum_b \#\{ k : p_k^{(b)} \le t \}}{B \, m \, t}
$$

per feature set, test and column prevalence stratum (non-zero in under 10%, 10–50%, at least 50% of samples).
Uniform null p-values give $\kappa(t) = 1$; discrete (conservative) p-values give $\kappa(t) < 1$; $\kappa(t) > 1$
means too many small p-values. It separates the two causes of a failure: miscalibrated p-values ($\kappa > 1$) or
dependence ($\kappa \le 1$ while the procedure exceeds its level).

**Tail counts per permutation** (amendment before the full run with the exact tests, 2026-12-14). Let
$N_b(t) = \#\{ k : p_k^{(b)} \le t \}$ on permutation $b$. Then $\kappa(t) = \bar N(t) / (m t)$, with
$\mathrm{SE} = \mathrm{SD}_b(N_b(t)) / \left( \sqrt{B} \, m t \right)$ since the permutations are drawn independently.
Valid p-values give $E\,\bar N(t) \le m t$ whatever the dependence (*derived here*: linearity of expectation), so the
pooled QQ-plot and κ cannot show dependence, only miscalibration; dependence shows in the spread of $N_b(t)$, which is
read through the size of the false rejections (below). `tail_dispersion.csv` holds the mean and variance of $N_b(t)$
and κ with its SE per cohort, set, test and threshold.

**Tail rule** (fixed before the run; `tail_validity.csv`). Per set, test and threshold, a cohort exceeds if
$\kappa(t) > 1 + 2\,\mathrm{SE}$ (all columns), counted only where the expected total $B m t$ is at least 100. A test's
p-values pass on a feature set if at most 1 of the cohorts exceeds at every threshold. This replaces "QQ curves on or
below the diagonal" in the success test of the exact tests (below): the pilot showed that even exact p-values deviate
from the diagonal by permutation noise, which dependence makes large.

**Decision rule** (fixed before the run). Per pipeline, $\bar P$ is the mean of $\hat P_c$ over the 15 cohorts and SE
the SD over cohorts divided by $\sqrt{15}$. The pipeline holds its level if $\bar P \le q + 2\,\mathrm{SE}$ and at most
1 of the 15 cohorts has $\hat P_c > 0.119$ ($q$ + 2 binomial SE); otherwise it fails. κ is read descriptively.

**Size of the false rejections** (amendment before the full run). Dependence need not raise $P(R \ge 1)$; it can make
false rejections come in clumps. Under the global null $V_b = R_b$, and two shares make feature sets of different
sizes comparable:
- $V_b / m$: false rejections over the columns of the feature set;
- $V^{\mathrm{raw}}_b / p$: the raw features inside the rejected columns over the cohort's $p$ raw features after the
  prevalence filter, the same denominator for every set.

Reported per cohort × pipeline: the means of both shares and $P(R \ge 10)$; the survival curves
$P(V/m \ge x)$ and $P(V^{\mathrm{raw}}/p \ge x)$ pooled over cohorts (BH). Claim test, fixed before the run: each
other feature set against Identity on the mean of $V^{\mathrm{raw}}/p$, per test × correction, by paired sign-flip
tests over the cohorts with Westfall–Young adjustment; "fewer false rejections" means adjusted $p < 0.05$ and a lower
mean.

**How often × how large** (`how_often_how_large.csv`; added after run 3 as the reading of the claim test, so
descriptive). Since $V^{\mathrm{raw}}_b = 0$ when $R_b = 0$, the mean false-rejection share of cohort $c$ splits
exactly into how often false rejections happen and how large they are when they do:

$$
\frac{1}{B} \sum_b \frac{V^{\mathrm{raw}}_b}{p} = \hat P_c \, L_c
$$

where $\hat P_c$ is the share of permutations with $R_b \ge 1$ (the FDR under the global null) and $L_c$ is the mean of
$V^{\mathrm{raw}}_b / p$ over those permutations. Dependence acts on both: it lowers $\hat P_c$ below $q$ and raises
$L_c$ (the survival curves above). Each part is compared with Identity as a per-cohort ratio under the same test and
correction.

**Reference: independent columns.** With $m$ independent uniform null p-values, the number
of BH rejections at level $q$ has the exact law (Finner & Roters 2002, from memory; checked by simulation and by hand
for $m = 2$ in `tests/test_correction.py`)

$$
P(R = k) = (1 - q) \binom{m}{k} \left( \frac{k q}{m} \right)^k \left( 1 - \frac{k q}{m} \right)^{m - k - 1}
$$

so $P(R \ge 1) = q$ (Simes) and $P(R \ge k)$ falls about 4–5-fold per extra rejection at $q = 0.10$ (0.10, 0.018,
0.003, 0.0007 for $k = 1, \dots, 4$), whatever $m$. The survival of $V/m$ is therefore flat at $q$ up to $1/m$ and then
a near-vertical cliff: it is not uniform and has no diagonal like a QQ-plot. The distance by which a set's curve in
`false_rejection_tail_<test>.png` extends to the right of $1/m$ is the effect of dependence; the start below $q$ is the
effect of discrete p-values and positive dependence. The law (`evaluation/correction.py: bh_null_count`) gives the
reference of the burst size in E20b; it is no longer drawn (2026-12-15).

The JER bound (Blanchard, Neuvial & Roquain 2020) was also computed on every discovery set. It was too loose for our use
and was removed on 2026-12-16 (research log).

## Exact permutation tests for sparse columns (method proposal, 2026-12-14)
**Why.** The asymptotic Mann-Whitney p-values are too small in the far tail for sparse columns in unbalanced cohorts
(E20a; research log, "Why the E20a QQ-plots drift"): the split of a column's few non-zero samples between the classes
is hypergeometric and skewed, while the normal approximation is symmetric. Two tests replace the approximation by the
exact permutation null (`methods/statistical_tests.py`: `mann_whitney_exact`, `two_part_exact`).

**Exact null of a sparse column** (*known*: the conditional permutation null of the rank sum given the ties, Klotz 1966,
Streitberg & Röhmel 1986; the split by the number of non-zero cases with hypergeometric weights is that of
`wilcox.manyzeros.exact` in R's `choplump`, Fay; see `docs/references.md`. Checked by enumeration of every label vector
in `tests/test_statistical_tests.py`, and against the shift algorithm on 45 columns with $n$ = 125–196: relative
difference at most $1.3 \times 10^{-13}$, p-values down to $10^{-25}$). Specific to this project: the tables shared by
all columns and label vectors of a cohort. Let column $z_k$ have $\nu_k$ non-zero samples with no ties among them, rank
them $1, \dots, \nu_k$, and let $J_k$ be the number of cases among them and $Q_k$ the sum of the cases' ranks (tied
non-zeros: below). Under class-preserving label permutations, $J_k$ is hypergeometric,

$$
\eta_\nu(a) = P(J_k = a) = \frac{\binom{\nu}{a} \binom{n - \nu}{n_1 - a}}{\binom{n}{n_1}}
$$

and, given $J_k = a$, the non-zero cases are a uniform $a$-subset of the non-zeros, so

$$
P(Q_k = v \mid J_k = a) = \frac{N_\nu(a, v)}{\binom{\nu}{a}}
$$

where $N_\nu(a, v)$, the number of $a$-subsets of $\{1, \dots, \nu\}$ with sum $v$, follows

$$
N_\nu(a, v) = N_{\nu - 1}(a, v) + N_{\nu - 1}(a - 1, v - \nu)
$$

The tables of $(J_k, Q_k)$ are built once per cohort, for every $\nu \le \nu_{\max} = 200$; every column and label
vector then needs only $J_k$ and $Q_k$, two sparse products, and a lookup.

**Tied non-zeros** (*empirical*, share of the columns with $\nu_k \le \nu_{\max}$: median over cohorts 0.13–0.25%
depending on the feature set, at most 0.7%; none in Bacteria collapse).
- Mann-Whitney: tied non-zeros get their midrank, so $Q_k$ sums midranks. Its null then depends on the column's tie
  pattern, so $N_\nu(a, v)$ is replaced by the number of $a$-subsets of the column's own midranks with sum $v$, from the
  same recursion run over those midranks (the shift algorithm, *known*: Streitberg & Röhmel 1986). Columns with the same
  pattern share the result.
- Two-part test: ties are broken by sample order, a rule that does not use $y$, so the shared tables apply.

**Exact Mann-Whitney.** With the zeros at their midrank $(n - \nu_k + 1) / 2$ and the non-zeros above them, the case
rank sum is

$$
2 W_k = (n_1 - J_k)(n - \nu_k + 1) + 2 (n - \nu_k) J_k + 2 Q_k
$$

and the two-sided p-value is $P\left( \lvert W - n_1 (n + 1) / 2 \rvert \ge \lvert W_k - n_1 (n + 1) / 2 \rvert \right)$
under the exact null of $(J, Q)$. The distance from the mean is symmetric in the two classes; it differs from doubling
one tail when the null is skewed (unbalanced cohorts).

This is the test of `wilcox_test(distribution = "exact")` in R's `coin`: same midranks, same null, same two-sided rule.
Checked on 336 tests of real columns (`scripts/compare_with_coin.py`; LiJ_2017, WirbelJ_2018, WallenZD_2022, 160 of
them with tied non-zeros, $\nu$ = 10–200): relative difference at most $8.4 \times 10^{-13}$, p-values down to
$5 \times 10^{-17}$. On the same columns the asymptotic p-value is off by a factor of up to 393. Three `coin` values
are fixed in the unit tests.

Relation to scipy 1.18 (`mannwhitneyu`, checked 2026-12-14):
`method="exact"` uses the null law of $U$ for distinct ranks (no ties), so with tied zeros it refers the midrank $U$ to
the wrong law; `method="auto"` uses it only without ties; `PermutationMethod` is the right null but enumerates only
when $\binom{n}{n_1} \le 9{,}999$, else Monte Carlo (p-values no smaller than about $10^{-4}$), and doubles the smaller
tail. On a column with 8 non-zeros, all in the controls ($n = 196$, $n_1 = 155$): exact here $2.0 \times 10^{-6}$,
doubled tail $4.1 \times 10^{-6}$, scipy exact 0.055, asymptotic $2.2 \times 10^{-8}$. Columns with $\nu_k > \nu_{\max}$ keep the asymptotic test,
whose error there is small (*empirical*: ratio 0.92–1.14 at $p = 10^{-6}$ for $\nu \ge 100$, $n = 724$).

**Exact two-part test.** It tests presence and abundance separately and combines them:
- presence: $p_{1k}$, the two-sided Fisher test of $J_k$, the total of $\eta_\nu(a)$ over the values with
  $\eta_\nu(a) \le \eta_\nu(J_k)(1 + 10^{-7})$ (the tolerance of R's `fisher.test`);
- abundance among the non-zeros: $p_{2k}$, the two-sided exact Wilcoxon test of $Q_k$ given $J_k$, twice the smaller
  tail, at most 1, and $p_{2k} = 1$ if $J_k \in \{0, \nu_k\}$;
- combination: $G_k = -2 \log p_{1k} - 2 \log p_{2k}$, referred to its exact null under $(J, Q)$.

It detects a change in presence, in abundance when present, or both in opposite directions, which Mann-Whitney can
cancel; it gives no single direction. For $\nu_k > \nu_{\max}$, $p_{1k}$ stays exact, $p_{2k}$ uses the normal
approximation (mean $J_k (\nu_k + 1) / 2$, variance $J_k (\nu_k - J_k)(\nu_k + 1) / 12$, continuity 0.5), and $G_k$ is
referred to $\chi^2_4$: $p = p_{1k} p_{2k} \left( 1 - \log(p_{1k} p_{2k}) \right)$. *Derived here:* given $J$, $p_2$ is
a valid p-value, $P(p_2 \le b \mid J) \le b$, and $p_1$ depends on $J$ only, so $P(G \ge c) \le P(\chi^2_4 \ge c)$; the
$\chi^2_4$ reference is valid but conservative (in a small enumeration: smallest p 0.047 against 0.004 exact).

**Guarantee.** For $\nu_k \le \nu_{\max}$ both are permutation p-values of fixed statistics, so $P(p \le t) \le t$ for
every $t$ under exchangeable labels (*known*), whatever the class sizes and ties. Discreteness remains: a column can
never reach a p-value below the probability that all its non-zero samples fall in one class.

**Cost** (*empirical*, 2026-12-14). Tables: about 7 s and 1 GB per cohort ($\nu_{\max} = 200$, $n = 767$). One batch of
100 label vectors on WallenZD_2022 (Identity, 4 threads): about 6 s for either test, against 3 s for the asymptotic
test. Tied non-zeros (Mann-Whitney, 2026-12-15): at most 0.34 s per tie pattern, 456–3,227 patterns per cohort, at most
7.4 CPU-minutes per cohort, once for all label vectors.

## Grouped testing (E20b)
In E20a each feature set tests its own columns, so the sets test different hypotheses. In E20b every gene is tested
once (exact Mann-Whitney; exact two-part test), all methods share those p-values, and a grouping only decides which genes
form a cluster (`experiments/grouped_testing.py`, `methods/correction.py`).

**Setup.** Genes $j = 1, \dots, d$ with p-values $p_j$; clusters $C_1, \dots, C_m$ of sizes $s_k$; $p_{(1)} \le p_{(2)}
\le \dots$ are the sorted p-values of the set named in the text; $q = 0.10$. Groupings: Identity (every gene alone),
signed average linkage r = 0.7, signed Bernoulli-join - bacteria, Bacteria collapse, Gene collapse, and **Random clusters**:
the average-linkage labels shuffled among the genes of each bacterium, so the number and the sizes of the clusters stay
the same and only the membership is random.

**Cluster p-value** (Simes 1986), for $H_k$: no gene of $C_k$ is associated with $y$:

$$
P_k = \min_{1 \le r \le s_k} \frac{s_k \, p_{(r)}}{r}
$$

**TreeBH** (Bogomolov, Peterson, Benjamini & Sabatti 2021, two levels). BH at level $q$ over $P_1, \dots, P_m$ selects
$R$ clusters. Inside each selected cluster, BH at level $q R / m$ keeps its $r_k$ smallest p-values:

$$
r_k = \max \left\{ r : p_{(r)} \le \frac{q R}{m} \, \frac{r}{s_k} \right\}
$$

| Level | Discoveries | Claim | Guarantee (*known*) |
|---|---|---|---|
| Clusters | the $R$ selected clusters | some gene of the cluster is associated | FDR over clusters at most $q$, under PRDS |
| Genes | the $\sum_k r_k$ kept genes | this gene is associated | FDR over genes, averaged over the selected clusters, at most $q$, under PRDS |

**TreeBH 2-level** (2026-12-16): the tree root → bacterium → cluster → gene, for the groupings whose clusters lie inside one
bacterium: average linkage, Bernoulli-join and Random clusters (`tree_bh_2_level`). Identity and the two collapses are the
baselines and have TreeBH only. Bacteria $h = 1, \dots, M$ (163–277 per cohort); bacterium $h$ holds $m_h$ clusters. Its
p-value is Simes over the p-values of *its clusters*, not over its genes (the definition of Bogomolov et al. 2021), with
$P_{(1)} \le P_{(2)} \le \dots$ the sorted cluster p-values of bacterium $h$:

$$
Q_h = \min_{1 \le r \le m_h} \frac{m_h \, P_{(r)}}{r}
$$

Then BH runs from the top down, each time at $q$ times the selected shares of the steps above:

| Step | BH over | Level | Keeps |
|---|---|---|---|
| Bacteria | $Q_1, \dots, Q_M$ | $q$ | $R$ bacteria |
| Clusters, inside each selected bacterium | its $m_h$ values $P_k$ | $q R / M$ | $R_h$ clusters |
| Genes, inside each selected cluster | its $s_k$ values $p_j$ | $q \, (R / M) \, (R_h / m_h)$ | $r_k$ genes |

So the clusters compete inside their bacterium instead of in one list of $m$, and a bacterium counts once however many
clusters it has. *Known* (their Theorem 3): with Simes p-values and the same $q$ at every step, the selective FDR is at most $q$
at each level, under PRDS of the gene p-values. Below the top it is an average over the selected parents, not the FDR of
the pooled list.

Limiting cases and identities (*derived here*, checked on every shuffle or in `tests/test_correction.py`):
- Identity: both levels of TreeBH coincide; it is BH on the genes, and it reproduces E20a's Identity + BH.
- Under the global null all levels of a procedure are wrong in the same shuffles: a selected node has a Simes p-value at
  most the level of the BH inside it, which is the condition for that BH to keep at least one child. So each procedure
  has one error rate per grouping.
- With single-gene clusters, TreeBH 2-level equals TreeBH with the bacteria as clusters (Bacteria collapse).

**Shuffled labels.** $V_b$ is the number of discoveries on shuffle $b$ ($B = 999$), all false; $N$ is the number of
units ($m$ clusters, $d$ genes or $M$ bacteria).
- M1, error rate (primary): $\hat P = \#\{ b : V_b \ge 1 \} / B$.
- M2, false discoveries: the mean of $V_b / N$, and the survival curve $P(V_b / N \ge x)$ pooled over cohorts.
- M3, burst size: the mean number of false discoveries when there is at least one, relative to independent genes,

$$
\mathrm{burst} = \frac{1}{B_0} \, \frac{\sum_b V_b}{\#\{ b : V_b \ge 1 \}}
$$

with $B_0 = (1 - q)^{-2} = 1.235$ (*derived here* from the Finner–Roters law above, large $N$), used
at every level. A value of 1 means no burstiness; 10 identical copies of every gene give about 10. The mean splits exactly: mean $V_b$ = $\hat P \times B_0 \times$ burst.

**Real labels.** Only the number of discoveries is saved (`real_labels.csv`); the truth is unknown.

**Decision rules** (per test, fixed before the run).

| Rule | Metric | Comparison | Passes if |
|---|---|---|---|
| D1, valid | M1, TreeBH | each grouping on its own | mean over cohorts at most 0.10 + 2 SE, and at most 1 of 15 cohorts above 0.119 |
| D2, fewer false genes | M2, TreeBH genes | each grouping against Identity | paired sign-flip over cohorts, Westfall–Young adjusted p < 0.05, and lower |
| D3, smaller bursts | M3, TreeBH clusters, log10 | average linkage against Random clusters | paired sign-flip p < 0.05, and lower |
| T1, valid, 2-level | M1 | each grouping on its own | as D1 |
| T2, effect of the bacteria level | M2, genes | 2-level against TreeBH, same grouping | two-sided paired sign-flip, Westfall–Young adjusted p < 0.05; the direction is reported |
| T3, smaller bursts, 2-level | M3, clusters, log10 | average linkage against Random clusters, both 2-level | paired sign-flip p < 0.05, and lower |

D3 and T3 compare only groupings with equal cluster sizes: merging clusters by itself lowers the number of false clusters. A
cohort without a false discovery has no burst size and is left out. The first run also had D4, on ARI (removed).

**Figures** (one file per test, `outputs/3_test/E20b_grouped_testing/figures/`).
- `null_rate_by_pipeline`: M1, one point per cohort. One group per procedure, because all its levels have the same error rate.
- `false_rejection_tail`: the survival curves of M2. `qq`: the null cluster p-values $P_k$ against uniform, per cohort.
- `burst_size`: gene level, one panel per procedure, shuffles pooled over cohorts. The length of a bar is the share of
  shuffles with a false discovery; the number on it is the plain mean of $V_b$ given $V_b \ge 1$, **not divided by $B_0$**.
- `false_discovery_density`: TreeBH genes, shuffles pooled over cohorts: the distribution of $V_b$ given $V_b \ge 1$, in bins
  that double (1, 2–3, 4–7, ...), with the 50%, 90% and 95% quantiles. Rows are ordered by the mean, smallest on top. The
  percentage under a name is the share of all shuffles with a false discovery, which is the FDR here, because under
  shuffled labels every discovery is false.
- `false_discovery_density_2_level`: the same for the three 2-level variants, next to the baselines with TreeBH.
- `qq_2_level`: the null bacterium p-values $Q_h$ against uniform, per cohort.

M3 with $B_0$, per cohort, stays the metric of `summary.csv` and of D3. $B_0$ is one constant per procedure, so it cancels in
every comparison of groupings. The pooled means give more weight to cohorts with large bursts, so they differ from the
medians over cohorts in the research log.

**Assumptions.** TreeBH: PRDS, checked by D1 and T1 only where no gene is associated. FDR and power with
associated genes need a known truth (E20c).

## Focused BH (E21)
BH counts every rejected gene as a discovery, so copies of one signal count many times. Focused BH (Katsevich, Sabatti &
Bogomolov 2023) is a separate correction: a filter removes redundant rejections *while* the p-value threshold is chosen, so
the FDR holds for the list that is kept. Filtering after BH has no such guarantee. Here the filter keeps one gene per
cluster (`experiments/focused_bh.py`; `focused_bh`, `focused_bh_permutation` in `methods/correction.py`).

**Setup.** As in E20b: $d$ genes, each tested once, shared p-values, the same groupings, $q = 0.10$. $N_{\mathrm{c}}(t)$ is the
number of clusters with at least one gene at $p_j \le t$; each is represented by its lead gene. The procedure takes the largest
$t$ at which the estimated false share of the kept list is at most $q$.

**Focused BH** expects at most $d t$ false genes and counts each as one false discovery:

$$
\frac{d \, t}{N_{\mathrm{c}}(t)} \le q
$$

**Permutation Focused BH** counts false clusters directly, with the mean $\bar N_{\mathrm{c}}(t)$ of $N_{\mathrm{c}}(t)$ over the
shuffled labels:

$$
\frac{\bar N_{\mathrm{c}}(t)}{N_{\mathrm{c}}(t)} \le q
$$

It is evaluated on a grid of 20 thresholds per decade from $10^{-12}$ to 1. A shuffle is compared with all 999 shuffles, itself included;
the real labels are compared with the 999 shuffles and themselves.

**What is known**
- *Known* (their Theorem 1): Focused BH controls the FDR of the kept list under PRDS if the filter is monotone. One gene per cluster is
  monotone: more rejected genes never hit fewer clusters. The permutation version has no proof: its estimate is right on
  average at a fixed $t$, but $t$ is chosen after looking.
- *Derived here*, checked on every shuffle: Focused BH rejects a subset of BH's genes, so its error rate is at most that of
  Identity with BH; with Identity the two are equal. With clusters of equal size it is BH over the clusters with Bonferroni
  p-values $s_k \min_j p_j$, which are never below Simes.
- *Derived here*, checked on 500 toy data sets: the permutation version is BH over the clusters, with p-value
  $\bar N_{\mathrm{c}}(t) / m$ at $t$ = the lead p-value.

**Levels.** Clusters: the kept lead genes, the list the guarantee is about. Genes: all genes at $p_j \le t$, to compare with E20b.
Both are wrong in the same shuffles.

**Decision rules** (per test, fixed before the run; metrics M1–M3 as in E20b).

| Rule | Metric | Comparison | Passes if |
|---|---|---|---|
| F1, valid | M1 | each grouping, both versions | mean over cohorts at most 0.10 + 2 SE, and at most 1 of 15 cohorts above 0.119 |
| F2, against TreeBH | M2, clusters | Permutation Focused BH against TreeBH, average linkage and Bernoulli-join | two-sided paired sign-flip, Westfall–Young adjusted p < 0.05; the direction is reported |
| F3, smaller bursts | M3, clusters, log10 | average linkage against Random clusters, Permutation Focused BH | paired sign-flip p < 0.05, and lower |

**Redundancy on the real labels** (descriptive). The list of a method is the lead genes of its discovered clusters in increasing
order of $p$.
- Top-K NNR (`docs/stages/notation.md`), K = 10 to 1,000, primary K = 50. All procedures use this order, so Top-K differs
  mainly between groupings.
- Redundancy reduction of stage 1, $1 - (\lambda - 1) / (\lambda_0 - 1)$, on the whole list, with $\lambda_0$ of plain BH's list.
  It also depends on how strict the list is: the most significant genes all follow the labels, hence each other, so a short list
  has a high $\lambda$. It is read together with the number of discoveries; $\lambda$ at equal K is saved in `redundancy.csv`.

**Figures** (`outputs/3_test/E21_focused_bh/figures/`). `null_rate_by_pipeline`, `false_rejection_tail`, `burst_size` and
`false_discovery_density_focused` / `_permutation` as in E20b; `topk_redundancy`: Top-K NNR against K per cohort;
`redundancy_summary`: both measures over the cohorts.

## Redundancy of the lead genes against the cohort's null (E22)
Code: `evaluation/selection.py: list_correlations`, `experiments/discovery_redundancy.py`. Figure: `discovery_redundancy.png`.

**List.** The lead genes of a method's discovered clusters on the real labels, in increasing order of $p$; Top-K with K = 20
(50 is saved). A cohort counts only if the list has at least K genes.

**Metrics.** $\rho_{kl}$ is the Spearman correlation of listed genes $k$ and $l$, and $\rho_{yk}$ that of gene $k$ with $y$. Given $y$,
it is replaced by the partial correlation, which removes what the two genes share only through $y$:

$$
\rho_{kl \cdot y} = \frac{\rho_{kl} - \rho_{yk} \rho_{yl}}{\sqrt{(1 - \rho_{yk}^2)(1 - \rho_{yl}^2)}}
$$

- Mean pairwise: the mean of $\lvert \rho_{kl} \rvert$ over the pairs of the list.
- Nearest neighbour: the mean over $l$ of $\max_{k \ne l} \lvert \rho_{kl} \rvert$.
- Both again with $\rho_{kl \cdot y}$. Four metrics in total, each between 0 and 1 (1 = copies).

**Null.** Under each of the 999 label shuffles, the K genes with the smallest p-values (no clustering) are scored against those
shuffled labels. Reported: the real value minus the cohort's null mean, so 0 = as redundant as the most significant genes under
shuffled labels. The null matches the selection, not the strength: the plain versions rise with the association with $y$, the
versions given $y$ do not (checked on toy data for independent genes).

## Power across cohorts (E23, E24)
Code: `evaluation/correction.py: fisher_replicated_direction (E24), replicated_direction (E23), recall_and_fdp, non_repeatable_share`,
`methods/statistical_tests.py: mann_whitney_one_sided`, `experiments/cohort_power.py`. Sources: `docs/references.md`, "Defining the true genes".
Figures: `power_relative_to_bh.png`, `power_against_error.png`, `power_against_burst.png`.

**Setting.** Cohort $c$ is left out; the other cohorts of the same disease are the *reference cohorts*. Only genes tested in $c$ are used, and $n_g$ is
the number of reference cohorts that test gene $g$. Every method runs on $c$ alone. A discovery is one gene, with a direction: the sign of the cases'
Mann-Whitney rank sum minus its null mean.

**One-sided exact p-values.** $P(W \ge w)$ and $P(W \le w)$ from the same exact null as the two-sided test. Half of a two-sided exact p-value is not a
one-sided p-value: the null of a sparse gene is skewed.

**True genes, E24 (current).** For each gene and direction, with the one-sided p-values of the reference cohorts sorted as $p_{(1)} \le p_{(2)} \le \dots$ and $n_g \ge 2$:

$$
T_g = -2 \sum_{i=2}^{n_g} \ln p_{(i)}, \qquad P_g = \Pr\left( \chi^2_{2(n_g - 1)} \ge T_g \right)
$$

$P_g$ is a valid p-value for "at most one reference cohort shows the gene in this direction" (*known*: partial conjunction with Fisher's method, Benjamini & Heller 2008). The chi-square is
exact for independent uniform p-values, for any $n_g$; discrete p-values make $P_g$ larger. The true genes are the BY discoveries at 10% over the $P_g$ of both directions together, so the FDR
of the list is controlled under any dependence between genes (*known*). A gene that passes in both directions is left off.

**Units of discovery (E24 extension).** `evaluation/correction.py: unit_recall_and_fdp`, `experiments/power_by_unit.py`. The units are the gene in a species, the gene family (UniRef90) over all species, the protein domain
(Pfam) in a species, and the species. A unit is true in a direction if it holds at least one true gene in that direction, and reported if it holds at least one reported gene in it (*known* for groups without a direction: Barber &
Ramdas 2017; the direction is *adapted*). Recall and FDP then count units. With one gene per unit both equal the gene-level measures.

**True genes, E23.** For each gene and direction, with the one-sided p-values of the reference cohorts sorted as $p_{(1)} \le p_{(2)} \le \dots$ and $n_g \ge 2$:

$$
S_g = (n_g - 1) \, p_{(2)}, \qquad F_g = (n_g - 1) \, p_{(1)}
$$

$S_g$ is a valid p-value for "fewer than two reference cohorts show the gene in this direction" (*known*). The gene is true in this direction if
$S_g \le \gamma$, for the largest $\gamma$ with

$$
\frac{\gamma \, \# \{ F_g \le \gamma \}}{\# \{ S_g \le \gamma \}} \le 0.10
$$

where the counts run over both directions of all genes (AdaFilter BH, *known*; pooling the two directions is our choice). The FDR guarantee needs independent
cohorts and weak dependence between genes, so with copies of genes 10% is approximate. "True" means repeatable across cohorts; a confounder that
the cohorts share also repeats.

**Recall and FDP.** $D$ is the list of a method, $T$ the true genes with their directions, and $D_2$ the discoveries with $n_g \ge 2$:

$$
\mathrm{recall} = \frac{\# (D \cap T)}{\# T}, \qquad \mathrm{FDP} = 1 - \frac{\# (D \cap T)}{\# D_2}
$$

- A gene found in the opposite direction is not in $D \cap T$.
- Recall is relative power on repeatable genes, not the average power $E[S / m_1]$.
- A gene outside $T$ is not proven false (it can be real in one cohort only, or too weak for the reference cohorts), so the FDP ranks methods and its level is too high.
- *Each bacterium once*: both shares inside every bacterium, then averaged over the bacteria where they are defined.
- *Same length*: the same for the $\# D$ genes with the smallest p-values (ties in random order).
- *Chance*: the expected recall of a random list of the same length, $\# D / m$ times the share of true genes whose direction in $c$ agrees.

**Non-repeatable share.** For each discovery, $z_g$ is the sum over the reference cohorts of $\sqrt{n_c}$ times the normal score of the one-sided p-value in the direction of the discovery. Then

$$
\hat F = \min \left( 1, \; 2 \, \frac{\# \{ g \in D : z_g < 0 \}}{\# \{ g \in D : n_g \ge 1 \}} \right)
$$

A gene without a repeatable association points in either direction with probability 1/2 (approximately, for sparse genes), and a repeatable one rarely in the opposite one. So
$\hat F$ estimates the share of discoveries that do not repeat (*derived here*; it is Storey's estimator at $\lambda = 0.5$ on one-sided p-values). It does not use $T$, equals 1 on average if nothing repeats, and is an upper
bound on the FDR, because a gene that is real in one cohort only also counts.

**Null checks** (100 shuffles). (1) Size of $T$ with the labels of all reference cohorts but one shuffled. (2) $\hat F$ before the cap, with all reference cohorts shuffled: mean 1. (3) Recall with
the left-out cohort's labels shuffled: about 0.

## Error at several levels (E25)
Code: `evaluation/levels.py`, `experiments/reference_units.py` (units), `experiments/level_errors.py` (designs, estimators), `methods/correction.py: bh_within, bh_min_share, p_filter`.
Definitions and results: `docs/problem_definition.md`. Figure: `error_by_level.png`.

**Levels.** Level $s$ is a partition of the genes, fixed without the tested data: gene; units at $r = 0.9, 0.7, 0.5$ (complete linkage on $1 - \rho$ of Spearman's $\rho$ inside each species in the
reference cohort JieZ_2017, cut at $1 - r$, so every two genes of a unit have $\rho \ge r$ there); species. A gene the reference does not hold is its own unit below the species level.

**Error.** $R$ is the reported list, $R_s$ the units that hold a reported gene, $V_s$ those of them without any associated gene (*known*: Barber & Ramdas 2017). $V$ counts the false genes:

$$
\mathrm{FDP}_s = \frac{V_s}{\max(R_s, 1)}, \qquad \mathrm{FDR}_s = E[\mathrm{FDP}_s]
$$

$$
\mathrm{FDP}_s = \mathrm{FDP}_{\mathrm{gene}} \cdot \frac{\lvert R \rvert}{R_s} \cdot \frac{V_s}{V} \le \mathrm{FDP}_{\mathrm{gene}} \cdot \frac{\lvert R \rvert}{R_s}
$$

The link is exact for $V > 0$ (*derived here*; its approximate form is *known*, Katsevich & Sabatti 2019). The error grows with the level when true genes share units more than false genes do.

**Estimators of $V_s$,** all from label shuffles $b = 1, \dots, B$. $t$ is the BH cutoff.
- *Shuffle plug-in* (*known*: SAM): the mean number of units with a gene at $p \le t$ on a shuffle. Counts chance hits in units that are truly associated too, so it errs high.
- *MAYU* (*adapted*: Reiter 2009, with shuffles in place of decoys): the plug-in corrected for chance hits that fall in truly associated units, inside 10 bins of unit size. Published for a plain p-value cutoff, so used for BH only.
- *Held-out units* (*ours*): the method is rerun with the reported units on their real p-values and all others shuffled; $h_u$ counts the shuffles in which the unreported unit $u$ is reported:

$$
\hat V_s = \sum_{u \, \mathrm{not\ reported}} \frac{h_u}{B + 1 - h_u}
$$

  If $\pi_u$ is the chance that the null unit $u$ is reported, it is unreported with probability $1 - \pi_u$ and then adds about $\pi_u / (1 - \pi_u)$, so on average $\pi_u$; associated units that were missed only add to it. Works for any method.

## New methods for the error at every level (E26)
Code: `methods/correction.py` (`filter_and_narrow`, `two_question_tree`, `two_trees` and their parts), `methods/statistical_tests.py` (`factor_loadings`, `species_shifts`, `beyond_shift`), `experiments/level_methods.py` (designs, null distributions, scores), `experiments/level_summary.py` (tables, decision rule).
Design and decision rule: `docs/goal_signal_level_error.md`. Reasons, scores and verdict: research log, E26. **None of the three met the rule**; they are kept as defined here, and their guarantee is *empirical*. Below, *the tree* is TreeBH species → gene and *the filter* is BH, species with 10% of genes.

**Two questions per species.** *Broad:* is the species associated at all (Mann-Whitney p-values $p_g$)? *Narrow:* does a gene go beyond the shift of its whole species? The lists are joined; at every level the error of a union is at most the sum of the errors of its parts (*derived here*), so q is shared between the questions:

$$
\mathrm{FDP}_s(L_1 \cup L_2) \le \mathrm{FDP}_s(L_1) + \mathrm{FDP}_s(L_2)
$$

**Beyond the shift** (*adapted*: Fan, Han & Gu 2012). Under shuffled labels the normal scores of a species share one factor, $z_g = b_g W_i + \epsilon_g$. $b_g$ is the correlation of the gene's ranks with the first principal component of the species' ranks;
$\hat W_i$ is the $L_1$ fit of $z$ on $b$, repeated on the genes within 2 residual SDs. The sign of $b$ is arbitrary and cancels. The score counts only what exceeds the shift:

$$
s_g = \frac{\max \left( 0, \; \lvert z_g \rvert - \lvert b_g \hat W_i \rvert \right)}{\sqrt{1 - b_g^2}}
$$

$\tilde p_g$ is the share of larger scores under the label shuffles of the cohort; genes with $p_g > 0.01$ are left out. With $W_i = 0$ and $b_g = 0$ it is the test of $\lvert z_g \rvert$ itself.

**1. Filter + narrow question.** The filter at $2q/3$. In species where it reports nothing, the narrow question at $q/3$: BH over the $m$ species ($R$ selected), then at level $(q/3) R/m$ inside, with the discoveries counted in the cohort's SAL clusters: up to the largest $t$ with $n_i t \le \alpha_i U_i(t)$, where $U_i(t)$ counts the clusters with a gene at or below $t$. With single-gene clusters this is BH.

**2. Two-question tree.** As 1, but the filter is replaced by a direct test of "at least a tenth of the genes", Simes over the ranks from $n_i / 10$ on; the species are selected by label shuffles (*after* Yekutieli & Benjamini 1999), and inside, the cluster-counted step runs at $q / (3 \hat \pi_i)$.

**3. Two trees, shuffle level.** Each question is a tree that runs at one level $a$, on the evidence $x_g = p_g$ (broad) or $x_g = \tilde p_g$ (narrow). A species enters if its Simes p-value is at most $a$. Inside, the generalised p-filter (Ramdas et al. 2019) reports the largest set of $K_i$ genes in $U_i$ SAL clusters with

$$
x_g \le \frac{a}{\hat \pi_i} \cdot \frac{K_i}{n_i}, \qquad P_C \le \frac{a}{\hat \pi_i} \cdot \frac{n_C U_i}{n_i}
$$

for every reported gene $g$ and cluster $C$ ($n_C$ genes, Simes p-value $P_C$). $\hat \pi_i$ is Storey's share of null genes at $\lambda = 0.01$ (narrow: 1). $a$ is the largest of 26 values from 0.0002 to 0.05 at which the shuffles predict a small enough share of chance findings; $V_b(a)$ is what the same tree reports under shuffle $b$, $R(a)$ what it reports in the data:

$$
\frac{1}{B} \sum_{b=1}^{B} \min \left( 1, \; \frac{V_b(a)}{R(a)} \right) \le \frac{q}{4}
$$

Broad: in genes, clusters and species. Narrow: genes under the shuffles over clusters in the data, and species over species. So $q/2$ is spent on species that enter by chance; the other half is left for null genes inside associated species, which shuffles of all labels do not show.

## One combined comparison (E27)
Code: `experiments/full_comparison_data.py` (label shuffles, planted data sets), `experiments/full_comparison.py` (levels, lists, scores, redundancy), `experiments/full_comparison_summary.py` (tables, figures), `evaluation/levels.py` (`first_list`, `nested_counts`, `rsp`), `datasets/annotations.py` (`gene_positions`).
Four methods (BH, the filter, the tree, TreeBH + SAL) on the same data; design, looks and results: research log, E27. Exploratory.

**Levels.** A level $s$ maps genes to units (the protein domain level may put a gene in several). A method returns genes; a unit is *reported* if it holds a reported gene, *true* if it holds a true gene, *false* if it is reported and holds no true gene.
- *Genomic window* (`block` in code and tables; *adapted*: fixed genomic windows of human genetics): 10 neighbouring positions of one genome, from the locus tags of ChocoPhlAn v201901_v31. The position is the number in the tag divided by the genome's most common step.
- *Protein domain* (`domain` in code and tables): the genes of one species that share a Pfam domain.
- A gene without a position or a domain is a unit of its own. *Sensitivity:* windows of 20; only genes with a position or a domain; correlation clusters of JieZ_2017 (r = 0.7, average and complete linkage); SAL's own clusters, which favour SAL by construction.

**A. Planted signal: counted.** $R_s$ reported units, $V_s$ false ones, $T_s$ true units, $F_s$ true units in which a true gene is reported:

$$
\mathrm{FDP}_s = \frac{V_s}{\max(R_s, 1)}
$$

$$
\mathrm{Power}_s = E \left[ \frac{F_s}{T_s} \right]
$$

FDR for groups: Barber & Ramdas 2017; Katsevich & Sabatti 2019. Average power: Benjamini & Liu 1999. *Adapted, stricter:* the reported gene must itself be true. The strict error $1 - F_s / R_s$ (*ours*, E25) also counts a true unit in which only other genes were reported; with one unit per gene it is the FDP.
*False genes inside true species* (*ours*, descriptive): among the reported genes of species with a true gene, the share that is not true.

**B. Real against shuffled labels: estimated.** $RP_s$ and $SP_s$: units reported with the real labels and with shuffled labels alone (mean of 999 shuffles). The method runs separately on each, as in Shtossel et al. 2024.

$$
\hat e_s = \frac{SP_s}{RP_s}, \qquad \mathrm{RSP}_s(\beta) = \frac{\beta \, RP_s - SP_s}{\beta \, RP_s + SP_s} = \frac{\beta - \hat e_s}{\beta + \hat e_s}
$$

So RSP is a function of $\hat e_s$ only (*derived here*); it says nothing about power. The estimated number of true discoveries is

$$
\widehat{TD}_s = RP_s - SP_s
$$

The number of true units of a cohort is the same for every method, so $\widehat{TD}_s$ orders the methods as power does (*derived here*; if the estimate is unbiased). Checked on the planted data, where $R_s - V_s$ is known.
Limits: a confounder that separates the groups counts as signal. **$\hat e_s$ is not an estimate of the FDR:** without signal BH uses a stricter cutoff, so $SP_s$ misses the false discoveries that real signal lets in. On planted data $\hat e_s$ is 0.013 for BH genes where the counted error is 0.108, and 0.016 against 0.723 for BH species. $\widehat{TD}_s$ is then too high (BH species: 34 against 10).

**C. Leave one cohort out.** The replicated genes are those of E24 (Fisher partial conjunction, at least two other cohorts, BY at 10%). $F_s$: units with a replicated gene reported in the right direction; $R_s$: reported units among genes that at least two other cohorts test:

$$
\mathrm{Unconfirmed}_s = 1 - \frac{F_s}{R_s}
$$

It is not an FDR: weaker real genes are missing from the list. It has the same rule for every method, also inside species with replicated genes.

**Redundancy.** E22's mean and nearest-neighbour correlation over the Top-K genes, and over the best gene of each of the K best genomic windows or species; reported genes per reported unit over the whole list.
**Chance level.** Random genes, as many as the method reports, scored in the same way.
**The K best of every list (power@K, FDR@K).** Lists differ in length, so error and power are also computed for the K best units of each list at $q = 0.10$. Genes are ranked by p-value, a species by its smallest reported p-value. With $R_K = \min(K, R)$ units kept, $V_K$ of them without a true gene and $F_K$ of them with a true gene reported *anywhere in the list*:

$$
\mathrm{FDR@K} = E\left[ \frac{V_K}{\max(R_K, 1)} \right]
$$

$$
\mathrm{Power@K} = E\left[ \frac{F_K}{T} \right]
$$

A list with fewer than K units counts as a whole, so no data set is dropped; for such lists the lengths are *not* equal. Power@K is at most $K / T$. For leave one cohort out, the unconfirmed share of the K best is $1 - F_K / R_K$. No longer drawn; the log uses K = 1,000 genes and 10 species, the largest round numbers that every method reaches in all five colorectal cancer cohorts. All K from 1 to 100,000 are in `tables/cohorts_at_k.csv.gz`. The definitions are precision and recall at K from information retrieval; using them on these lists is *adapted*, and exploratory.

**Replicated genes as the list grows (figure 4).** Real labels, $q = 0.10$, genes that at least two other cohorts test. With $F(k)$ replicated genes among the $k$ best of a list and $T$ replicated genes in total, the power is $F(k) / T$ and the unconfirmed share $1 - F(k) / k$, for $k$ up to the shortest list of the four methods in the cohort. At the same $k$, more power therefore always means a lower unconfirmed share. Exact values at about 200 values of $k$ per cohort: `tables/cohorts_curves.csv`.

**Power at equal error.** All lists at $q$ = 0.01 to 0.50; power against the counted, estimated or unconfirmed error (*after* iCOBRA, Soneson & Robinson 2016). The lists are nested in $q$, so one number per gene (the smallest $q$ that reports it) stores them.

## Groups that overlap: pathways (E28)
Code: `methods/correction.py` (`tree_bh_overlapping`, `one_per_group`, `dagger`, `bh_min_share_overlapping`), `datasets/annotations.py` (`pathway_pairs`), `experiments/pathway_comparison.py`, `experiments/pathway_comparison_summary.py`.
Design, looks and results: research log, E28. Exploratory.

**Setup.** $L$ genes, each in at least one of $m$ pathways; $n_a$ genes in pathway $a$; $k_g$ pathways that hold gene $g$. Genes without a pathway are left out for every method. A gene has one p-value $p_g$ and one *copy* in each of its pathways. The copies form a tree (pathway → copy, or pathway → cluster → copy), so TreeBH runs on them as it is. A gene is reported if one of its copies is kept.
- *Clusters:* signed average linkage at $r = 0.7$ inside each pathway, over all its species. A gene can sit in different clusters in different pathways.
- *Pathway p-value* $Q_a$: Simes over the p-values of its clusters, or of its genes without clusters. Its null hypothesis: no gene of the pathway is associated.
- *Pathway groups:* average linkage on one minus the Jaccard index of their gene sets, cut at 0.5. They use no labels and no p-values.

**Focused BH over the pathways.** $N(t)$ is the number of groups with a pathway at $Q_a \le t$. For the largest $t$ with

$$
\frac{m \, t}{N(t)} \le q
$$

the best pathway of each of the $R = N(t)$ groups is kept. Inside a kept pathway the levels are those of TreeBH: $q R / m$ over its clusters, and that level times the share of its clusters that are kept over the genes of a kept cluster.
- *Known* (Katsevich et al. 2023, Theorem 1): FDR of the kept pathways at most $q$ if the filter is monotone and the $Q_a$ are PRDS, or Simes p-values of PRDS genes. One pathway per fixed group is monotone: more rejected pathways never hit fewer groups.
- *Not covered as stated:* Simes over cluster p-values, and the pooled gene list. A gene in several kept pathways has several chances to enter.
- *Limiting cases* (tested): one pathway per group gives TreeBH; if each gene also has one pathway, it is the TreeBH of E20b and E27.

**DAGGER** (Ramdas et al., arXiv 1709.10250; two layers, as published). A gene is tested only if all its pathways are rejected. With $\ell_a$ the effective number of genes, each gene shared equally by its pathways,

$$
\ell_a = \sum_{g \in a} \frac{1}{k_g}
$$

pathway $a$ is rejected at the largest $r$ for which at least $r$ pathways have

$$
Q_a \le q \, \frac{\ell_a}{L} \, \frac{\ell_a + r}{\ell_a + 1}
$$

With $R_1$ pathways rejected, the open genes are rejected at the largest $r$ for which at least $r$ of them have $p_g \le q (r + R_1) / L$. *Known:* FDR over pathways and genes together at most $q$ if the genes are PRDS and the pathways have Simes p-values of their genes. This is one FDR for both layers, not one per layer. Without pathways it is BH.

**BH + 10% filter:** BH over the genes; a pathway counts if at least 10% of its genes are reported, and a gene is kept if one of its pathways counts. No guarantee.

**Levels and scores.** Gene; pathway; pathway group. A pathway is *true* if it holds a true gene, a group if one of its pathways is true.
- *Reported pathways:* those a method keeps (TreeBH, Focused BH), rejects (DAGGER) or counts (the filter). BH selects no pathway: all pathways with a reported gene. This second rule is also in the tables for every method (`pathway, touched`).
- With $R_s$ reported, $V_s$ of them false and $T_s$ true units: FDR as in E27, and power $E[(R_s - V_s) / T_s]$. For genes this is E27's power; for pathways E27 also asked that the reported gene itself is true.
- *Redundancy:* reported pathways per reported group.

**Planted signal.** Shuffled labels; 10 pathways of 10 different groups, 50 to 2,000 genes each, with a cluster of at least 10 genes. *Whole pathway:* all its genes, species by species, in one direction. *One cluster:* one of its clusters with at least 10 genes. *Scattered genes:* as many random genes of the pathway, in alternating directions. The implantation and both strengths are those of E26. The clusters of every pathway with a planted gene are fitted again.

**Leave one cohort out.** As in E27, at gene level. E24's rule is applied to the genes with a pathway, so the list of replicated genes and the methods cover the same genes.

## Discovery levels against flat tables (E29)
Code: `methods/quantification.py`, `methods/correction.py` (`unit_p_values`), `methods/clustering/signed_average.py`, `experiments/level_benchmark.py`, `experiments/level_benchmark_summary.py`.
Design, choices and results: research log, E29. Exploratory.

**Setup.** A *discovery level* is species, pathway or Pfam; a *unit* $u = 1, \dots, m$ is one species, one pathway or one Pfam. $G_u$ holds the $n_u$ tested genes of unit $u$ (a gene is one gene family in one species, or in unknown species). A unit is used if it passes the prevalence filter in the flat table and $n_u \ge 1$; labels play no part. A *copy* is the part of $G_u$ in one known species.

**Two hypotheses.**
- *Flat* tests $H_u^{flat}$: the total abundance of $u$ has the same distribution in cases and controls. One exact Mann-Whitney p-value per unit, then BH.
- *TreeBH* tests $H_u^{tree}$: no gene in $G_u$ is associated. The p-value $Q_u$ is Simes over the genes, or over the Simes p-values of the SAL clusters in the unit, then BH.
- *Derived here:* TreeBH reports unit $u$ exactly when BH selects $Q_u$, because a selected Simes p-value always leaves at least one gene (or cluster, then gene) rejected inside. So one number per unit is enough for every $q$ (tested against `tree_bh_overlapping`).
- An untouched unit satisfies both hypotheses, so it is false for both methods. $H_u^{flat}$ can hold while $H_u^{tree}$ does not (opposite changes that cancel).

**Other combinations** (added 2026-12-30 after the first pilot). Only the combined p-value changes; the units are still selected by BH.
- *CCT* (truncated Cauchy combination; Liu and Xie 2020, Fang et al. 2023), in every step. Null hypothesis as for TreeBH. With $\delta = \min(0.01, 1/n)$ and $\tilde p_i = \min(p_i, 1 - \delta)$,

$$
T = \frac{1}{n} \sum_{i=1}^{n} \tan \left( \pi \left( \frac{1}{2} - \tilde p_i \right) \right)
$$

  and the p-value is the upper tail of the standard Cauchy law at $T$. The truncation is needed because the exact test gives p-values of 1. *Known:* the tail holds approximately, for small levels, under broad dependence. *Empirical* (independent uniform p-values, $n$ from 2 to 10,000): the error is at most 1.2 times the level; with a fixed $\delta = 0.01$ it reaches 2 times at level 0.10. The $1/n$ is *ours*.
- *PC* (partial conjunction; Benjamini and Heller 2008, with Simes), only in the step that gives the unit's p-value; clusters keep Simes. Null hypothesis: fewer than $r = \lceil 0.1 \, n \rceil$ of the $n$ genes (with SAL: clusters) are associated. The share 0.1 is *ours*, taken from E27's filter.

$$
Q^{PC} = \min_{k \ge r} \frac{(n - r + 1) \, p_{(k)}}{k - r + 1}
$$

  For $n \le 10$, $r = 1$ and PC is Simes. *Known:* valid where Simes is. BH over these p-values is proven for some forms of positive dependence only.
- *Share FDR:* the mean share of reported units with less than 10% of their genes changed. It counts by PC's null hypothesis, whatever the method, and complements the FDR, which counts by TreeBH's.

**BY version.** With $H_n = 1 + 1/2 + \dots + 1/n$, every Simes p-value over $n$ values is multiplied by $H_n$ (at most 1), and BY replaces BH over the units. *Known* (Benjamini and Yekutieli 2001): both hold under any dependence. Flat gets BY over the units.

**Flat tables.** Real and shuffled labels: MetaPhlAn (species), HUMAnN (pathways), sum of the genes (Pfams). After planting: the sum of a species' genes; HUMAnN's rules for pathways (reaction sums, gap filling, harmonic mean over the required reactions, maximum over alternatives; without MinPath); the sum per Pfam.

**Faster SAL refit** (*derived here*). Two clusters merge only if the mean of $\mathrm{sign}(\rho) \rho^2$ between them is at least $0.7^2$, so at least one pair has $\rho \ge 0.7$. Every cluster thus lies in one connected component of the graph of these pairs, and only components with a changed gene are clustered again. With tied correlations average linkage has several valid results; rounding picks one.

**Measures with a planted signal.** Units are *targets* $T$ (planted), *linked* (not planted, hold a changed gene) or *untouched*. With $R_T$, $R_L$, $R_0$ the reported units of each kind in one data set:

$$
\mathrm{power} = \frac{R_T}{\lvert T \rvert}
$$

$$
\mathrm{FDP} = \frac{R_0}{\max(R_0 + R_T, 1)}
$$

$$
\mathrm{FDP}_{all} = \frac{R_0}{\max(R_0 + R_L + R_T, 1)}
$$

$$
\mathrm{strict\ FDP} = \frac{R_0 + R_L}{\max(R_0 + R_L + R_T, 1)}
$$

FDR, FDR over all reported units (`fdr_all`, added after the full run) and strict FDR are their means over the data sets. Only `fdr_all` is the error that BH controls for TreeBH's hypothesis, so $q$ is compared with it alone. For a linked unit $H_u^{tree}$ is false, so the strict FDR is not the error that TreeBH controls. The FDR leaves linked units out after the lists are made; BH does not guarantee $q$ for that share, not even with independent p-values. In the *species bloom* no pathway or Pfam is a target, and the measure is the share of linked units reported.

**Leave one cohort out.** Two true lists, both by E24's rule on the other colorectal cohorts: units whose flat total replicates, and units with a replicated gene. A unit is *checkable* if at least two other cohorts test its total (or one of its genes). Found: reported and replicated / replicated. Unconfirmed: reported and not replicated / reported, among checkable units.
