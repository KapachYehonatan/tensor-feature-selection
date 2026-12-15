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
- Hierarchical FDR (H-FDR; Yekutieli 2008): BH at $q$ within each family of siblings, top down; the children of a
  node are tested only if the node is rejected, and the roots form the first family. A node's p-value is the test of
  its own mean column. Four trees:
  - bacterium → raw feature (roots: Bacteria collapse columns; leaves: Identity columns);
  - bacterium → cluster → raw feature, for each clustering: clusters with at least two members are middle nodes, a
    singleton is a leaf directly under its bacterium. Both clusterings join only genes of one bacterium, so the
    clusters nest in the bacteria (checked in code);
  - gene → raw feature (roots: Gene collapse columns).

  The discoveries are the rejected nodes at every level.

**The global null.** The labels are permuted ($B = 999$ class-preserving permutations, the cached protocol of
`label_permutations(y, "<cohort>/full_data", 999, 42)`). Partitions and the prevalence filter use no labels, so every
column of every feature set is independent of the permuted $y$ and null. A discovery is any rejected column or node,
and every discovery is false: $\mathrm{FDP}_b = \mathbf{1}(R_b \ge 1)$ on permutation $b$, so

$$
\mathrm{FDR} = P(R \ge 1)
$$

estimated per cohort $c$ by $\hat P_c = \#\{ b : R_b \ge 1 \} / B$ (binomial SE 0.0095 at 0.10).

**Root identity** (*derived here*, checked on every permutation). Under the global null, H-FDR rejects some node
iff BH rejects some root, since nothing below an unrejected root is tested. So the Identity tree and both clustering
trees have the same $P(R \ge 1)$ as Bacteria collapse with BH, and the gene tree as Gene collapse with BH. E20a tests
H-FDR only at its root family; the deeper levels matter only when signal is present (E20b).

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
- $V_b / m$: false rejections over the hypotheses of the family (columns; for a tree, its nodes);
- $V^{\mathrm{raw}}_b / p$: the raw features inside the rejected columns over the cohort's $p$ raw features after the
  prevalence filter, the same denominator for every set. For a tree, the raw features of the finest discoveries
  (rejected nodes with no rejected child), so nested discoveries are not counted twice.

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

**Reference for the survival curves: independent columns.** With $m$ independent uniform null p-values, the number
of BH rejections at level $q$ has the exact law (Finner & Roters 2002, from memory; checked by simulation and by hand
for $m = 2$ in `tests/test_correction.py`)

$$
P(R = k) = (1 - q) \binom{m}{k} \left( \frac{k q}{m} \right)^k \left( 1 - \frac{k q}{m} \right)^{m - k - 1}
$$

so $P(R \ge 1) = q$ (Simes) and $P(R \ge k)$ falls about 4–5-fold per extra rejection at $q = 0.10$ (0.10, 0.018,
0.003, 0.0007 for $k = 1, \dots, 4$), whatever $m$. The survival of $V/m$ is therefore flat at $q$ up to $1/m$ and then
a near-vertical cliff: it is not uniform and has no diagonal like a QQ-plot. The dashed curves of
`false_rejection_tail_<test>.png` (columns panel) show it per feature set, averaged over the cohorts' $m$
(`evaluation/correction.py: bh_null_count`). The distance by which a set's curve extends to the right of its cliff is
the effect of dependence; the start below $q$ is the effect of discrete p-values and positive dependence.

**JER bound** (Blanchard, Neuvial & Roquain 2020; *known*). The Simes template $t_k(\lambda) = \lambda k / m$,
$k = 1, \dots, m$, is calibrated by permutation. On permutation $b$ the template breaks (some $k$ with at least $k$
p-values at or below $t_k$) iff $\lambda \ge \lambda_b$, with

$$
\lambda_b = \min_k \frac{m \, p^{(b)}_{(k)}}{k}
$$

and $\lambda$ is the largest value with at most $\lfloor \alpha B \rfloor$ of the $\lambda_b$ at or below it
($\alpha = 0.10$; the evaluated permutation is part of the bank, as on real data). Then, with probability at least
$1 - \alpha$, for every set $S$ of hypotheses at once,

$$
\bar V(S) = \min_k \left( \#\{ i \in S : p_i > t_k(\lambda) \} + k - 1 \right)
$$

bounds the false discoveries in $S$, and $\bar V(S) / \lvert S \rvert$ bounds its FDP. It is applied to every pipeline's
discovery set $D$ (for a tree, $m$ is its number of nodes). Under independence $\lambda_b$ is uniform (Simes), so
$\lambda \approx \alpha$. Both positive dependence and conservative (discrete) p-values raise $\lambda$, and
anti-conservative p-values lower it, so $\lambda / \alpha$ is not a pure dependence index.
Under the global null the bound fails iff $\bar V(D) < R$, i.e. it claims a true discovery. *Derived here:* a failure
needs the template to break, $\lambda_D \le \lambda$ with $\lambda_D \ge \lambda_b$ the same statistic over $D$ only,
so with the evaluated permutation in the bank the failure rate is at most $\lfloor \alpha B \rfloor / B \le \alpha$
by construction. In E20a the check therefore verifies the code; whether the bound is tight is a question for E20b.

**JER on the real labels.** As in the paper's use, the bound is applied once to each pipeline's discovery set on
the real labels, with $\lambda$ calibrated on the bank of the 999 permutations plus the real labels (Hemerik & Goeman
2018: the observed labelling belongs to the bank). Reported per cohort × pipeline (`real_data_jer.csv`): $R$,
$\bar V(D)$, the FDP bound $\bar V(D)/R$ and the certified discoveries $R - \bar V(D)$. Descriptive: the real truth is
unknown, so these numbers are not checked here (E20b checks the bound against a known truth). The null summaries
($\hat P_c$, κ, the QQ-plot, false-rejection sizes) use the 999 permutations only.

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
