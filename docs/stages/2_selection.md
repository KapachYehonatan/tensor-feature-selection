# Stage 2: Selection

Order the $m$ cluster features of a feature set by their dependence on $y$, and choose which to keep.
Notation: [notation.md](notation.md). Unlike stage 1, this stage uses $y$, on the training rows only.

Selection criteria fall into three groups:
1. **Marginal dependence:** $z_k$ against $y$ alone.
2. **Conditional dependence:** $z_k$ against $y$ given a set of other features (the ones already selected, or
   all others).
3. **Prediction quality:** how much $z_k$ improves an out-of-sample prediction of $y$.

Only group 1 is defined so far.

## Requirements for the evaluation metrics
- **No multiple-testing correction.** Discoveries depend on the size of the feature set, so metrics built on them
  favour small feature sets.
- **The whole feature set.** Every column contributes, not only the discoveries or a Top-K. A fixed Top-K favours
  large feature sets: the best of $m$ null statistics grows like $\sqrt{2 \log m}$.
- **Comparable across cohorts.** Per-feature statistics depend only on $(F_{k1}, F_{k0})$, so not on the share of
  cases, and every summary is centred on its own label-permutation null, so a feature set without signal scores
  0 on average at any $n$ and $m$.

## 1. Marginal dependence
### Per-feature effect statistics
All are functions of $(\hat F_{k1}, \hat F_{k0})$. Signed differences are squared so that features enriched and
depleted in cases both add.

| Statistic | $s_k$ | Difference it measures | p-value (for $\hat\pi_0$) |
|---|---|---|---|
| AUROC effect | $(\hat A_k - 1/2)^2$, $\hat A_k = U_k / (n_0 n_1)$, ties count one half | Shift of the whole distribution | Mann-Whitney, asymptotic, tie and continuity corrected |
| Presence effect | $(\hat\pi_{k1} - \hat\pi_{k0})^2$ | Prevalence | Two-proportion z test (pooled variance) |
| Abundance-when-present effect | $(\hat A^{+}_k - 1/2)^2$, the AUROC among samples with $z_k > 0$ | Abundance when detected | Mann-Whitney on the detected samples |
| Balanced information | Jensen–Shannon divergence of the zero / low / high bin frequencies of cases and controls, weights 1/2 each (nats) | Any difference, at the resolution of the bins | G-test of the bins × classes table |
| KS distance | $\max_t \lvert \hat F_{k1}(t) - \hat F_{k0}(t) \rvert$ | Any difference, largest gap | Asymptotic Kolmogorov (conservative with ties) |
| Upper-tail effect | $(\hat t_{k1} - \hat t_{k0})^2$, $\hat t_{kc}$ the share of class $c$ above $\tau_k$ | A subgroup with high values | Two-proportion z test |

- The bins are those of the Bins e-value: zero, non-zero at or below the median of the non-zero values, above it.
- $\tau_k$ is the 90th percentile of the non-zero values of $z_k$ (linear interpolation), chosen without $y$.
- The abundance-when-present effect is undefined when a class has fewer than 2 detected samples; such columns are
  left out of that statistic's summaries and counted.
- The balanced information equals the mutual information of $z_k$'s bins and $y$ when cases and controls are
  equally frequent, so it does not change with the share of cases.

### Feature-set summaries
For one statistic on one feature set, $s_k$ on the real labels and $s_k^{(b)}$ on $B$ label permutations:

- **Signal density** (signal per column):

$$
\Delta = \frac{1}{m} \sum_k s_k - \frac{1}{B} \sum_b \frac{1}{m} \sum_k s_k^{(b)}
$$

  reported with the SD over permutations of the permuted means (the null SD).
- **Concentration** at a top fraction $q$: the share of the total excess held by the top $\lceil q m \rceil$
  columns, each sum centred on the mean of the same sum over permutations,

$$
C(q) = \frac{S_q - \bar S_q^{\mathrm{null}}}{S_1 - \bar S_1^{\mathrm{null}}}
$$

  where $S_q$ is the sum of the $\lceil q m \rceil$ largest $s_k$. $C(1) = 1$. It is not reported when the total
  excess $S_1 - \bar S_1^{\mathrm{null}}$ is below 2 null SD (no signal to distribute).
- **Non-null share** $1 - \hat\pi_0$: Storey's estimate with $\lambda = 0.5$,
  $\hat\pi_0 = \min\left( 1, \#\{ p_k > 0.5 \} / (0.5 m) \right)$. It depends on power, so small cohorts look
  sparser.

Code: `evaluation/selection.py` (`marginal_statistics`, `set_summaries`); first used in E13.

## Metrics of all three groups (E15)
One number per feature set and cohort. Groups 1–2 use all samples and are centred on label permutations (0 = no
signal); group 3 uses seed-42 5-fold CV with everything fitted on the training folds.

### Group 1: marginal
1. **AUROC effect density** and 2. **balanced information density**: the signal density $\Delta$ above.
3. **Concentration** $C(0.01)$ of the AUROC effect.

### Group 2: conditional
4. **Interaction information** among today's Top-10 (the 10 columns with the smallest Mann-Whitney p). For two columns
   binned into zero / low / high, with cases and controls weighted 1/2 each,

$$
\mathrm{II}(z_k, z_l) = I(z_k; z_l \mid y) - I(z_k; z_l)
$$

   averaged over the 45 pairs. It equals $I(z_k; y \mid z_l) - I(z_k; y)$: below 0 the top columns repeat each
   other's information about $y$, above 0 they complement each other. A duplicated column gives $-I(z_k; y)$.
5. **ReliefF density.** Columns are replaced by their ranks scaled to $[0, 1]$, $r_{if}$. For each sample $i$, $H_i$
   and $M_i$ are its $k = 10$ nearest samples of the same and of the other class (Euclidean distance over all columns
   of the feature set). The weight of column $f$ is

$$
W_f = \frac{1}{n k} \sum_{i} \left( \sum_{j \in M_i} \lvert r_{if} - r_{jf} \rvert - \sum_{j \in H_i} \lvert r_{if} - r_{jf} \rvert \right)
$$

   and the metric is the mean of $W_f$ over the feature set. Ranks tie, so distances tie; among equally distant
   samples the lower index is taken. A column scores high when it separates a sample from its
   nearest samples of the other class, in the context of all other columns (Urbanowicz et al. 2018).
6. **FOCI count** (Azadkia & Chatterjee 2021; dropped from E15 after the pilot: on permuted labels it picked as many
   columns as on the real ones, because the 200 candidates are screened on the same labels). With $R_i$ the rank of $y_i$, $N(i)$ the nearest neighbour of sample
   $i$ in the chosen columns $X$ and $M(i)$ its nearest neighbour in $(X, z)$, the conditional coefficient is

$$
T_n(y, z \mid X) = \frac{\sum_i \left( \min(R_i, R_{M(i)}) - \min(R_i, R_{N(i)}) \right)}{\sum_i \left( R_i - \min(R_i, R_{N(i)}) \right)}
$$

   and, before any column is chosen, with $L_i = \#\{ j : y_j \ge y_i \}$ and $M(i)$ the nearest neighbour in $z$,

$$
T_n(y, z) = \frac{\sum_i \left( n \min(R_i, R_{M(i)}) - L_i^2 \right)}{\sum_i L_i (n - L_i)}
$$

   FOCI adds the column with the largest coefficient and stops when it is $\le 0$. Here it runs on the 200 columns
   with the smallest Mann-Whitney p, on ranks scaled to $[0, 1]$ with seeded jitter to break ties, at most 30 steps.
   The metric is the number of columns chosen.

### Group 3: predictive
7. **CV AUROC, Top-K:** today's order, K chosen on held-out folds from $\{2, 5, 10, 20, 50, 100\}$ (E12 rule).
8. **CV AUROC, whole set:** the same model on all columns of the feature set, without selection.

Code: `methods/selection.py` (`azadkia_chatterjee`, `foci`), `evaluation/selection.py` (`interaction_information`,
`relieff_weights`); first used in E15.

## Enrichment of E15: ten metrics with different estimands
Same conventions (permutation-centred where marked). Signed AUROC deviation: $d_k = \hat A_k - 1/2$.

**Marginal**
8. **Chatterjee ξ density:** mean over columns of $\xi_n(z_k \to y)$. Samples are sorted by $z_k$ (ties broken at random);
   with binary $y$, $\xi_n = 1 - n S / (2 n_1 n_0)$, $S$ the number of label changes between neighbours. 0 iff
   independent, 1 iff $y$ is a function of $z_k$ (Chatterjee 2021); detects non-monotone dependence. 20 permutations.
9. **Dispersion density:** mean over columns of the Fligner–Killeen statistic on the column's scaled ranks (absolute
   deviations from each class's median, ranked, normal scores; `scipy.stats.fligner`). A difference in spread with the
   location removed (Anna Karenina effect). 5 permutations.
10. **Direction balance:** share of the AUROC-effect excess carried by columns higher in cases,
    $\sum_{d_k > 0} d_k^2$ over $\sum_k d_k^2$, both centred on 20 permutations; 1/2 = as many signals up as down.

**Conditional**
11. **Factor-adjusted association density:** mean over columns of the squared partial correlation of the column's
    ranks with $y$ given the 5 leading principal components of the feature set's centred scaled ranks (the factor
    adjustment of FarmTest, Fan et al. 2019). Signal beyond the shared, community-level factors. 20 permutations.
12. **Non-linear GCM:** for each of today's Top-10, $T_k = \sqrt{n} \, \bar R / \mathrm{sd}(R)$ with $R$ the product of the
    out-of-bag random-forest residuals of $\mathrm{rank}(z_k)$ and of $y$, both regressed on the other nine columns
    (Shah & Peters 2020); the metric is the mean of $T_k^2$ (about 1 under conditional independence). 5 permutations.
13. **Synergy (PID):** mean over Top-10 pairs of $I(y; b_k, b_l) - I(y; b_k) - I(y; b_l) + I_{\min}(y; b_k, b_l)$, the
    Williams–Beer synergy on zero / low / high bins with classes weighted 1/2. Interaction information is synergy
    minus redundancy; this keeps only the information the pair holds jointly. 20 permutations.
14. **Unique signal density:** mean over today's top 1,000 columns of the squared partial rank correlation with $y$
    given the column's most correlated other column among them (0 for an exact duplicate). 20 permutations.

**Predictive** (the same model as metrics 6–7; out of fold)
15. **Calibration slope:** slope of the logistic regression of $y$ on the logit of the whole-set model's out-of-fold
    probabilities (pooled over folds); 1 = calibrated spread, below 1 = overconfident.
16. **Signal outside the Top-100:** $(\mathrm{AUC}_{-100} - 1/2) / (\mathrm{AUC}_{\mathrm{whole}} - 1/2)$, with
    $\mathrm{AUC}_{-100}$ the whole-set model refitted without the training Top-100; not reported if
    $\mathrm{AUC}_{\mathrm{whole}} - 1/2 < 0.02$.
17. **Learning-curve ratio:** $(\mathrm{AUC}_{\mathrm{half}} - 1/2) / (\mathrm{AUC}_{\mathrm{whole}} - 1/2)$, with the
    model fitted on a stratified half of each training fold; same rule for small denominators.

Code: `evaluation/selection.py` (`chatterjee_xi_chunk`, `fligner_chunk`, `factor_adjusted_chunk`, `top_factors`,
`rank_gram`, `nonlinear_gcm`, `pid_synergy`, `unique_signal`, `calibration_slope`).

## Nested CV for the predictive metrics (E17)
- Outer: 5 repeats × stratified 5-fold. Everything that uses labels is fitted on the outer training rows only.
- Inner: stratified 10-fold on the outer training rows. Label-free steps fitted on the outer training rows (the
  partition, the aggregation, the column scaling) are reused in the inner folds; the Top-K ranking uses labels and is
  recomputed on each inner training set.
- Tuning: the setting with the smallest balanced log-loss of the pooled inner out-of-fold predictions (ties: stronger
  penalty, then smaller K), refit on the outer training rows, scored on the outer test fold.
- Whole-set model through its kernel: the scaled, class-balanced L2 logistic has its solution in the span of the
  training rows, so it is fitted on the n × n kernel $K = Z D^2 Z^\top + 1 1^\top$ ($D$: inverse training SD per
  column; $1 1^\top$: liblinear's penalized intercept). Every fit then costs a solve on at most a few hundred rows,
  whatever the number of columns.

## Six pipelines in nested CV (E18)
The E17 protocol, with one model throughout (the kernel L2 logistic) and six pipelines. Every pipeline except the
whole set is an ordering of the columns that uses $y$, so it is recomputed on every inner and outer training set. The
ordering is cut at $K \in \{2, 5, 10, 20, 50, 100, 200, 500, 1000\}$, capped at its length, and $K$ and $C$ are tuned
together. The model on the first $K$ columns is fitted exactly through their kernel $Z_K D_K^2 Z_K^\top + 1 1^\top$,
built incrementally along the ordering. The scale $D$ is fitted on the outer training rows and reused in the inner
folds (label-free).

| Pipeline | Ordering |
|---|---|
| Whole set | none (all columns; $C$ tuned) |
| Top-K Mann-Whitney | Mann-Whitney p, ascending (as E17) |
| Top-K pooled t | $\lvert t_k \rvert$, descending |
| mRMR, max redundancy | greedy, score $\mathrm{rel}(k) - \max_{s \in S} \mathrm{red}(k, s)$ |
| mRMR, mean redundancy | greedy, score $\mathrm{rel}(k) - \frac{1}{\lvert S \rvert} \sum_{s \in S} \mathrm{red}(k, s)$ |
| L1 ordering | entry order along the class-balanced L1 logistic path |

**Pooled t.** The Student two-sample statistic with pooled variance,

$$
t_k = \frac{\bar z_{k1} - \bar z_{k0}}{s_k \sqrt{1 / n_1 + 1 / n_0}}
$$

where $\bar z_{k1}$, $\bar z_{k0}$ are the class means and $s_k^2$ is the within-class sum of squared deviations
over $n - 2$; a constant column has $t_k = 0$. Its order is the order by $\lvert r_k \rvert$, the Pearson correlation
with $y$, because $t_k = r_k \sqrt{n - 2} / \sqrt{1 - r_k^2}$ (*known*). It is also the order of the L2 logistic
weights on the scaled columns as $C \to 0$ (*derived here*): at $w = 0$ every probability is $1/2$, so
$w_k / C \to \frac{n}{4} (\bar z_{k1} - \bar z_{k0}) / \sigma_k$ with $\sigma_k$ the total SD, and $\sigma_k^2$ is
$s_k^2$ plus a term in $(\bar z_{k1} - \bar z_{k0})^2$, which makes the weight increasing in $\lvert t_k \rvert$. This
is the marginal screening of FAIR (Fan & Fan 2008). Tested against scipy and a small-$C$ fit.

**mRMR** (Peng, Long & Ding 2005), on Spearman correlations of the training rows: $\mathrm{rel}(k)$ and
$\mathrm{red}(k, s)$ as in [notation.md](notation.md).
- Step 1 picks the most relevant column. Each later step picks the column with the largest score over the picked
  set $S$. Ties go to the more relevant column, then the smaller column index.
- The search is exact and lazy: $\mathrm{red} \ge 0$, so the score is at most $\mathrm{rel}(k)$. A step scans the
  columns in relevance order and stops at the first one with $\mathrm{rel}(k)$ at or below the best score so far.
  Redundancies are updated only for the scanned columns.
- With max redundancy, a column's score can only fall as picks are added, so a score computed against the first
  picks is an upper bound. Each step updates only the columns with the highest bounds until the best one is up to
  date (lazy greedy, Minoux 1978). Mean-redundancy scores have no such bound, so every scanned column is updated at
  each step. Same picks as the eager search (tested); 2.7× faster on WallenZD_2022 Identity.
- With max redundancy, a near-copy of a picked column scores about $\mathrm{rel}(k) - 1$, so it is not picked while
  any less redundant column remains. With mean redundancy its penalty is diluted by $1 / \lvert S \rvert$, so
  near-copies can return at large $K$ (*derived here*, sketch).
- Tested against a brute-force greedy that rescores every column at every step.

**L1 ordering.** The class-balanced L1 logistic (liblinear, intercept penalized as in the L2 model) on the scaled
columns, at 20 values of $C$ log-spaced from $C_{\min}$, the smallest $C$ that selects any column, to
$1000 \, C_{\min}$.
- In $\lambda = 1 / C$, an inactive column satisfies the KKT condition
  $\lvert \sum_i w_i (y_i - p_i) z_{ik} \rvert \le \lambda$, where $w_i$ is the balanced class weight. So
  $\lambda_{\max} = \max_k \lvert \sum_i w_i (y_i - 1/2) z_{ik} \rvert$; the intercept's gradient is 0 under
  balanced weights.
- At each $\lambda$, only a working set is fitted: the columns active earlier on the path and the columns violating
  the KKT condition at the previous solution (ever-active set with KKT checks, Tibshirani et al. 2012). Then the
  KKT condition is checked on all columns, and violators are added until none remain. The path therefore equals
  fits on all columns (tested), with no screen.
- liblinear stops by a relative criterion, which a large working set never meets closely. The sequential strong
  rule (fit the columns with gradient at least $2 \lambda - \lambda_{\mathrm{prev}}$; about $10^5$ of $5 \times 10^5$
  columns on JoS_2022 Identity) left KKT residuals of 16% of $\lambda$, and a refit on its own support lowered the
  objective. The working set (a few hundred columns) at tolerance $10^{-10}$ leaves residuals near $10^{-5}$ of
  $\lambda$, and is faster (Identity, one inner fold: 14 → 2 s on JoS_2022, 69 → 16 s on WallenZD_2022; *empirical*,
  E18 profiling, 2026-12-08).
- The tolerance is $10^{-8}$ (residuals near $10^{-3}$ of $\lambda$ on JoS_2022 Identity). At $10^{-10}$, liblinear
  reaches its iteration limit (10,000) on Bacteria collapse, whose few hundred dense, collinear columns make the
  coordinate descent slow. That limit made the folds 3–5 times slower than planned (*empirical*, E18 run 1,
  2026-12-09).
- Columns are ordered by the smallest $C$ at which they enter (ties: larger $\lvert w_k \rvert$, then column
  index). $K$ is capped at the path length, the number of columns that ever entered. At any single $C$, there is a
  solution with at most $\min(n, m)$ non-zero coefficients, and it is unique for columns in general position
  (Rosset, Zhu & Hastie 2004; Tibshirani 2013). The path length can still exceed $n$, since columns also leave.

**K curve** (secondary). For each ordering and each $K$, $C$ is tuned at that $K$ and refit on the outer training
rows: the outer AUROC as a function of model size.

**Decision rule** (since 2026-12-10; E18 was pre-registered with the Wilcoxon signed-rank test, see the research
log). Per comparison: the per-cohort AUROC difference to Identity $D_c$ (mean over the outer folds), with a
two-sided paired sign-flip test of the mean difference over cohorts (Fisher 1935; Pitman 1937). The primary family
is the 2 clusterings × 6 pipelines = 12 tests. Their p-values are adjusted by the Westfall-Young step-down max-T
(Westfall & Young 1993). Better: adjusted $p < 0.05$ and mean $D_c \geq +0.01$; worse: adjusted $p < 0.05$ and mean
$D_c \leq -0.01$.
- The statistic of a test is

$$
T = \frac{\lvert \sum_c D_c \rvert}{\sqrt{\sum_c D_c^2}} .
$$

- $\sum_c D_c^2$ is the same under every sign pattern, so $T$ is a monotone function of the paired $\lvert t \rvert$, and
  with one test the p-value is the exact permutation p-value of the paired t-test (*derived here*, tested). The size
  of each $D_c$ enters the statistic, not only its rank, and the scaling lets tests of different spread share one max.
- The null flips the sign of each cohort's whole row of 12 differences, which keeps the dependence between the
  tests. All $2^{15}$ patterns are enumerated, so there is no Monte Carlo error. Under the null, each cohort's row
  of differences is symmetric around 0; no normality is assumed. Strong FWER control rests on Westfall & Young's
  subset pivotality condition.
- One cohort with a large difference can dominate the mean, which the rank test was robust to.
- The collapse baselines are reported with raw p only.

## Held-out Top-K metrics (E19)
E15's Top-K metrics chose and measured the columns on the same labels, which flatters every Top-K, and a larger
feature set more (the largest of $m$ null statistics grows like $\sqrt{2 \log m}$). E19 chooses on the training rows
and measures on the held-out rows of the E18 outer folds (5 repeats × 5 folds).

**Procedure.** For a feature set, a metric $\mu$ and an outer fold $f$ with training rows $T_f$ and test rows $V_f$:
1. Compute $\mu_k(T_f)$ for every column.
2. Rank the columns by $\lvert \mu_k(T_f) \rvert$ for a signed metric, or by $\mu_k(T_f)$ for the information.
   Ties go by column index.
3. Take the first $K$ columns, $S_{f,K}$, and score the fold:

$$
H_{f,K} = \frac{1}{K} \sum_{k \in S_{f,K}} \mathrm{sign}\left( \mu_k(T_f) \right) \mu_k(V_f)
$$

The sign is 1 for the information. The CV score $\bar H_K$ is the mean of $H_{f,K}$ over the 25 folds. Its estimand
is the expected true strength of the columns that this selection picks from $0.8 n$ samples; it is 0 when no column
is associated with $y$. $K \in \{2, 5, 10, 20, 50, 100, 200, 500, 1000\}$ is capped at the set's number of columns in
the fold, so Bacteria collapse (163–288 columns per fold in E18) is its whole set at $K \ge 500$.

**Metrics.** One per family of the standard feature–outcome metrics:

| Metric | $\mu_k$ | Family (other members) |
|---|---|---|
| AUROC deviation | $\hat d_k = \hat A_k - 1/2$, ties count 1/2 | rank discrimination (Mann-Whitney U, Cliff's δ $= 2 \hat d_k$, rank-biserial r) |
| Pearson correlation | $\mathrm{cor}(z_k, y)$, 0 for a constant column | standardized mean difference (Cohen's d, t, F, Fisher score, signal-to-noise) |
| Balanced information | $\tilde I_k$ (below) | any difference between the class distributions (MI, G-test, KS, Cramér–von Mises, distance correlation) |

- Cohen's d orders the columns exactly as the correlation does: $d = r \sqrt{n (n - 2) / (n_1 n_0)} / \sqrt{1 - r^2}$.
- Left out:
  - Log fold change and the variance ratio are undefined when a class mean or SD is 0. That happens often for sparse
    raw columns on a 25-row test fold and rarely for cluster means.
  - Presence and dispersion followed the AUROC effect in E13–E15.
  - Knockoffs and the conditional randomization test need the whole conditional law of a column. A Gaussian
    knockoff of a zero-inflated column breaks the null symmetry, and more so for sparse raw columns.

**Training direction.** Signed metrics enter as $\mathrm{sign}(\mu_k(T_f)) \, \mu_k(V_f)$, never as
$\lvert \mu_k(V_f) \rvert$. The absolute value adds a positive bias about the size of the test SD, and that SD is
larger for dense columns (ties shrink the SD of $\hat A$).

**Bias on small test folds** (25–154 rows). Under permutations of the test labels, $\hat d_k$ and the correlation
have mean exactly 0 for every column:
- $U$ is an unbiased U-statistic (*known*).
- The correlation is linear in the labels given the column, and its denominator does not change (*derived here*).

The plug-in $\hat I_k$ is biased upward, and the bias depends on the bin counts. At $n = 25$ with 12 cases, a null
column with bins (23, 1, 1) has expectation 0.057 nats, (8, 8, 9) 0.044 and (0, 12, 13) 0.021. The centred
information subtracts the exact permutation expectation given the bin counts:

$$
\tilde I_k = \hat I_k - \sum_{b=1}^{3} h(c_{kb})
$$

with $c_{kb}$ the number of rows in bin $b$ and

$$
h(c) = \sum_x \mathrm{P}(X = x) \, g(x, c)
$$

where $X$ is hypergeometric (the number of cases among $c$ rows drawn from $n$ rows with $n_1$ cases), and
$g(x, c) = \frac{1}{2} p \log p + \frac{1}{2} q \log q - m \log m$ with $p = x / n_1$, $q = (c - x) / n_0$,
$m = (p + q) / 2$. This is exact because the balanced information is a sum of one term per bin, and each term
depends only on that bin's case count (*derived here*). It is the expected mutual information of adjusted MI (Vinh,
Epps & Bailey 2010), here with class weights 1/2. The training ranking uses $\tilde I_k$ too, so rare columns are not
preferred there.

The bin thresholds (the median of the non-zero training values) are fixed on the training rows and applied to the
test rows. A column constant on the test rows scores 0 on all three metrics.

**Caveat of the bins** (*derived here*, checked numerically). A dense column is seen through a median split. For a
normal shift with AUROC 0.60, the balanced information is 0.0159 nats but the bins give 0.0102. A presence shift with
the same AUROC loses nothing (0.0203). So the binned information understates dense cluster means against sparse raw
columns.

**All-samples score (no CV).** The same Top-K mean with everything on all $n$ samples of a cohort: the prevalence
filter and the partition (scope `full`), the bin thresholds, the ranking and the measurement. For a signed metric it is
the mean of $\lvert \mu_k \rvert$ over the Top-K. This is how E15 scored its Top-K metrics. Its value under no signal is
not 0 but the mean of the K largest null statistics, so it is read next to $\bar H_K$ (figures with shared axes), not
alone.

**Secondary quantities**
- *Inflation:* the training mean of the same Top-K minus $\bar H_K$. It is the bias of an in-sample evaluation.
- *Null check:* the same computation with the labels permuted within the training rows and within the test rows (one
  permutation per fold). $\bar H_K$ should be within 2 SE of 0 for every set.
- *Agreement:* the E15 rule. Per cohort, take the Spearman correlation over the sets between two metrics, then the
  median over cohorts; at least 0.8 means interchangeable.

Code: `evaluation/selection.py` (`column_metrics`, `expected_bin_information`, `top_k_order`, `top_k_means`),
`methods/statistical_tests.py` (`nonzero_median`, `value_bins` with given thresholds), `experiments/heldout_top_k.py`.
Tested by brute force: sklearn and numpy for the AUROC and the correlation, counted bins for the information, all
126 label vectors for the exact null means.
