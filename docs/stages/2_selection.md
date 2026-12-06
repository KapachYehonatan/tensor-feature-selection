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
