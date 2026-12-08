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
