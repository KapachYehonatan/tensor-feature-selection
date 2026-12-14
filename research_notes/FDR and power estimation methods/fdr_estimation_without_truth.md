# Data-driven estimation of FDR / FDP without ground truth

Verification legend (applies to every citation below):
- **[V]**: bibliographic details and the stated claim were confirmed in this session (web search or page fetch).
- **[U]**: comes from domain knowledge. The citation is standard, but its volume, pages or DOI and the stated detail were **not** re-checked in this session. Verify before quoting in the thesis.

Notation used throughout: $m$ tests, $m_0$ true nulls, $\pi_0 = m_0/m$, $\pi_1 = 1 - \pi_0$. For a threshold $t$, $R(t)$ is the number of discoveries and $V(t)$ the number of false discoveries. $\mathrm{FDP} = V / \max(R, 1)$ (realized, random), $\mathrm{FDR} = E[\mathrm{FDP}]$, $\mathrm{pFDR} = E[V/R \mid R > 0]$, $\mathrm{mFDR} = E[V]/E[R]$. FDX means control of $P(\mathrm{FDP} > \gamma)$.

## 1. Permutation / resampling plug-in estimators (SAM, Storey–Tibshirani q-values, Efron et al. 2001) and their accuracy

### Takeaway
The permutation plug-in estimates $E[V(t)]$ by the average number of permuted statistics past $t$ and divides by the observed $R(t)$. It therefore estimates an FDR or mFDR-type quantity, not the realized FDP. Its main bias is **conservative**: permuting non-null features inflates the null count, most for mean-difference statistics and least for t-statistics. Under correlation it remains roughly unbiased for $E[V]$, but the realized FDP scatters widely around it. Hemerik & Goeman (2018) turn SAM into an exact $(1-\alpha)$ upper confidence bound for the FDP.

### Cited Findings

**Formulas.** The SAM statistic, with fudge constant $s_0$, keeps features with tiny variance from dominating:

$$
d_i = \frac{\bar{x}_{i,1} - \bar{x}_{i,2}}{s_i + s_0}
$$

This is the plug-in estimate with $B$ label permutations (SAM originally used the median rather than the mean of the permuted counts, and later versions multiply by $\hat{\pi}_0$):

$$
\hat{\mathrm{FDR}}(t) = \hat{\pi}_0 \, \frac{\frac{1}{B}\sum_{b=1}^{B} \#\{i : \lvert T_i^{*b} \rvert \ge t\}}{\max\left(1, \#\{i : \lvert T_i \rvert \ge t\}\right)}
$$

Storey & Tibshirani (2003) used pooled permutation p-values, followed by $\hat{\mathrm{FDR}}(t) = \hat{\pi}_0 m t / R(t)$:

$$
p_i = \frac{1}{mB}\sum_{b=1}^{B} \#\{j : \lvert T_j^{*b} \rvert \ge \lvert T_i \rvert\}
$$

Efron et al. (2001) use the two-groups posterior, with $f_0$ estimated from permutations and $\pi_0$ bounded above by $\min_z f(z)/f_0(z)$:

$$
p_1(z) = 1 - \pi_0 \frac{f_0(z)}{f(z)}
$$

**Sources and findings.**
- Tusher, Tibshirani & Chu (2001), "Significance analysis of microarrays applied to the ionizing radiation response", PNAS 98(9):5116–5121. SAM statistic $d_i$ with $s_0$, asymmetric cutoffs via $\Delta$, and FDR taken as the median number of falsely called genes across permutations divided by the number called. — [U] [doi:10.1073/pnas.091062498](https://doi.org/10.1073/pnas.091062498)
- Storey & Tibshirani (2003), "Statistical significance for genomewide studies", PNAS 100(16):9440–9445. Introduces the q-value $q(p_i) = \min_{t \ge p_i} \hat{\mathrm{FDR}}(t)$ and a cubic-spline $\hat{\pi}_0$, and argues the estimates are conservative under "weak dependence". — [U] [doi:10.1073/pnas.1530509100](https://doi.org/10.1073/pnas.1530509100)
- Efron, Tibshirani, Storey & Tusher (2001), "Empirical Bayes analysis of a microarray experiment", JASA 96(456):1151–1160. The two-groups model with a permutation null. — [U] [doi:10.1198/016214501753382129](https://doi.org/10.1198/016214501753382129)
- Jiao & Zhang (2008), "On correcting the overestimation of the permutation-based false discovery rate estimator", Bioinformatics 24(15):1655–1661, doi:10.1093/bioinformatics/btn310. It addresses the overestimation of the permutation FDR estimator. — [V] [PMC2638866](https://pmc.ncbi.nlm.nih.gov/articles/PMC2638866)
- The earlier note by Yang Xie et al. (2005) found the standard permutation FDR estimator biased upward, with overestimation **most severe for the sample-mean statistic and least for the t-statistic**. Xie later published a comment on Jiao & Zhang. — [V, as summarized in the Jiao & Zhang record] [PMC2638866](https://pmc.ncbi.nlm.nih.gov/articles/PMC2638866); [UMN record of the 2005 note](https://experts.umn.edu/en/publications/a-note-on-using-permutation-based-false-discovery-rate-estimates-/)
  - Citation: Xie, Pan & Khodursky (2005), "A note on using permutation-based false discovery rate estimates to compare different analysis methods for microarray data", Bioinformatics 21(23):4280–4288. The brief lists the authors as "Xie, Pan & Shen", but my recollection is Xie, **Pan & Khodursky**; the author list was not confirmed. The paper's remedy, as I recall it, is to build the permutation null only from features judged likely null. — [U]
- Hemerik & Goeman (2018), "False discovery proportion estimation by permutations: confidence for significance analysis of microarrays", JRSS-B 80(1):137–155, doi:10.1111/rssb.12238.
  - The paper gives **$(1-\alpha)$ confidence upper bounds for the FDP** of SAM-type rejection sets. It rests on a general result on exact testing with randomly sampled permutations, which extends Phipson & Smyth (2010), and tightens the bounds by closed testing. — [V] [OUP](https://academic.oup.com/jrsssb/article/80/1/137/7048415); [RePEc](https://ideas.repec.org/a/bla/jorssb/v80y2018i1p137-155.html)
  - Software: R package **confSAM** on CRAN, which computes "estimates and confidence bounds for the False Discovery Proportion". — [V] [confSAM manual](https://archive.linux.duke.edu/cran/web/packages/confSAM/refman/confSAM.html)
  - Construction (my recollection, not checked): $V(t)$ is bounded by the $(1-\alpha)$-quantile of the permuted rejection counts $R^{*b}(t)$, rather than by their mean or median as in SAM.
- Accuracy under dependence:
  - Owen (2005), "Variance of the number of false discoveries", JRSS-B 67(3):411–426, quantified the variance of the number of discoveries under arbitrary correlation. Qiu & Yakovlev (2006) showed through simulation that correlation strongly affects FDR estimators. — [V, as summarized in Schwartzman & Lin 2011] [PMC3412603](https://pmc.ncbi.nlm.nih.gov/articles/PMC3412603)
  - Lu & Perkins (2007), BMC Bioinformatics 8:157, propose resampling to stabilize $\hat{\pi}_0$ under strong correlation. Kim & van de Wiel (2008), BMC Bioinformatics 9:114, study how dependence affects high-dimensional multiple testing. — [V, existence and topic from search] [Lu & Perkins](https://pmc.ncbi.nlm.nih.gov/articles/PMC1890303); [Kim & van de Wiel](https://link.springer.com/content/pdf/10.1186/1471-2105-9-114.pdf)
- Ploner, Calza, Gusnanto & Pawitan (2006), "Multidimensional local false discovery rate for microarray studies", Bioinformatics. A permutation-null mixture model in two dimensions (statistic and its standard error). It targets features with small variance, which produce excess false positives under a one-dimensional FDR. — [V] [IBC2006 abstract](https://jhanley.biostat.mcgill.ca/IBC2006/Abstracts/pdf/142.pdf); [UniBS record](https://iris.unibs.it/handle/11379/24046)
- Pawitan, Michiels, Koscielny, Gusnanto & Ploner (2005), "False discovery rate, sensitivity and sample size for microarray studies", Bioinformatics 21(13):3017–3024. — [U]

### Inferences
- **Estimand.** The permuted count estimates $E[V(t)]$ under the complete null. Dividing by the observed $R(t)$ gives an estimate of $E[V(t)]/R(t)$, which is neither FDR nor FDP exactly; with many tests and weak dependence it is close to mFDR.
- **Why non-nulls inflate the null count.** Permuting labels of a feature with a real shift mixes the two groups. A mean difference then has more spread than under the null, so permuted counts exceed what true nulls alone would give. This bias is conservative. For the t-statistic the pooled variance in the denominator absorbs part of the shift, so the effect is smaller, consistent with the Xie et al. finding above.
- **Same-sign identity.** Pooled permutation p-values plugged into $\hat{\pi}_0 m t / R(t)$ give exactly the plug-in formula above. SAM and the q-value permutation approach are the same estimator up to how $\hat{\pi}_0$ is chosen.
- **Pooling across heterogeneous features.** This step assumes all features share one null distribution of the statistic. That fails for sparse, zero-inflated features: a column with 3 nonzero entries has a very different, discrete permutation null from a column with 300. The pooled null then misstates tail probabilities feature by feature. Rare features with near-zero variance are the "small variance, excess false positives" case flagged by Ploner et al. (2006).
- **Ties.** With discrete statistics, counting $\lvert T^{*} \rvert \ge t$ with non-strict inequality is conservative. Many tied observed statistics make $R(t)$ jump, so $\hat{\mathrm{FDR}}(t)$ is a step function with large jumps.
- **Cost at scale.** For $10^5$–$10^6$ tests the estimator is cheap if the statistics are vectorised across features (cost $B \times m$). What it lacks is a statement about how far the realized FDP can be from the estimate.

### Gaps
- Pawitan, Calza & Ploner (2006), "Estimation of false discovery proportion under general dependence", Bioinformatics 22(24), could not be confirmed. A targeted search returned other papers, and the title and venue remain my unverified recollection.
- The exact correction proposed by Jiao & Zhang (2008) was not read in full text.
- The exact author list of the 2005 "note" (Shen vs Khodursky) was not confirmed.
- No paper was found that analyses permutation plug-in FDR accuracy for zero-inflated count data at $10^5$–$10^6$ features.

## 2. $\pi_0$ estimators and their behaviour under dependence

### Takeaway
Most $\pi_0$ estimators are **biased upward** because of the identifiability bound $\pi_0 \le \min f$: Storey-$\lambda$, the smoother and bootstrap variants, Langaas' convex estimator, Pounds–Cheng, and Efron's zero assumption. That bias is conservative for FDR. The upward bias holds *in expectation* whatever the dependence, but under strong dependence the realized $\hat{\pi}_0$ has large variance and can fall well below $\pi_0$ in a given dataset. Only a few constructions give honest **lower confidence bounds on the number of non-nulls**: Meinshausen & Rice (2006) under independence, and Meinshausen & Bühlmann (2005) via permutations under arbitrary dependence. Discrete or tied p-values need special estimators (Liang 2016).

### Cited Findings

**Formulas.** Storey's estimator:

$$
\hat{\pi}_0(\lambda) = \frac{\#\{i : p_i > \lambda\}}{m(1-\lambda)}
$$

Its expectation, with $F_1$ the CDF of non-null p-values, requires only marginally uniform null p-values:

$$
E\left[\hat{\pi}_0(\lambda)\right] = \pi_0 + \pi_1 \frac{1 - F_1(\lambda)}{1-\lambda} \ge \pi_0
$$

Storey's plug-in FDR estimate:

$$
\hat{\mathrm{FDR}}_\lambda(t) = \frac{\hat{\pi}_0(\lambda)\, m\, t}{\max\left(R(t), 1\right)}
$$

The Storey–Taylor–Siegmund modification used for finite-sample control:

$$
\hat{\pi}_0^{*}(\lambda) = \frac{\#\{i : p_i > \lambda\} + 1}{m(1-\lambda)}
$$

Meinshausen & Rice lower bound, with $F_m$ the empirical CDF of the p-values, $\delta(t)$ a bounding function (e.g. $\sqrt{t(1-t)}$) and $\beta_{m,\alpha}$ calibrated under uniformity:

$$
\hat{\pi}_1 = \sup_{t \in (0,1)} \frac{F_m(t) - t - \beta_{m,\alpha}\, \delta(t)}{1-t}
$$

**Sources and findings.**
- Storey (2002), "A direct approach to false discovery rates", JRSS-B 64(3):479–498. Defines $\hat{\pi}_0(\lambda)$ and $\hat{\mathrm{FDR}}_\lambda(t)$ and proves $E[\hat{\mathrm{FDR}}_\lambda(t)] \ge \mathrm{FDR}(t)$ under independence. — [U] [doi:10.1111/1467-9868.00346](https://doi.org/10.1111/1467-9868.00346)
- Storey, Taylor & Siegmund (2004), "Strong control, conservative point estimation and simultaneous conservative consistency of false discovery rates: a unified approach", JRSS-B 66(1):187–205.
  - Under independence, the "+1" estimator gives a conservative point estimate and finite-sample FDR control when thresholding at $\alpha$.
  - Under "weak dependence" (convergence of the empirical null and alternative CDFs), the estimates are asymptotically simultaneously conservative over $t \ge \delta > 0$.
  - $\lambda$ is chosen by bootstrap.
  - [U] [doi:10.1111/j.1467-9868.2004.00439.x](https://doi.org/10.1111/j.1467-9868.2004.00439.x)
- Schwartzman & Lin (2011), "The effect of correlation in false discovery rate estimation", Biometrika 98(1):199–214, doi:10.1093/biomet/asq075. Uses the Storey et al. estimator as benchmark.
  - It derives approximations for the **mean, variance, distribution and quantiles** of the standard FDR estimator under arbitrary correlation.
  - It gives a necessary condition for consistency as $m \to \infty$ and shows the condition is **violated under exchangeable correlation**.
  - [V] [PMC3412603](https://pmc.ncbi.nlm.nih.gov/articles/PMC3412603); [RePEc](https://ideas.repec.org/a/oup/biomet/v98y2011i1p199-214.html)
- Langaas, Lindqvist & Ferkingstad (2005), "Estimating the proportion of true null hypotheses, with application to DNA microarray data", JRSS-B 67(4):555–572.
  - Nonparametric MLE of the p-value density under a convex, decreasing constraint, with $\hat{\pi}_0 = \hat{f}(1)$; implemented as `limma::convest`.
  - It assumes non-null p-values have a decreasing density.
  - [U] [doi:10.1111/j.1467-9868.2005.00515.x](https://doi.org/10.1111/j.1467-9868.2005.00515.x)
- Pounds & Cheng:
  - (2004), "Improving false discovery rate estimation", Bioinformatics 20(11):1737–1745. SPLOSH, a spacings-LOESS fit of the p-value histogram. — [U] [doi:10.1093/bioinformatics/bth160](https://doi.org/10.1093/bioinformatics/bth160)
  - (2006), "Robust estimation of the false discovery rate", Bioinformatics 22(16):1979–1987. $\hat{\pi}_0 = \min(1, 2\bar{p})$, designed to stay conservative when null p-values are not uniform (one-sided tests, discrete tests). — [U] [doi:10.1093/bioinformatics/btl328](https://doi.org/10.1093/bioinformatics/btl328)
- Meinshausen & Rice (2006), "Estimating the proportion of false null hypotheses among a large number of independently tested hypotheses", AoS 34(1):373–393. Gives a $(1-\alpha)$ lower confidence bound for $\pi_1$ via bounding functions of the uniform empirical process, assuming independence. — [U] [doi:10.1214/009053605000000741](https://doi.org/10.1214/009053605000000741)
- Meinshausen & Bühlmann (2005), "Lower bounds for the number of false null hypotheses for multiple testing of associations under general dependence structures", Biometrika 92(4):893–907.
  - A probabilistic lower bound on the number of false nulls, **valid under general and unknown dependence**.
  - It needs a permutation structure, as in tests of association.
  - It is described as "tight … even under strong dependence".
  - [V] [RePEc](https://econpapers.repec.org/RePEc:oup:biomet:v:92:y:2005:i:4:p:893-907); [ETH PDF](https://stat.ethz.ch/Manuscripts/buhlmann/multitest.pdf)
- Jin & Cai (2007), "Estimating the null and the proportion of nonnull effects in large-scale multiple comparisons", JASA 102(478):495–506.
  - Estimates the empirical null $N(\mu_0, \sigma_0^2)$ and $\pi_0$ from the empirical characteristic function of z-values.
  - It is consistent in sparse regimes where histogram-based methods are not.
  - Jin (2008, JRSS-B 70(3):461–493) gives uniformly consistent estimators of the proportion of non-zero normal means.
  - [U] [doi:10.1198/016214507000000167](https://doi.org/10.1198/016214507000000167)
- Blanchard & Roquain (2009), "Adaptive false discovery rate control under independence and dependence", JMLR 10:2837–2871. Shows that plug-in ($\hat{\pi}_0$-adaptive) procedures valid under independence can **lose FDR control under positive dependence** (equicorrelated Gaussian simulations), and proposes adaptive procedures that keep control. — [U] [JMLR](https://jmlr.org/papers/v10/blanchard09a.html)
- Friguet & Causeur (2011), "Estimation of the proportion of true null hypotheses in high-dimensional data under dependence", Computational Statistics & Data Analysis 55(9):2665–2676. A factor-adjusted $\hat{\pi}_0$. — [U]
- Liang (2016), "False discovery rate estimation for large-scale homogeneous discrete p-values", Biometrics 72(2):639–648, doi:10.1111/biom.12429.
  - A class of **conservative** $\pi_0$ and FDR estimators for discrete p-values with a common support.
  - Conservativeness is proved under independence and extended to a form of weak dependence.
  - Implemented in the R package **DiscreteQvalue** (option "Liang").
  - Cousido-Rocha et al. (JRSS-C 2022; arXiv:2006.01882) compare improved q-values for discrete uniform and homogeneous tests.
  - [V] [RePEc](https://econpapers.repec.org/RePEc:bla:biomet:v:72:y:2016:i:2:p:639-648); [DiscreteQvalue manual](https://ftp.fau.de/cran/web/packages/DiscreteQvalue/refman/DiscreteQvalue.html); [arXiv:2006.01882](https://arxiv.org/pdf/2006.01882)
- The `qvalue` R package: `pi0est()` uses a grid of $\lambda$ (default 0.05 to 0.95) with `pi0.method = "smoother"` (default) or `"bootstrap"`. — [U] [Bioconductor qvalue](https://bioconductor.org/packages/qvalue)

### Inferences
- **The bias is in expectation only.** The displayed expectation identity uses linearity alone, so $\hat{\pi}_0(\lambda)$ is upward-biased under *any* dependence when null p-values are marginally uniform or super-uniform. What dependence breaks is concentration.
  - With positively correlated nulls, the null p-value histogram in one dataset can be tilted.
  - When the realized null z-values are narrower than $N(0,1)$, few null p-values are small and many are large, so $\hat{\pi}_0 > \pi_0$.
  - When they are wider, $\hat{\pi}_0$ can fall below $\pi_0$ and the FDR estimate becomes anti-conservative in that dataset.
  - This matches the non-consistency result of Schwartzman & Lin (2011) and the loss of control reported by Blanchard & Roquain (2009).
- **Discrete and zero-inflated data.**
  - Discrete null p-values are super-uniform, so $\hat{\pi}_0(\lambda)$ is inflated further: conservative, with lost power.
  - Features that are untestable or nearly so (all zeros, or a single nonzero entry) give p-values at or near 1. They push $\hat{\pi}_0$ toward 1 and can make the raw $\hat{\pi}_0$ exceed 1 before truncation.
  - Removing them by a filter that is independent of the test statistic under the null is the standard fix. See Bourgon, Gentleman & Huber (2010), "Independent filtering increases detection power for high-throughput experiments", PNAS 107(21):9546–9551. — [U] [doi:10.1073/pnas.0914005107](https://doi.org/10.1073/pnas.0914005107)
- **Honest lower bounds.** Meinshausen & Bühlmann (2005) is the only $\pi_1$ construction among those found that is valid under arbitrary dependence; it pays for this with a permutation requirement. It is natural to pair it with the permutation FDP bounds in section 6.

### Gaps
- The actual simulation evidence in Blanchard & Roquain (2009) and Friguet & Causeur (2011) was not re-read.
- No source was found that benchmarks $\pi_0$ estimators specifically on zero-inflated count data (e.g. microbiome) at $10^5$+ features.
- Whether Pounds & Cheng (2006) explicitly targets discrete p-values is my recollection only.

## 3. Local fdr, empirical null, and correlation (Efron 2004, 2007, 2010)

### Takeaway
Efron's two-groups framework estimates $\mathrm{fdr}(z) = \pi_0 f_0(z)/f(z)$ with an **empirical null** $f_0 = N(\delta_0, \sigma_0^2)$ fitted to the central peak of the z-histogram. Under correlation, the *realized* null distribution in a given dataset can be much wider or narrower than $N(0,1)$. Efron (2007) therefore proposes reporting FDR *conditional* on a dispersion variate $A$, which estimates something much closer to the realized FDP than the unconditional FDR does. The usual $\pi_0$ step ("zero assumption") is conservative. A spike of tied z-values from zero-inflated features can, however, distort central matching in the anti-conservative direction (my inference).

### Cited Findings

**Formulas.** The two-groups mixture:

$$
f(z) = \pi_0 f_0(z) + (1-\pi_0) f_1(z)
$$

Local false discovery rate:

$$
\mathrm{fdr}(z) = \frac{\pi_0 f_0(z)}{f(z)}
$$

Tail-area false discovery rate:

$$
\mathrm{Fdr}(z) = \frac{\pi_0 F_0(z)}{F(z)}
$$

Set-level ("Bayesian") estimate for any rejection set $\mathcal{R}$, which estimates the posterior expected FDP (mFDR-type):

$$
\hat{\mathrm{FDR}}(\mathcal{R}) = \frac{1}{\lvert \mathcal{R} \rvert} \sum_{i \in \mathcal{R}} \hat{\mathrm{fdr}}(z_i)
$$

**Sources and findings.**
- Efron (2004), "Large-scale simultaneous hypothesis testing: the choice of a null hypothesis", JASA 99(465):96–104.
  - Argues the theoretical $N(0,1)$ null can be badly wrong in large-scale studies. The reasons given are failed mathematical assumptions, correlation across features, correlation across samples, and unobserved covariates.
  - Proposes estimating $f_0$ from the central peak by "central matching" (a quadratic fit to $\log f$ near 0) or by MLE on a truncated central region.
  - Implemented in the R package `locfdr` (`nulltype` 0 = theoretical, 1 = MLE, 2 = central matching).
  - [U] [doi:10.1198/016214504000000089](https://doi.org/10.1198/016214504000000089)
- Efron (2007), "Correlation and large-scale simultaneous significance testing", JASA 102(477):93–103.
  - Correlation among features makes the realized null distribution of z-values wider or narrower than $N(0,1)$.
  - The effect is summarized by a *dispersion variate* $A$, whose variance is governed by the root-mean-square correlation $\alpha$, which can be estimated from the data.
  - He proposes a conditional $\mathrm{Fdr}(x \mid A)$ that can differ greatly from the unconditional FDR.
  - [U] [doi:10.1198/016214506000001211](https://doi.org/10.1198/016214506000001211)
- Efron (2010), "Correlated z-values and the accuracy of large-scale statistical estimates", JASA 105(491):1042–1055. Variance formulas for empirical CDF-based estimates (including $\hat{\mathrm{Fdr}}$) under correlation, expressed through the rms correlation. — [U] [doi:10.1198/jasa.2010.tm09129](https://doi.org/10.1198/jasa.2010.tm09129)
- Efron (2007), "Size, power and false discovery rates", AoS 35(4):1351–1377. Delta-method accuracy of $\hat{\mathrm{fdr}}$ and $\hat{\mathrm{Fdr}}$. — [U] [doi:10.1214/009053606000001460](https://doi.org/10.1214/009053606000001460)
- Efron (2010), *Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction*, Cambridge University Press (IMS Monographs 1). Book-length treatment of the material above, including conditional FDR, the empirical null and the effects of correlation. — [U] [doi:10.1017/CBO9780511761362](https://doi.org/10.1017/CBO9780511761362)
- Sun & Cai:
  - (2007), "Oracle and adaptive compound decision rules for false discovery rate control", JASA 102(479):901–912. Ranks by the local fdr and rejects while the running mean of $\hat{\mathrm{fdr}}$ stays at or below $\alpha$, i.e. thresholds the set-level estimate above. — [U] [doi:10.1198/016214507000000545](https://doi.org/10.1198/016214507000000545)
  - (2009), "Large-scale multiple testing under dependence", JRSS-B 71(2):393–424. A hidden-Markov-model local index of significance for chain-dependent tests. — [U] [doi:10.1111/j.1467-9868.2008.00694.x](https://doi.org/10.1111/j.1467-9868.2008.00694.x)
- Related estimators:
  - Strimmer (2008), "fdrtool", BMC Bioinformatics 9:303. A modified Grenander density with an empirical null. — [U] [doi:10.1186/1471-2105-9-303](https://doi.org/10.1186/1471-2105-9-303)
  - Stephens (2017), "False discovery rates: a new deal", Biostatistics 18(2):275–294 (ashr). Replaces the zero assumption with a unimodal effect-size prior, which gives less conservative $\hat{\pi}_0$. — [U] [doi:10.1093/biostatistics/kxw041](https://doi.org/10.1093/biostatistics/kxw041)

### Inferences
- **Estimand.**
  - Unconditional $\hat{\mathrm{Fdr}}$ and $\hat{\mathrm{fdr}}$ estimate Bayes or mFDR quantities.
  - With the *empirical* null, the estimate adapts to the realized dispersion of the null z-values, so it targets something closer to the realized FDP. This is Efron's motivation and is equivalent in spirit to conditioning on $A$.
  - With the *theoretical* null under strong correlation, the estimate can be badly off in either direction in a given dataset.
- **Bias direction.**
  - The zero assumption (non-nulls have negligible density at the centre) makes $\hat{\pi}_0$ biased upward, which is conservative.
  - If signals are many and small, the empirical null absorbs them: $\sigma_0$ is overestimated, which is conservative but costs power.
- **Zero-inflated data with ties (my inference).**
  - A large mass of identical z-values, e.g. many features with $p = 1$ mapped to $z = 0$ or identical discrete statistics, creates a spike at the centre.
  - Central matching then underestimates $\sigma_0$. A too-narrow $f_0$ makes tail $\hat{\mathrm{fdr}}$ too small, which is **anti-conservative**.
  - The Poisson-regression density fit in `locfdr` also assumes a smooth $f$.
  - Filtering untestable features and checking the central fit is therefore essential.
- **Scale.** Large $m$ ($10^5$–$10^6$) is the regime this framework is built for. Histogram density estimation becomes very accurate, and the remaining error is dominated by correlation (Efron 2010).

### Gaps
- The exact first-order formula linking the realized null CDF to $A$ in Efron (2007) was not re-derived from the paper, so it is omitted rather than risk a wrong expression.
- No study was found that evaluates the empirical null on heavily tied or zero-inflated test statistics.

## 4. FDP estimation under arbitrary dependence via factor models (Fan–Han–Gu, Leek–Storey, Friguet et al., Sun–Cai)

### Takeaway
If dependence among test statistics comes mostly from a few latent factors, then **conditioning on the realized factors** makes the remaining dependence weak. The realized FDP can then be estimated consistently, not just the FDR. Fan, Han & Gu (2012) do this with known covariance and Fan & Han (2017) with covariance estimated via POET. Leek & Storey (2008) and Friguet et al. (2009) take the related route of adjusting the statistics so that standard FDR tools apply. These methods are asymptotic, rely on a factor or approximately Gaussian structure, and are not finite-sample conservative.

### Cited Findings

**Formulas (Fan–Han–Gu principal factor approximation, as I recall the paper).** The test statistics are $Z \sim N(\mu, \Sigma)$. Writing $\Sigma = \sum_j \lambda_j \gamma_j \gamma_j^{\top}$ and keeping $k$ factors gives

$$
Z_i = \mu_i + b_i^{\top} W + K_i
$$

where $b_i = (\sqrt{\lambda_1}\gamma_{1i}, \ldots, \sqrt{\lambda_k}\gamma_{ki})^{\top}$, $W \sim N(0, I_k)$ are the common factors and $K$ is weakly dependent. With $\eta_i = b_i^{\top} W$, $a_i = (1 - \lVert b_i \rVert^2)^{-1/2}$ and $z_{t/2} = \Phi^{-1}(t/2)$, the realized FDP of the rule "reject if $p_i \le t$" is approximated by

$$
\mathrm{FDP}_A(t) = \frac{\sum_{i \in \mathcal{H}_0} \left[ \Phi\left(a_i (z_{t/2} + \eta_i)\right) + \Phi\left(a_i (z_{t/2} - \eta_i)\right) \right]}{R(t)}
$$

To make this usable, $W$ is estimated by a robust ($L_1$) regression of $Z$ on the $b_i$, since sparse $\mu$ acts like outliers. The sum over $\mathcal{H}_0$ is replaced by a sum over all $i$, which slightly overestimates.

**Sources and findings.**
- Fan, Han & Gu (2012), "Estimating false discovery proportion under arbitrary covariance dependence", JASA 107(499):1019–1035; arXiv:1010.6056.
  - Derives an approximate expression for the FDP under a common threshold and gives a **consistent estimate of the realized FDP**.
  - The method is principal factor approximation, which subtracts common dependence and weakens the correlation structure.
  - [V] [PMC3983872](https://pmc.ncbi.nlm.nih.gov/articles/PMC3983872); [arXiv:1010.6056](https://arxiv.org/pdf/1010.6056v1)
  - DOI 10.1080/01621459.2012.720478. — [U]
- Fan & Han (2017), "Estimation of the false discovery proportion with unknown dependence", JRSS-B 79(4):1143–1164, doi:10.1111/rssb.12204; arXiv:1305.7007.
  - Removes the known-covariance restriction using approximate factor models and POET covariance estimators. Unknown dependence enters through the estimated eigenvalues and eigenvectors and the estimated marginal variances.
  - Covers banded or sparse covariance and (conditionally) sparse precision matrices, and relaxes multivariate normality.
  - A later paper notes that it requires the estimated covariance structure to be "precise enough".
  - [V] [arXiv:1305.7007](https://arxiv.org/abs/1305.7007); [RePEc](https://ideas.repec.org:443/a/bla/jorssb/v79y2017i4p1143-1164.html); [arXiv:2207.01619](https://arxiv.org/pdf/2207.01619)
- Fan, Ke, Sun & Zhou (2019), "FarmTest: factor-adjusted robust multiple testing with approximate false discovery control", JASA 114(528):1880–1893. Factor adjustment with robust (Huber) estimation for heavy tails, and approximate FDP or FDR control. — [U] [doi:10.1080/01621459.2018.1527700](https://doi.org/10.1080/01621459.2018.1527700)
- Leek & Storey:
  - (2008), "A general framework for multiple testing dependence", PNAS 105(48):18718–18723. Dependence is modelled through a low-dimensional "dependence kernel" of latent variables. Conditional on it, the tests are independent, so standard FDR and q-value estimates apply to the adjusted tests. The kernel is estimated by surrogate variable analysis. — [U] [doi:10.1073/pnas.0808709105](https://doi.org/10.1073/pnas.0808709105)
  - (2007), "Capturing heterogeneity in gene expression studies by surrogate variable analysis", PLoS Genetics 3(9):e161. — [U] [doi:10.1371/journal.pgen.0030161](https://doi.org/10.1371/journal.pgen.0030161)
- Friguet, Kloareg & Causeur (2009), "A factor model approach to multiple testing under dependence", JASA 104(488):1406–1415. Fits a factor model to the residuals and computes factor-adjusted test statistics, giving more stable $\hat{\pi}_0$ and lower FDP variance (R package FAMT). — [U] [doi:10.1198/jasa.2009.tm08332](https://doi.org/10.1198/jasa.2009.tm08332)
- Related latent-confounder methods:
  - Sun, Zhang & Owen (2012), AoAS, LEAPP. — [U]
  - Wang, Zhao, Hastie & Owen (2017), "Confounder adjustment in multiple hypothesis testing", AoS 45(5):1863–1894 (CATE). — [U] [doi:10.1214/16-AOS1511](https://doi.org/10.1214/16-AOS1511)
  - Gerard & Stephens (2020), Biostatistics (MOUTHWASH: empirical Bayes FDR with unwanted variation). — [U]
- Recent: "Asymptotic uncertainty of false discovery proportion" (arXiv:2207.00926) and its dependent-t-test version (arXiv:2207.01619) study the asymptotic distribution and variance of the FDP under dependence. — [V, titles only] [arXiv:2207.00926](https://arxiv.org/pdf/2207.00926); [arXiv:2207.01619](https://arxiv.org/pdf/2207.01619)

### Inferences
- **Estimand.** Fan–Han–Gu and Fan–Han target the **realized FDP**, which is unusual among estimators. Their guarantee is consistency ($\hat{\mathrm{FDP}} - \mathrm{FDP} \to 0$), not conservativeness.
- **Bias direction.** Replacing the null sum by a sum over all features biases the estimate upward, though only slightly when $\pi_0 \approx 1$. Errors in estimating the factors or $k$ can push it either way.
- **Zero-inflated data.** These methods assume approximately Gaussian z-statistics with a factor covariance.
  - Zero-inflated counts with ties give non-Gaussian, discrete marginals, and sample correlations between sparse columns are poorly estimated. Most pairs of rare features share few nonzero entries.
  - PFA on such data would need z-statistics from a well-calibrated model first (e.g. a GLM with its own null calibration).
  - Robust variants (FarmTest) address heavy tails but not discreteness.
- **Scale.**
  - Conceptually suited to $p = 10^5$–$10^6$ because only the top $k$ eigenvectors are needed.
  - Computing them requires the $n \times p$ data (truncated SVD), not the $p \times p$ covariance. This is my computational inference, not from the papers.

### Gaps
- The exact estimator of $W$ in Fan, Han & Gu (2012) was not confirmed in this session (from memory: least absolute deviation using the 90% of features with the smallest $\lvert Z_i \rvert$). The formula above is reconstructed from memory and should be checked against the paper.
- No application of PFA, FAMT or SVA-based FDP estimation to zero-inflated microbiome data was found.

## 5. Knockoff and mirror-statistic estimates (Barber–Candès, model-X, Gaussian mirror, data splitting)

### Takeaway
All of these methods share one estimator. The count of large *negative* statistics stands in for the unknown count of large *positive* null statistics, which requires each null statistic to be **sign-symmetric**, exactly (knockoffs: the coin-flip property) or asymptotically (mirrors). The threshold rule controls **FDR**, i.e. $E[\mathrm{FDP}]$. At a single threshold the estimate is noisy because the null count is binomial. Katsevich & Ramdas (2020) and Li, Maathuis & Goeman (2024) give simultaneous high-probability **FDP** bounds for knockoffs. Symmetry is fragile for zero-inflated columns. Gaussian model-X knockoffs cannot reproduce point masses at zero, and the mirror-statistic CLT symmetry fails for features with few nonzero entries; both points are my inference.

### Cited Findings

**Formulas.** The knockoff estimate and the "knockoff+" estimate (stop at the smallest $t$ with $\hat{\mathrm{FDP}} \le q$):

$$
\hat{\mathrm{FDP}}(t) = \frac{\#\{j : W_j \le -t\}}{\max\left(1, \#\{j : W_j \ge t\}\right)}
$$

$$
\hat{\mathrm{FDP}}_{+}(t) = \frac{1 + \#\{j : W_j \le -t\}}{\max\left(1, \#\{j : W_j \ge t\}\right)}
$$

The data-splitting mirror statistic, with $\hat\beta^{(1)}$ and $\hat\beta^{(2)}$ estimated on independent halves:

$$
M_j = \mathrm{sign}\left(\hat\beta_j^{(1)} \hat\beta_j^{(2)}\right) \left( \lvert \hat\beta_j^{(1)} \rvert + \lvert \hat\beta_j^{(2)} \rvert \right)
$$

$$
\hat{\mathrm{FDP}}(t) = \frac{\#\{j : M_j < -t\}}{\max\left(1, \#\{j : M_j > t\}\right)}
$$

The Gaussian mirror, with $X_j^{\pm} = X_j \pm c_j Z_j$ for independent noise $Z_j$ and $c_j$ chosen to decorrelate the two estimates:

$$
M_j = \lvert \hat\beta_j^{+} + \hat\beta_j^{-} \rvert - \lvert \hat\beta_j^{+} - \hat\beta_j^{-} \rvert
$$

The Katsevich–Ramdas simultaneous knockoff bound uses the constant

$$
c(\alpha) = \frac{\log(1/\alpha)}{\log(2-\alpha)}
$$

so that, with probability at least $1-\alpha$, simultaneously for all $t$,

$$
\mathrm{FDP}(t) \le \frac{\min\left( R(t), \lfloor c(\alpha) \left(1 + \#\{j : W_j \le -t\}\right) \rfloor \right)}{\max(1, R(t))}
$$

Numerically (my computation): $c(0.05) \approx 4.49$, $c(0.1) \approx 3.59$ and $c(0.2) \approx 2.74$. The high-probability FDP bound is therefore roughly 3.6 to 4.5 times the knockoff+ point estimate.

**Sources and findings.**
- Barber & Candès (2015), "Controlling the false discovery rate via knockoffs", AoS 43(5):2055–2085.
  - Fixed-X Gaussian linear model with $n \ge 2p$.
  - Knockoff+ gives exact FDR $\le q$; plain knockoff controls the modified FDR $E[V/(R + q^{-1})] \le q$.
  - The key property is that null $W_j$ signs are i.i.d. fair coin flips, independent of $\lvert W \rvert$.
  - [U] [doi:10.1214/15-AOS1337](https://doi.org/10.1214/15-AOS1337)
- Candès, Fan, Janson & Lv (2018), "Panning for gold: 'model-X' knockoffs for high dimensional controlled variable selection", JRSS-B 80(3):551–577.
  - Any conditional distribution of $Y$ given $X$ is allowed, but the joint distribution of $X$ must be **known**.
  - Requires pairwise exchangeability of $(X, \tilde{X})$ under swaps, with $\tilde{X} \perp Y \mid X$.
  - [U] [doi:10.1111/rssb.12265](https://doi.org/10.1111/rssb.12265)
- Barber, Candès & Samworth (2020), "Robust inference with knockoffs", AoS 48(3):1409–1431. When the distribution of $X$ is misspecified, FDR inflation is bounded in terms of a KL-divergence-type discrepancy between the true and assumed distributions. — [U] [doi:10.1214/19-AOS1852](https://doi.org/10.1214/19-AOS1852)
- Katsevich & Ramdas (2020), "Simultaneous high-probability bounds on the false discovery proportion in structured, regression, and online settings", AoS 48(6):3465–3487, doi:10.1214/19-AOS1938; arXiv:1803.06790.
  - Finite-sample, **closed-form** simultaneous FDP bounds for nested rejection sets, covering structured or side-information orderings, knockoffs and online settings.
  - They reuse the FDP estimates of FDR procedures and are proved with martingales. The paper applies them to a knockoffs analysis of UK Biobank data.
  - [V] [arXiv:1803.06790](https://arxiv.org/abs/1803.06790)
  - The constant $c(\alpha) = \log(\alpha^{-1})/\log(2-\alpha)$ and the interpolated form are as given in Li et al. (2024). — [V] [ar5iv 2212.12822](https://ar5iv.labs.arxiv.org/html/2212.12822)
- Li, Maathuis & Goeman (2024), "Simultaneous false discovery proportion bounds via knockoffs and closed testing", JRSS-B 86(4):966–986, doi:10.1093/jrsssb/qkae012; arXiv:2212.12822.
  - Two methods: (i) k-FWER control combined with interpolation, which shows that the KR bound is a special case and **uniformly improves on it**; (ii) closed testing with a weighted-sum local test of the knockoff signs, with a shortcut.
  - Assumption is the **coin-flip property**: conditional on $(\lvert W_1 \rvert, \ldots, \lvert W_p \rvert)$, null signs are i.i.d. fair $\pm 1$, and non-null signs are unrestricted.
  - The paper assumes $\lvert W_1 \rvert > \ldots > \lvert W_p \rvert > 0$ after preprocessing. **Zeros are removed and ties broken.**
  - The closed-testing shortcut costs $O(p^2)$ in the worst case. The authors recommend trying the analytical Algorithm 1 first; Algorithm 2 uses Monte Carlo.
  - It calls $(1 + \#\{W_j < 0\})/\lvert \hat{R} \rvert$ an FDP *point estimate* "not a valid bound".
  - [V] [arXiv:2212.12822](https://arxiv.org/abs/2212.12822v4); [ar5iv](https://ar5iv.labs.arxiv.org/html/2212.12822)
- Dai, Lin, Xing & Liu, "False discovery rate control via data splitting", arXiv:2002.08542 (2020), published in JASA.
  - For each feature, two independent coefficient estimates from split data form a mirror statistic. FDR control uses the property that **for a null feature its sampling distribution is symmetric about zero**, while for a relevant feature the mean is positive.
  - Asymptotic FDR control is proved for linear and Gaussian graphical models in low and high dimensions.
  - Multiple data splitting (MDS) recovers the power lost to splitting and gives **lower FDP variance**.
  - [V] [arXiv:2002.08542](https://arxiv.org/abs/2002.08542); [SUFE newsletter (venue)](https://academicnewsletter.sufe.edu.cn/info/443286)
  - JASA volume and DOI not confirmed (believed 118(544):2503–2520, doi:10.1080/01621459.2022.2060113). — [U]
- Xing, Zhao & Liu (2023), "Controlling false discovery rate using Gaussian mirrors", JASA 118(541):222–241. Creates a perturbed pair $X_j \pm c_j Z_j$ per feature; null mirror statistics are asymptotically symmetric, and $X$ need not have a known distribution. — [U] [doi:10.1080/01621459.2021.1923510](https://doi.org/10.1080/01621459.2021.1923510)
- Discrete-data knockoffs:
  - Sesia, Sabatti & Candès (2019), "Gene hunting with hidden Markov model knockoffs", Biometrika 106(1):1–18. Knockoffs for discrete genotypes, which shows discreteness is fine when the model of $X$ is right. — [U] [doi:10.1093/biomet/asy033](https://doi.org/10.1093/biomet/asy033)
  - Bates, Candès, Janson & Wang (2021), "Metropolized knockoff sampling", JASA. — [U]
- Microbiome-specific: Srinivasan, Xue & Zhan (2021), "Compositional knockoff filter for high-dimensional regression analysis of microbiome data", Biometrics. — [U]
- Omics analogues of the same estimator:
  - Ge, Chen & Li (2021), "Clipper: p-value-free FDR control on high-throughput data from two conditions", Genome Biology 22:288. Contrast scores with a knockoff-type estimate. — [U]
  - Elias & Gygi (2007), Nature Methods 4(3):207–214. Proteomics target–decoy FDR, structurally the same (decoy count / target count). — [U]

### Inferences
- **Estimand and bias.**
  - Given $\lvert W \rvert$, the null count past $t$ is $V(t) \sim \mathrm{Binomial}(N_t, 1/2)$, where $N_t$ is the number of nulls with $\lvert W_j \rvert \ge t$, and the null negative count has the same law. So $\#\{W_j \le -t\}$ estimates $V(t)$ without bias from the null side.
  - Non-null features with negative $W$ add upward bias, which is conservative.
  - The $+1$ makes the *stopping rule* control FDR exactly. As an estimate of the realized FDP at one $t$, the standard deviation is about $\sqrt{N_t}/2$ relative to $R(t)$: large when few nulls pass $t$.
  - The KR bound shows the realized FDP can be up to about $c(\alpha)$ times the estimate.
- **Why symmetry may fail for zero-inflated columns (all my inference).**
  - (a) Model-X needs the joint law of $X$. Gaussian second-order knockoffs of zero-inflated counts have no point mass at zero, so $X_j$ and $\tilde{X}_j$ are trivially distinguishable: pattern of exact zeros, ties, integer values. Pairwise exchangeability fails, null $W_j$ can be sign-biased, and the KL-based robustness bound is uninformative because the KL divergence between a continuous law and one with atoms is infinite.
  - (b) Lasso-based $W_j$ equal exactly zero for many rare features. These are discarded (Li et al. assume $\lvert W_j \rvert > 0$), which is harmless, but ties among nonzero $\lvert W \rvert$ must be broken at random.
  - (c) For data-splitting mirrors, the symmetry of $\hat\beta_j$ about zero for nulls rests on asymptotic normality. A feature with only a handful of nonzero entries may have none in one half, giving an undefined or zero coefficient and $M_j = 0$. With a few nonzeros, its estimator is skewed and discrete, so the null $M_j$ may be asymmetric.
  - (d) Compositional constraints (relative abundances summing to 1) create negative dependence among features that a naive knockoff model ignores.
- **Practicality at $10^5$–$10^6$ features.**
  - The KR bound is closed-form and costs $O(p \log p)$ after sorting, so it is practical.
  - The closed-testing shortcut of Li et al. costs $O(p^2)$, about $10^{12}$ at $p = 10^6$, so it is not practical. Their interpolation algorithms are more scalable.
  - Constructing model-X knockoffs for $10^5$+ non-Gaussian features is itself the bottleneck.

### Gaps
- The exact JASA volume and pages of Dai et al. and of Xing et al. were not confirmed.
- No paper was found that specifically studies failure of knockoff or mirror symmetry for zero-inflated or tied features. Points (a)–(d) above are inference.
- The exact wording of the symmetry assumption in the published Dai et al. paper was not read.

## 6. FDP confidence bounds and post hoc bounds valid under dependence (closed testing, permutation envelopes, reference families)

### Takeaway
These methods bound the **realized FDP** with probability $\ge 1-\alpha$, usually *simultaneously over all rejection sets*, so the set may be chosen after looking at the data. They are conservative by construction. Validity under dependence comes from one of three sources: (i) Simes local tests (valid under PRDS), (ii) permutation or randomization invariance, which is exact under arbitrary dependence when the permutation group acts on the samples, or (iii) the knockoff coin-flip property. Practical options for $10^5$–$10^6$ tests:
- Simes-based closed testing with the fast algorithm of Goeman et al. (2019), in the `hommel` package.
- Permutation-calibrated reference families, in `sanssouci` (Blanchard et al. 2020).
- Permutation envelopes (Meinshausen 2006; Hemerik, Solari & Goeman 2019).
- The closed-form Katsevich–Ramdas bound for knockoffs.

### Cited Findings

**Formulas.** For closed testing (Goeman & Solari), let $H_I$ be the intersection hypothesis for $I \subseteq \{1, \ldots, m\}$, tested locally at level $\alpha$; $H_I$ is rejected by closed testing if every $H_J$ with $J \supseteq I$ is locally rejected. The upper bound on the number of false discoveries in any set $S$ is

$$
t_\alpha(S) = \max\left\{ \lvert I \rvert : I \subseteq S,\ H_I \mathrm{\ not\ rejected} \right\}
$$

and it holds simultaneously over all sets:

$$
P\left( V(S) \le t_\alpha(S) \mathrm{\ for\ all\ } S \right) \ge 1 - \alpha
$$

For reference families with joint error rate (JER) control (Blanchard, Neuvial & Roquain), the family is calibrated so that

$$
P\left( \lvert R_k \cap \mathcal{H}_0 \rvert \le \zeta_k \mathrm{\ for\ all\ } k \right) \ge 1 - \alpha
$$

which implies the post hoc bound, valid for all $S$ at once:

$$
\bar{V}(S) = \min\left( \lvert S \rvert, \min_{k} \left( \lvert S \setminus R_k \rvert + \zeta_k \right) \right)
$$

In the Simes-type linear template, $R_k = \{i : p_i \le \lambda k / m\}$ and $\zeta_k = k - 1$. In the parametric version $\lambda = \alpha$, valid under PRDS. In the permutation version, $\lambda$ is the largest value whose JER over permuted p-values is at most $\alpha$, which is valid under the dependence of the data. This parametrization is my recollection.

**Sources and findings.**
- Goeman & Solari (2011), "Multiple testing for exploratory research", Statistical Science 26(4):584–597. Closed testing gives simultaneous $(1-\alpha)$ upper bounds on the number of false discoveries, or equivalently lower bounds on the true discovery proportion (TDP), for every subset chosen post hoc. Using Simes local tests gives a Hommel-type procedure valid under PRDS. — [U] [doi:10.1214/11-STS356](https://doi.org/10.1214/11-STS356)
- Goeman, Meijer, Krebs & Solari (2019), "Simultaneous control of all false discovery proportions in large-scale multiple hypothesis testing", Biometrika 106(4):841–856; arXiv:1611.06739. Fast algorithms for Simes-based closed testing aimed at large-scale problems, implemented in the R package `hommel`. — [V, existence and title] [arXiv:1611.06739](https://arxiv.org/pdf/1611.06739)
  - Volume, pages and the linearithmic complexity claim are from memory. — [U]
- Goeman, Hemerik & Solari (2021), "Only closed testing procedures are admissible for controlling false discovery proportions", AoS 49(2):1218–1238. — [U] [doi:10.1214/20-AOS1999](https://doi.org/10.1214/20-AOS1999)
- Genovese & Wasserman:
  - (2004), "A stochastic process approach to false discovery control", AoS 32(3):1035–1061. Confidence envelopes for the FDP process $t \mapsto \mathrm{FDP}(t)$, obtained by inverting uniformity tests, and FDX control. — [U] [doi:10.1214/009053604000000283](https://doi.org/10.1214/009053604000000283)
  - (2006), "Exceedance control of the false discovery proportion", JASA 101(476):1408–1417. Augmentation and inversion procedures for $P(\mathrm{FDP} > \gamma) \le \alpha$. — [U] [doi:10.1198/016214506000000339](https://doi.org/10.1198/016214506000000339)
- Meinshausen (2006), "False discovery control for multiple tests of association under general dependence", Scandinavian Journal of Statistics 33(2):227–237. Permutation-calibrated bounding functions give simultaneous upper bounds on $V(t)$ for all thresholds, valid under general dependence for association tests. — [U]
- Korn, Troendle, McShane & Simon (2004), "Controlling the number of false discoveries: application to high-dimensional genomic data", Journal of Statistical Planning and Inference 124(2):379–398. Permutation procedures for FDX and for the false-discovery count. — [U]
- Hemerik, Solari & Goeman (2019), "Permutation-based simultaneous confidence bounds for the false discovery proportion", Biometrika 106(3):635–649; arXiv:1808.05528. Permutation-calibrated families of candidate envelopes give simultaneous FDP bounds over p-value-threshold sets, valid under arbitrary dependence through permutation invariance, and generalize Meinshausen (2006). — [V, existence and title] [arXiv:1808.05528](https://arxiv.org/pdf/1808.05528)
  - Volume, pages and the method details given here are from memory. — [U]
- Blanchard, Neuvial & Roquain (2020), "Post hoc confidence bounds on false positives using reference families", AoS 48(3):1281–1303, doi:10.1214/19-AOS1847.
  - User-agnostic bounds that hold simultaneously over all rejection sets, building on Genovese–Wasserman and Goeman–Solari.
  - Post hoc bounds are derived from JER control, and JER-controlling procedures are built with p-value level sets as reference regions.
  - Keywords include Simes inequality, step-down algorithm and dependence.
  - [V] [Project Euclid](https://projecteuclid.org/euclid.aos/1594972818); [HAL PDF](https://hal.archives-ouvertes.fr/hal-01829037v3/file/DBNR2020_HAL.pdf)
  - Earlier preprint: "Post hoc inference via joint family-wise error rate control", arXiv:1703.02307. — [V] [ar5iv](https://ar5iv.labs.arxiv.org/html/1703.02307)
  - R package `sanssouci` implements it. — [U]
- Durand, Blanchard, Neuvial & Roquain (2020), "Post hoc false positive control for structured hypotheses", Scandinavian Journal of Statistics 47(4):1114–1148. Extends reference families to forest-structured subsets. — [V, title and venue from listing] [RePEc](https://ideas.repec.org/a/bla/scjsta/v47y2020i4p1114-1148.html)
- Hemerik & Goeman (2018), JRSS-B: confSAM $(1-\alpha)$ FDP bounds for SAM, as in section 1. — [V] [RePEc](https://ideas.repec.org/a/bla/jorssb/v80y2018i1p137-155.html)
- Katsevich & Ramdas (2020) and Li, Maathuis & Goeman (2024): knockoff and ordered settings, as in section 5. — [V]
- Vesely, Finos & Goeman, "Permutation-based true discovery guarantee by sum tests", arXiv:2102.11759 (revised Jan 2023).
  - Permutation-based closed testing with sum-type local tests gives simultaneous lower bounds on the TDP.
  - It includes **two shortcuts to make it feasible for large-scale problems**, among them a branch-and-bound algorithm that **controls the TDP even if stopped early**.
  - [V] [arXiv:2102.11759](https://arxiv.org/abs/2102.11759)
  - Published in JRSS-B 85(3):664–683 (2023). — [U]
- Recent work, 2025–2026:
  - Hemerik, "Resampling-based multi-resolution false discovery exceedance control", arXiv:2509.02376 (v1 Sep 2025, v2 May 2026). Extends maxT (resampling-based FWER, "performs well under dependence") to FDX: $P(\mathrm{FDP} \le \gamma) \ge 1-\alpha$, with simultaneous guarantees over stricter thresholds and FDP bound 0 for small sets. Power is reported comparable to Romano–Wolf under the same assumptions. The abstract does not discuss scalability. — [V] [arXiv:2509.02376](https://arxiv.org/html/2509.02376v1)
  - Preusse (2025), arXiv:2505.17803. Combines closed testing with safe anytime-valid inference to give TDP lower bounds valid at all observation times and simultaneously over all subsets. — [V, from search summary; exact title not recorded] [arXiv:2505.17803](https://arxiv.org/abs/2505.17803v2)
- Related: Tian, Chen, Katsevich, Goeman & Ramdas (2023), "Large-scale simultaneous inference under dependence", Scandinavian Journal of Statistics. Blain et al. (2022), "Notip: non-parametric true discovery proportion control for brain imaging", NeuroImage. — [U]

### Inferences
- **Estimand.** All of these methods bound the *realized* FDP (or $V(S)$) with coverage $\ge 1-\alpha$. They are not point estimates.
  - A median-unbiased point estimate is obtainable by setting $\alpha = 0.5$ in permutation methods. Hemerik & Goeman (2018) relate SAM to this; my recollection, unchecked.
- **Bias direction.** Conservative by design. Simes and Hommel closed testing are often loose when signals are dense and weak, while permutation calibration adapts to the actual dependence and is usually tighter under strong positive correlation.
- **Practical for $10^5$–$10^6$ tests:**
  - (1) `hommel` (Simes closed testing, fast algorithm), valid under PRDS. Positive correlation is usually fine; negative correlation, e.g. compositional data, is not guaranteed.
  - (2) `sanssouci` with permutation calibration. Cost is $B$ permutations times $m$ tests plus sorting, so it is feasible with vectorized test statistics.
  - (3) confSAM or Hemerik–Solari–Goeman envelopes, at the same permutation cost. Closed-testing refinements may be expensive.
  - (4) KR bounds for knockoffs or any pre-ordered sequence, in closed form.
  - (5) Vesely et al. sum-test closed testing via branch-and-bound, which is designed to scale and can be stopped early.
  - The admissibility result of Goeman, Hemerik & Solari (2021) means any non-closed-testing bound can in principle be tightened.
- **Zero-inflated data with ties.**
  - Permutation-based bounds remain exactly valid with discrete statistics, as long as the permutation group leaves the joint null distribution invariant (exchangeable samples under the global null) and ties are handled consistently.
  - They are conservative with discrete data but not invalid, which makes them the most robust family here for sparse counts.
  - Simes-based bounds with discrete p-values are also valid but conservative, because the p-values are super-uniform.
- **Caveat (my inference).** Permutation validity is for the *complete-null* invariance of the null subset. In two-group comparisons with unequal variances or library sizes between groups, label permutation is not exact; this is the classical Behrens–Fisher-type caveat. This is relevant to microbiome data with group-dependent sequencing depth.

### Gaps
- Exact computational complexity of `hommel` and `sanssouci` at $m = 10^6$ was not verified.
- No benchmark was found of these bounds on zero-inflated data.
- Details of Tian et al. (2023) and Notip were not checked.

## 7. Replication and held-out measures (Storey $\pi_1$ in eQTL replication, Jager–Leek science-wise FDR, partial conjunction / replicability)

### Takeaway
Replication measures estimate *different* quantities from the FDR of the discovery study:
- $\pi_1$ of replication p-values among discoveries estimates the fraction of discoveries showing *any* signal in the replication data, so $1 - \pi_1$ is a conservative proxy for the discovery FDP, but only under identical effects and adequate replication power.
- Jager & Leek's science-wise FDR estimates the null fraction among *published* $p < 0.05$ results.
- Partial-conjunction and r-value methods control the FDR of **replicability claims** (non-null in at least $u$ of $n$ studies), which is a stricter estimand.

### Cited Findings

**Formulas.** The replication $\pi_1$, where $\mathcal{R}$ is the discovery set and $\hat{\pi}_0$ is Storey's estimator applied to the replication p-values of the discoveries only:

$$
\hat{\pi}_1^{\mathrm{rep}} = 1 - \hat{\pi}_0\left( \{ p_i^{\mathrm{rep}} : i \in \mathcal{R} \} \right)
$$

The Jager–Leek mixture for reported p-values below 0.05:

$$
f(p) = \frac{\pi_0}{0.05} + (1-\pi_0) \frac{g(p; a, b)}{G(0.05; a, b)}, \quad 0 < p < 0.05
$$

where $g$ and $G$ are the Beta density and CDF and $\pi_0$ is the "science-wise FDR". The paper also handles rounding and censoring.

The partial-conjunction null $H^{u/n}$ is "fewer than $u$ of the $n$ study-specific hypotheses are false". Its Bonferroni-type p-value uses the $u$-th smallest p-value $p_{(u)}$:

$$
p^{u/n} = (n - u + 1)\, p_{(u)}
$$

**Sources and findings.**
- The GTEx Consortium (2015), "The Genotype-Tissue Expression (GTEx) pilot analysis: multitissue gene regulation in humans", Science 348(6235):648–660. Uses Storey's $\pi_1$ on the p-values in tissue B of eQTLs discovered in tissue A to quantify sharing and replication. — [U] [doi:10.1126/science.1262110](https://doi.org/10.1126/science.1262110)
- Nica et al. (2011), "The architecture of gene regulatory variation across multiple human tissues: the MuTHER study", PLoS Genetics 7(2):e1002003. An earlier use of $\pi_1$ for cross-tissue eQTL replication. — [U] [doi:10.1371/journal.pgen.1002003](https://doi.org/10.1371/journal.pgen.1002003)
- Jager & Leek (2014), "An estimate of the science-wise false discovery rate and application to the top medical literature", Biostatistics 15(1):1–12, with published discussions (Gelman & O'Rourke; Benjamini & Hechtlinger; Ioannidis; Goodman; Schuemie et al.).
  - Scraped p-values below 0.05 from abstracts of major medical journals (2000–2010) and fitted the truncated uniform–beta mixture. The reported estimate is about 14%.
  - Discussants criticized selective reporting, p-hacking, non-independence and the non-uniformity of null p-values in abstracts. R package `swfdr`.
  - [U] [doi:10.1093/biostatistics/kxt007](https://doi.org/10.1093/biostatistics/kxt007)
- Benjamini & Heller (2008), "Screening for partial conjunction hypotheses", Biometrics 64(4):1215–1222. — [U] [doi:10.1111/j.1541-0420.2007.00984.x](https://doi.org/10.1111/j.1541-0420.2007.00984.x)
- Bogomolov & Heller (2013), "Discovering findings that replicate from a primary study of high dimension to a follow-up study", JASA 108(504):1480–1492. FDR control of replicability claims when only primary-study discoveries are followed up. — [U]
- Heller, Bogomolov & Benjamini (2014), "Deciding whether follow-up studies have replicated findings in a preliminary large-scale omics study", PNAS 111(46):16262–16267. Defines **r-values**, the smallest FDR level at which a finding is declared replicated, i.e. non-null in both studies. — [U] [doi:10.1073/pnas.1314814111](https://doi.org/10.1073/pnas.1314814111)

### Inferences
- **What $1 - \hat{\pi}_1^{\mathrm{rep}}$ estimates.** It estimates the fraction of discoveries whose replication p-values look uniform. That fraction equals the discovery FDP plus the fraction of *true* discoveries that do not show up in replication, because of low replication power, effect heterogeneity, or winner's curse inflating the discovery effect. It is therefore an **upward-biased (conservative) estimate of the realized FDP** of the discovery set, and Storey's $\hat{\pi}_0$ adds its own upward bias.
  - It is valid only if the replication data are independent of the discovery data, so that the replication p-values of null discoveries are uniform. Selection does not change that uniformity.
  - With few discoveries (tens), $\hat{\pi}_0$ is very noisy.
- **Held-out estimate inside one dataset.** Applied to a random split of the same dataset (select on half A, compute $\hat{\pi}_1$ of half-B p-values), the same reasoning gives a conservative estimate of the FDP of the half-A selection. That is not the FDP of a selection made on the full data. This is my inference; I found no specific paper on it.
- **Science-wise FDR.**
  - Estimand: the fraction of nulls among *reported* significant results in a literature, which conditions on publication and the 0.05 threshold.
  - It is not the FDR of any single study, and its validity depends on reported p-values being uniform under the null, which reporting bias violates.
- **Replicability FDR.** This controls a stricter error, falsely claiming the effect is non-null in both studies. Its error rate bounds the error of "replicated discovery" claims, not the primary-study FDR.

### Gaps
- No primary source was found quantifying how much $1 - \pi_1$ overestimates the FDP as a function of replication power.
- The 14% Jager–Leek figure and the discussants' list are from memory.

## 8. Cross-cutting: estimand (FDR vs realized FDP), bias direction, dependence, scale and zero-inflation for each estimator

### Takeaway
Three groups of methods emerge:
- **Plug-in estimators** (SAM, q-value, Storey $\hat{\pi}_0$, local fdr, knockoff and mirror ratios) estimate FDR or mFDR-type expectations. They are conservative in expectation under independence or symmetry, but under strong dependence they say little about the realized FDP.
- **Conditional and factor-model estimators** (Efron's conditional Fdr, PFA, SVA/FAMT) target the realized FDP and are consistent rather than conservative.
- **Confidence-bound methods** (closed testing, permutation envelopes, JER reference families, KR and Li et al. knockoff bounds, confSAM) bound the realized FDP with probability $\ge 1-\alpha$, conservatively, under arbitrary dependence when permutation- or knockoff-based.

For sparse, zero-inflated data with many ties, permutation-based bounds are the most robust; parametric-symmetry methods (model-X knockoffs, mirrors, the empirical null) are the most fragile.

### Cited Findings
The table summarizes the sources cited in sections 1–7; see those sections for citations and verification status. Entries marked (inf.) are my inference.

| Estimator | Estimand | Bias direction | Under strong dependence | $10^5$–$10^6$ tests | Sparse / zero-inflated / ties |
|---|---|---|---|---|---|
| SAM / permutation plug-in (Tusher 2001; Storey–Tibshirani 2003) | $E[V]/R$, FDR/mFDR-like | Conservative: non-null features inflate permuted counts (Xie et al. 2005; Jiao–Zhang 2008) | Roughly unbiased for $E[V]$; realized FDP highly variable (Owen 2005) | Cheap (B permutations) | Pooled null wrong when features differ in sparsity (inf.) |
| Storey $\hat{\pi}_0(\lambda)$ and q-value | FDR / pFDR | Conservative in expectation; finite-sample conservative under independence (Storey 2002; STS 2004) | Inconsistent under exchangeable correlation (Schwartzman–Lin 2011); adaptive control can fail (Blanchard–Roquain 2009) | Trivial | Discrete p-values: more conservative; untestable features push to 1; use Liang 2016 or filtering |
| Langaas convex, Pounds–Cheng | $\pi_0$ | Conservative (upper bound by identifiability) | High variance | Trivial | Pounds–Cheng aims at robustness to non-uniform nulls (U) |
| Meinshausen–Rice | Lower bound on $\pi_1$ | Valid $1-\alpha$ lower bound | Needs independence | Trivial | Discrete: conservative (inf.) |
| Meinshausen–Bühlmann 2005 | Lower bound on $m_1$ | Valid $1-\alpha$ lower bound | Valid (permutation) | Permutation cost | Permutation-valid with ties (inf.) |
| Efron local fdr / Fdr, empirical null | Bayes fdr / mFDR; conditional on realized dispersion | $\pi_0$ conservative; empirical null adapts | Conditional Fdr given $A$ tracks realized FDP (Efron 2007) | Designed for it | Spike of tied z-values can shrink $\sigma_0$, anti-conservative (inf.) |
| Average of fdr over set (Sun–Cai) | Posterior expected FDP | Depends on fdr fit | HMM version for chain dependence (Sun–Cai 2009) | Fine | As for local fdr |
| PFA (Fan–Han–Gu 2012; Fan–Han 2017) | Realized FDP | Consistent; slight upward bias from summing over all features | Built for it (factor structure) | Top-k SVD | Needs Gaussian-like z; discrete data problematic (inf.) |
| SVA / FAMT (Leek–Storey 2008; Friguet 2009) | FDR after conditioning on latent factors | As for q-value after adjustment | Removes factor dependence | Fine | Factor estimation on sparse counts poor (inf.) |
| Knockoff+ ratio (Barber–Candès 2015; Candès 2018) | FDR of the stopping rule; FDP point estimate | Conservative in expectation (coin-flip) | Valid for any Y-dependence if the X model is exact | Knockoff construction is the bottleneck | Gaussian knockoffs cannot mimic zeros, so exchangeability fails (inf.) |
| Mirror statistics (Dai et al.; Xing et al.) | Asymptotic FDR | Asymptotically conservative | MDS lowers FDP variance (Dai et al.) | Fine with sparse regression | Null symmetry relies on CLT; fails for rare features (inf.) |
| KR knockoff bound (2020) | Realized FDP, simultaneous $1-\alpha$ | Conservative (about 3.6–4.5 times the estimate at alpha 0.1–0.05) | Valid under coin-flip | Closed form | Zeros dropped, ties broken |
| Li–Maathuis–Goeman 2024 | Realized FDP, simultaneous | Conservative, uniformly better than KR | Valid under coin-flip | Closed-testing shortcut $O(p^2)$, impractical at $10^6$; interpolation OK | As KR |
| Goeman–Solari closed testing (Simes; hommel) | Realized FDP of any post hoc set | Conservative | Valid under PRDS | Fast algorithm (Goeman et al. 2019) | Discrete p-values: conservative |
| Permutation bounds (Meinshausen 2006; Hemerik–Goeman 2018; Hemerik–Solari–Goeman 2019; Blanchard et al. 2020; Vesely et al.) | Realized FDP, simultaneous | Conservative | Valid under arbitrary dependence (exact permutation) | Feasible (B times m) | Remain valid with ties; most robust option (inf.) |
| Replication $\pi_1$ (GTEx) | Fraction of discoveries non-null in replication | Conservative for discovery FDP if effects shared (inf.) | Needs independent cohorts | Fine | Inherits $\hat{\pi}_0$ issues |
| Science-wise FDR (Jager–Leek 2014) | Null fraction among published p below 0.05 | Depends on reporting bias (disputed) | Not addressed | N/A | N/A |
| r-values / partial conjunction (Heller et al. 2014) | FDR of replicability claims | Controls (conservative) | Depends on combining test | Fine | Discrete p-values conservative |

### Inferences
- **Estimand mismatch.** Under the strong dependence typical of omics (and of many correlated or tensor-derived features), $\mathrm{FDR} = E[\mathrm{FDP}]$ can be well controlled while the realized FDP in the actual dataset is far above it. If the goal is a statement about *this* selected feature set, confidence bounds (section 6) or conditional estimators (sections 3 and 4) are the relevant tools. Plug-in FDR estimates answer a different question.
- **For feature-selection scores without p-values** (e.g. scores from a tensor decomposition), the applicable data-driven routes are:
  - (i) permutation of sample labels, which recomputes the whole selection per permutation and calibrates a bound in the Meinshausen, Hemerik–Goeman or `sanssouci` style;
  - (ii) knockoffs or mirrors, if a sign-symmetric null statistic can be constructed;
  - (iii) held-out replication of the selected features.
  Option (i) is the only one whose validity does not depend on modelling zero-inflated marginals.
- **Ties and zeros: practical rules (inference).**
  - Remove untestable features with a filter independent of the null statistic.
  - Prefer permutation calibration over parametric nulls.
  - Use discrete-aware $\hat{\pi}_0$ (Liang 2016) if p-values are used.
  - Check the central fit when using an empirical null.
  - Break ties at random for knockoff and mirror statistics.

### Gaps
- Microbiome-specific FDR-calibration evidence was not verified in this session. Two papers bear on it:
  - Hawinkel et al. (2019), "A broken promise: microbiome differential abundance methods do not control the false discovery rate", Briefings in Bioinformatics 20(1):210–221. — [U] [doi:10.1093/bib/bbx104](https://doi.org/10.1093/bib/bbx104)
  - Jiang et al. (2017), "Discrete false-discovery rate improves identification of differentially abundant microbes", mSystems 2(6):e00092-17 (DS-FDR, a permutation-based FDR estimate exploiting discreteness). — [U] [doi:10.1128/mSystems.00092-17](https://doi.org/10.1128/mSystems.00092-17)
- e-value methods are relevant but were not researched here. For example, Wang & Ramdas (2022), "False discovery rate control with e-values", JRSS-B 84(3):822–852, where e-BH is valid under arbitrary dependence. — [U]
- No source was found that directly benchmarks *FDP estimators* (as opposed to FDR-controlling procedures) on zero-inflated count data at $10^5$–$10^6$ features. This appears to be an open gap in the literature, as far as this search could determine.
