# Power and number of true discoveries in multiple testing: definitions, estimators, and how FDR/power estimators are evaluated

Notation used throughout (standard Benjamini–Hochberg table): $m$ tests, $m_0$ true nulls, $m_1 = m - m_0$ non-nulls, $\pi_0 = m_0/m$, $\pi_1 = 1-\pi_0$. A procedure makes $R$ rejections, of which $V$ are false and $S = R - V$ are true. Among the $m - R$ non-rejections, $U$ are true nulls and $T = m_1 - S$ are missed non-nulls. $\mathrm{FDP} = V/\max(R,1)$ and $\mathrm{FDR} = E[\mathrm{FDP}]$.

Verification legend. "(verified)" means the bibliographic record and the stated content were confirmed from a page fetched or searched in this session. "[unverified in session]" means the citation and content come from prior knowledge; the DOI is given but was not opened in this session, so the writer should treat page numbers and fine details as provisional. "(derivation)" means a short algebraic result I derived; it is not quoted from a paper.

## 1. Definitions of power in multiple testing, and which ones benchmarks use

### Takeaway
At least six "power-like" quantities exist: average (per-pair) power or TPR $E[S/m_1]$, any-pair (disjunctive) power $P(S \ge 1)$, all-pairs (conjunctive) power $P(S = m_1)$, the expected number of true discoveries $E[S]$, and the false non-discovery rates (Genovese–Wasserman / Sarkar FNR $E[T/\max(m-R,1)]$ and the marginal mFNR $E[T]/E[m-R]$). Large-scale benchmarks (genomics, microbiome differential abundance) almost always report average power, i.e. the replicate mean of $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, together with the empirical FDR, the replicate mean of FDP. The "FNR" label is ambiguous: in machine-learning usage it means $1 - \mathrm{TPR}$.

### Cited Findings

**Summary table of definitions** (sources in the bullets below)

| Name | Definition | Denominator | Typical use |
|---|---|---|---|
| Average power, per-pair power, TPR, sensitivity, EDR | $E[S/m_1]$ | number of non-nulls | genomics and microbiome benchmarks, sample-size tools |
| Any-pair (disjunctive, minimal) power | $P(S \ge 1)$ | none | FWER-type, clinical many-to-one comparisons |
| All-pairs (conjunctive, complete) power | $P(S = m_1)$ | none | small families of comparisons |
| Expected true discoveries | $E[S]$ | none | Jung (2005) design target $r_1$, Efron-style "yield" |
| FNR (Genovese & Wasserman 2002; Sarkar 2004) | $E[T/\max(m-R,1)]$ | number of non-rejections | theory of optimal FDR procedures |
| Marginal FNR (Sun & Cai 2007) | $E[T]/E[m-R]$ | expected non-rejections | compound decision theory |
| pFNR (Storey 2003) | $E[T/(m-R) \mid m-R>0]$ | non-rejections | Bayesian interpretation |
| ML-style "FNR", missed discovery proportion | $E[T/m_1] = 1 - E[S/m_1]$ | number of non-nulls | benchmark papers; not the same as the G&W FNR |

- Average power is "the proportion of true differences detected". Benjamini & Liu (1999) define it as the expected ratio of correct rejections to the number of false nulls. Any-pair power is the probability of correctly rejecting at least one false null. All-pairs power is the probability of rejecting all false nulls. (verified via secondary sources) — [Feser et al., PMC5095931 (secondary source citing Benjamini & Liu 1999)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095931); [Horn & Dunnett 2004, IMS Lecture Notes–Monograph Series 47, "Power and sample size comparisons of stepwise FWE and FDR controlling test procedures in the normal many-one case", doi:10.1214/lnms/1196285625](https://projecteuclid.org/euclid.lnms/1196285625)
- Horn & Dunnett (2004) found that the stepwise FWE and FDR procedures they compared (all but one) hardly differ in any-pair power. The largest differences between procedures appear in all-pairs power. (verified, abstract-level) — [Horn & Dunnett 2004](https://projecteuclid.org/ebooks/institute-of-mathematical-statistics-lecture-notes-monograph-series/recent-developments-in-multiple-comparison-procedures/Chapter/Power-and-sample-size-comparisons-of-stepwise-FWE-and-FDR/10.1214/lnms/1196285625)
- Benjamini & Liu (1999), "A step-down multiple hypotheses testing procedure that controls the false discovery rate under independence", J. Stat. Plann. Inference 82:163–170: the source of the formal "average power" definition used in FDR comparisons. [unverified in session; known only through the secondary source above] — [PMC5095931](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095931)
- Genovese & Wasserman (2002), "Operating characteristics and extensions of the false discovery rate procedure", JRSS-B 64(3):499–517. They define the false non-discovery rate $\mathrm{FNR} = E[T/\max(m-R,1)]$ as the dual of FDR, derive the asymptotic BH threshold, and study procedures that minimise FNR subject to FDR control. [unverified in session] — [doi:10.1111/1467-9868.00347](https://doi.org/10.1111/1467-9868.00347)
- Sarkar (2004), "FDR-controlling stepwise procedures and their false negatives rates", J. Stat. Plann. Inference 125(1–2):119–137. Uses the same FNR as the Type II analogue of FDR and compares step-up and step-down procedures on it. [unverified in session] — [doi:10.1016/j.jspi.2003.06.019](https://doi.org/10.1016/j.jspi.2003.06.019)
- Sun & Cai (2007), "Oracle and adaptive compound decision rules for false discovery rate control", JASA 102(479):901–912. Uses the marginal versions $\mathrm{mFDR} = E[V]/E[R]$ and $\mathrm{mFNR} = E[T]/E[m-R]$. The oracle rule thresholds the local fdr and minimises mFNR subject to mFDR $\le \alpha$. [unverified in session] — [doi:10.1198/016214507000000545](https://doi.org/10.1198/016214507000000545)
- Storey (2003), "The positive false discovery rate: a Bayesian interpretation and the q-value", Ann. Statist. 31(6):2013–2035. Defines pFDR and pFNR conditional on at least one rejection (or non-rejection). [unverified in session] — [doi:10.1214/aos/1074290335](https://doi.org/10.1214/aos/1074290335)
- Dudoit, Shaffer & Boldrick (2003), "Multiple hypothesis testing in microarray experiments", Statist. Sci. 18(1):71–103. A review that sets out Type I rates (PCER, PFER, FWER, FDR) and the corresponding power notions (any-, per- or average-, all-pairs). [unverified in session] — [doi:10.1214/ss/1056397487](https://doi.org/10.1214/ss/1056397487)
- Gadbury et al. (2004), "Power and sample size estimation in high dimensional biology", Stat. Methods Med. Res. 13(4):325–338. Define the expected discovery rate (EDR), the expected proportion of true alternatives declared significant (i.e. average power). They also define TP, the proportion of rejections that are true ($\approx 1-\mathrm{FDR}$), and TN, the proportion of non-rejections that are true nulls ($\approx 1-\mathrm{FNR}$). [unverified in session] — [doi:10.1191/0962280204sm369ra](https://doi.org/10.1191/0962280204sm369ra)
- Agronah & Bolker (2026) use a per-feature power definition in a recent microbiome differential abundance (DA) study. Per-taxon power is "the predicted probability that a taxon's p-value falls below α" after DESeq2's BH adjustment at the default FDR threshold 0.1, modelled as a logistic GAM in log mean count, log fold change and per-group $n$. They do not define an aggregate average-power metric. (verified) — [Agronah & Bolker 2026, "Too Few or Too Many? Sample Size Estimation for Differential Abundance Studies", arXiv:2606.16726](https://arxiv.org/html/2606.16726v1)
- Benchmarking tools such as iCOBRA (Soneson & Robinson 2016, Nat. Methods 13:283–284) plot TPR against observed FDP at nominal adjusted-p cut-offs (e.g. 0.01, 0.05, 0.1). This makes "TPR at nominal FDR" plus "achieved FDP" the de facto benchmark pair in genomics. [unverified in session] — [doi:10.1038/nmeth.3805](https://doi.org/10.1038/nmeth.3805)

### Inferences
- (derivation) $E[S] = m_1 \cdot E[S/m_1]$ when $m_1$ is fixed, so the expected number of true discoveries and average power differ only by a constant within a simulation design. They differ across designs that change $m_1$, and across random-$m_1$ two-group models, where $E[S/m_1] \neq E[S]/E[m_1]$.
- The G&W/Sarkar FNR is $E[T/\max(m-R,1)]$. When $\pi_1$ is small, $m - R \approx m$, so the FNR is close to 0 even for a procedure with almost no power. It is therefore a poor stand-alone power summary in sparse settings such as microbiome DA with few true taxa. Average power ($1 -$ the ML-style FNR) does not have this problem.
- Benchmarks pool in two different ways. The "mean of per-replicate ratios" estimates FDR and $E[S/m_1]$. The "ratio of summed counts across replicates" estimates mFDR $E[V]/E[R]$ and $E[S]/E[m_1]$. Under strong dependence the two can differ noticeably, so a write-up should say which one is used.
- Any-pair power is nearly useless for comparing FDR procedures at large $m$, because it saturates near 1 (consistent with Horn & Dunnett's finding). All-pairs power is near 0 for large $m_1$. For feature selection with many features, average power or $E[S]$ is the informative choice.

### Gaps
- I did not fetch a microbiome DA benchmark (e.g. Hawinkel et al. 2019 Brief. Bioinform., Yang & Chen 2022 Microbiome, Nearing et al. 2022 Nat. Commun.) to quote its exact power formula. The claim that benchmarks use the replicate mean of TP/(TP+FN) is based on prior knowledge and on iCOBRA conventions.
- I did not open the original Benjamini & Liu (1999) or Benjamini & Hochberg (1995) simulation sections to confirm their wording. BH 1995 is widely reported to compare procedures on average power.

## 2. Estimating power or the number of true discoveries from data alone (no ground truth)

### Takeaway
Without ground truth, the standard plug-in is: estimate $V$ by $\widehat{\pi}_0 m t$ (Storey), set $\widehat{S} = R - \widehat{V} = R(1-\widehat{\mathrm{FDP}})$ and $\widehat{m}_1 = m(1-\widehat{\pi}_0)$, then estimate average power as $\widehat{S}/\widehat{m}_1$. Efron's local-fdr framework gives the more principled power diagnostic: Efdr, the non-null expectation of the local fdr, and the non-null cdf of fdr, implemented in `locfdr`. Meinshausen & Rice (2006), higher-criticism-type estimators (Cai, Jin & Low 2007), and closed-testing true-discovery bounds (Goeman & Solari 2011) give confidence lower bounds on $m_1$ or on $S$ instead of point estimates.

### Cited Findings

**Storey plug-in.** Storey's estimators are

$$
\widehat{\pi}_0(\lambda) = \frac{\#\{p_i > \lambda\}}{m(1-\lambda)}
$$

$$
\widehat{\mathrm{FDR}}(t) = \frac{\widehat{\pi}_0 \, m \, t}{\max(R(t), 1)}
$$

- Storey (2002), "A direct approach to false discovery rates", JRSS-B 64(3):479–498: fixed-threshold FDR estimation with the $\widehat{\pi}_0(\lambda)$ above. [unverified in session] — [doi:10.1111/1467-9868.00346](https://doi.org/10.1111/1467-9868.00346)
- Storey, Taylor & Siegmund (2004), "Strong control, conservative point estimation and simultaneous conservative consistency of false discovery rates: a unified approach", JRSS-B 66(1):187–205. They show that a slightly modified $\widehat{\mathrm{FDR}}_\lambda(t)$ is conservatively biased, $E[\widehat{\mathrm{FDR}}_\lambda(t)] \ge \mathrm{FDR}(t)$, under independence, and that it is simultaneously conservative in $t$ asymptotically. [unverified in session] — [doi:10.1111/j.1467-9868.2004.00439.x](https://doi.org/10.1111/j.1467-9868.2004.00439.x)
- Langaas, Lindqvist & Ferkingstad (2005), "Estimating the proportion of true null hypotheses, with application to DNA microarray data", JRSS-B 67(4):555–572. Convex/decreasing-density estimators of $\pi_0$, compared with others by bias and MSE in simulation. [unverified in session] — [doi:10.1111/j.1467-9868.2005.00515.x](https://doi.org/10.1111/j.1467-9868.2005.00515.x)

**(derivation) True discoveries and average power.**

$$
\widehat{S}(t) = R(t) - \widehat{\pi}_0 m t = R(t)\left(1 - \widehat{\mathrm{FDR}}(t)\right)
$$

$$
\widehat{\mathrm{AvgPow}}(t) = \frac{\widehat{S}(t)}{m\left(1 - \widehat{\pi}_0\right)}
$$

For the BH set at level $q$ (threshold $t^* = qR/m$), $\widehat{\mathrm{FDR}}(t^*) = \widehat{\pi}_0 q$ exactly, so $\widehat{S}_{\mathrm{BH}} = R\,(1 - \widehat{\pi}_0 q)$.

**(derivation, consistent with Genovese & Wasserman 2002 and Ferreira & Zwinderman 2006) Asymptotic BH power under the two-group p-value model.** Let the p-value cdf be $G(u) = \pi_0 u + \pi_1 F_1(u)$. The BH threshold converges to the largest $u^*$ that solves the first equation below. The asymptotic average power of BH is then $F_1(u^*)$ and its asymptotic FDR is $\pi_0 q$.

$$
u^* = q \, G(u^*)
$$

$$
\frac{F_1(u^*)}{u^*} = \frac{1/q - \pi_0}{\pi_1}
$$

**Meinshausen & Rice (2006) lower bound on the non-null proportion.**

- Meinshausen & Rice (2006), "Estimating the proportion of false null hypotheses among a large number of independently tested hypotheses", Ann. Statist. 34(1):373–393. They give lower $100(1-\alpha)\%$ confidence bounds for $\pi_1$ based on the empirical p-value cdf. The estimator is a supremum over $t$ of a bias-corrected empirical distribution function. Theorem 1: with a bounding sequence $\beta_{m,\alpha}$ for a bounding function $\delta(t)$, $P(\widehat{\lambda} \le \pi_1) \ge 1-\alpha$. Rejecting when $\widehat{\lambda} > 0$ gives a level-$\alpha$ test of the global null. The method extends a proposal of Genovese & Wasserman and relates to Donoho & Jin's higher criticism. It assumes independent tests. (verified, abstract and theorem statement) — [arXiv:math/0501289](https://arxiv.org/abs/math/0501289); [doi:10.1214/009053605000000741](https://projecteuclid.org/download/pdfview_1/euclid.aos/1146576267)
- The explicit form, from memory and consistent with the verified description, is given below, with e.g. $\delta(t) = \sqrt{t(1-t)}$ and $\beta_{m,\alpha}$ the $(1-\alpha)$ quantile of the sup of the normalised uniform empirical process. [unverified in session] — [arXiv:math/0501289](https://arxiv.org/abs/math/0501289)

$$
\widehat{\lambda} = \sup_{t \in (0,1)} \frac{F_m(t) - t - \beta_{m,\alpha}\,\delta(t)}{1-t}
$$

**Higher criticism and proportion estimators.**

- Donoho & Jin (2004), "Higher criticism for detecting sparse heterogeneous mixtures", Ann. Statist. 32(3):962–994. [unverified in session] — [doi:10.1214/009053604000000265](https://doi.org/10.1214/009053604000000265)
- Cai, Jin & Low (2007), "Estimation and confidence sets for sparse normal mixtures", Ann. Statist. 35(6):2421–2449. Higher-criticism-based estimators and lower confidence bounds for the non-null proportion in the sparse normal mixture $(1-\epsilon)N(0,1) + \epsilon N(\mu,1)$, with optimal rates. [unverified in session] — [doi:10.1214/009053607000000334](https://doi.org/10.1214/009053607000000334)
- Jin & Cai (2007), "Estimating the null and the proportion of nonnull effects in large-scale multiple comparisons", JASA 102(478):495–506. A Fourier-based estimator of the empirical null and of $\pi_1$. [unverified in session] — [doi:10.1198/016214507000000167](https://doi.org/10.1198/016214507000000167)

**Efron's local-fdr power diagnostics.** Two-group model:

$$
f(z) = \pi_0 f_0(z) + \pi_1 f_1(z)
$$

$$
\mathrm{fdr}(z) = \frac{\pi_0 f_0(z)}{f(z)}
$$

- Efron (2007), "Size, power and false discovery rates", Ann. Statist. 35(4):1351–1377. The paper "uses false discovery rate methods to carry out both size and power calculations on large-scale problems". It takes an empirical Bayes approach, derives closed-form accuracy formulas for estimated fdr's, and compares local and tail-area, theoretical, permutation and empirical nulls. Its power diagnostics show "why nonnull cases might easily fail to appear on a list of significant discoveries". (verified, abstract) — [doi:10.1214/009053606000001460](https://projecteuclid.org/euclid.aos/1188405614); [arXiv:0710.2245](https://arxiv.org/abs/0710.2245)
- The `locfdr` R package (v1.1-8) reference manual returns two power diagnostics. **Efdr** is "the expected false discovery rate for the non-null cases, a measure of the experiment's power as described in Section 3 of [Efron 2007]"; overall, right and left values are given. **cdf1** is "a 99x2 matrix giving the estimated cdf of fdr under the non-null distribution f1. Large values of the cdf for small fdr values indicate good power." The argument `mult` gives the "hypothetical Efdr value(s)" for multiples of the sample size, i.e. a built-in sample-size extrapolation. (verified, manual text extracted) — [locfdr reference manual, CRAN](https://cran.r-project.org/web/packages/locfdr/locfdr.pdf)
- (derivation, consistent with the definition above; formula not quoted from Efron) Since $\pi_1 f_1(z) = f(z)\,(1-\mathrm{fdr}(z))$, the definition and the natural sample estimate are given below. Small Efdr means non-null cases have small fdr and so will be discovered (good power). Efdr near 1 means non-nulls look like nulls. The value of cdf1 at 0.2 estimates the average power of the rule "report $\mathrm{fdr} \le 0.2$", Efron's usual reporting cut-off. — [locfdr manual](https://cran.r-project.org/web/packages/locfdr/locfdr.pdf)

$$
\mathrm{Efdr} = \int \mathrm{fdr}(z) f_1(z)\,dz
$$

$$
\widehat{\mathrm{Efdr}} = \frac{\sum_i \widehat{\mathrm{fdr}}(z_i)\left(1-\widehat{\mathrm{fdr}}(z_i)\right)}{\sum_i \left(1-\widehat{\mathrm{fdr}}(z_i)\right)}
$$

- Efron (2010), *Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction*, Cambridge University Press (IMS Monographs 1). Book-length treatment of power diagnostics, the accuracy of fdr estimates and correlation effects. [unverified in session] — [doi:10.1017/CBO9780511761362](https://doi.org/10.1017/CBO9780511761362)

**Estimating power from the p-value distribution of a pilot or observed study.**

- Ruppert, Nettleton & Hwang (2007), "Exploring the information in p-values for the analysis and planning of multiple-test experiments", Biometrics 63(2):483–495. They estimate $\pi_0$ and the distribution of the non-null effect (noncentrality) parameter $\delta$ from p-values. A later paper notes that they give the general form of the p-value distribution under the alternative, which supports planning. (verified, citation and abstract-level) — [RePEc record](https://ideas.repec.org/a/bla/biomet/v63y2007i2p483-495.html); [doi:10.1111/j.1541-0420.2006.00704.x](https://doi.org/10.1111/j.1541-0420.2006.00704.x)
- Page et al. (2006), "The PowerAtlas: a power and sample size atlas for microarray experimental design and research", BMC Bioinformatics 7:84. They fit a uniform-plus-beta mixture to pilot p-values (Allison et al. 2002) and project EDR, TP and TN to larger $n$. [unverified in session] — [doi:10.1186/1471-2105-7-84](https://doi.org/10.1186/1471-2105-7-84)
- Matsui & Noma (2011), "Estimating effect sizes of differentially expressed genes for power and sample-size assessments in microarray experiments", Biometrics 67(4):1225–1235. Empirical Bayes estimate of the effect-size distribution. They warn that plugging in the observed effects of top genes overstates power (selection bias). [unverified in session] — [doi:10.1111/j.1541-0420.2011.01618.x](https://doi.org/10.1111/j.1541-0420.2011.01618.x)

**Simultaneous lower bounds on true discoveries (valid post hoc).**

- Genovese & Wasserman (2004), "A stochastic process approach to false discovery control", Ann. Statist. 32(3):1035–1061: confidence envelopes for FDP. [unverified in session] — [doi:10.1214/009053604000000283](https://doi.org/10.1214/009053604000000283)
- Goeman & Solari (2011), "Multiple testing for exploratory research", Statist. Sci. 26(4):584–597. Closed testing yields simultaneous $(1-\alpha)$ upper bounds $\overline{V}(\mathcal{S})$ for any selected set $\mathcal{S}$, hence lower bounds $\mathrm{TD}(\mathcal{S}) \ge \lvert \mathcal{S} \rvert - \overline{V}(\mathcal{S})$ on true discoveries. [unverified in session] — [doi:10.1214/11-STS356](https://doi.org/10.1214/11-STS356)
- Hemerik, Solari & Goeman (2019), "Permutation-based simultaneous confidence bounds for the false discovery proportion", Biometrika 106(3):635–649: the same type of bound, valid under unknown dependence via permutations. [unverified in session] — [doi:10.1093/biomet/asz021](https://doi.org/10.1093/biomet/asz021)
- Meinshausen (2006), "False discovery control for multiple tests of association under general dependence", Scand. J. Statist. 33(2):227–237: permutation-based lower bound on the number of false nulls under dependence. [unverified in session] — [doi:10.1111/j.1467-9469.2005.00488.x](https://doi.org/10.1111/j.1467-9469.2005.00488.x)

### Inferences
- $\widehat{\pi}_0$ is designed to be biased upward (conservative), so $\widehat{m}_1$ is biased downward and $\widehat{S}$ is biased downward too. The ratio $\widehat{S}/\widehat{m}_1$ therefore has no guaranteed bias sign. It is also unstable when $\widehat{m}_1$ is small, as in sparse microbiome settings with few truly DA taxa. Report $\widehat{S}$, $\widehat{m}_1$ and the ratio separately.
- Bounds can be combined to bracket average power. A lower confidence bound on $S$ (closed testing) divided by an upper bound on $m_1$ ($m$ minus a lower bound on $m_0$) gives a conservative lower bound on realised power. A Meinshausen–Rice lower bound on $m_1$ in the denominator gives a conservative upper bound. No paper found in this session does this explicitly.
- Under strong dependence, the Storey and Meinshausen–Rice estimators lose their guarantees: the MR bound assumes independence. Under arbitrary dependence the permutation-based bounds (Meinshausen 2006; Hemerik et al. 2019) are the safe options, but they need exchangeability under the null, which may not hold for compositional microbiome data.
- Efron's `mult` argument is the only tool in this list that projects data-driven power diagnostics to a larger sample size with no parametric model beyond the two-group $z$ model.

### Gaps
- I could not extract Section 3 of Efron (2007) or the corresponding book chapter in this session (no PDF text extraction available). The Efdr integral and the weighted estimator above are my derivation from the verified `locfdr` description, not quoted formulas. Efron's numerical Efdr values for the prostate and HIV data are not recorded here.
- I did not verify the Cai–Jin–Low or Jin–Cai details beyond prior knowledge.

## 3. Power and sample-size calculation for FDR-controlled studies, including microbiome tools

### Takeaway
Classical FDR sample-size methods (Jung 2005; Pounds & Cheng 2005; Pawitan et al. 2005; Ferreira & Zwinderman 2006; Liu & Hwang 2007; Gadbury et al. 2004) all rest on the same two-group mixture with independent (or weakly dependent) tests: $\mathrm{FDR} \approx \pi_0 \alpha / (\pi_0 \alpha + \pi_1 \overline{\mathrm{pow}}(\alpha))$. They differ mainly in how the non-null effect distribution is specified (common effect, parametric distribution, or estimated from pilot data). Older microbiome tools (HMP Dirichlet-multinomial; micropower PERMANOVA) target a single community-level test, not per-taxon multiple testing. Newer tools (power.nb / Agronah & Bolker 2025–2026; mPower 2026) simulate per-taxon DA testing with BH, from parametric NB models or from resampled real data.

### Cited Findings

**Common identity behind the classical methods.** With per-test level $\alpha$, a common per-test power $1-\beta$ and independent tests (marginal FDR):

$$
\mathrm{mFDR} = \frac{m_0 \alpha}{m_0 \alpha + m_1 (1-\beta)}
$$

**Classical microarray-era methods.**
- Jung (2005), "Sample size for FDR-control in microarray data analysis", Bioinformatics 21(14):3097–3104. Fix the FDR level $f$ and the expected number of true rejections $r_1$. Solve the identity for the per-test $\alpha^* = r_1 f / (m_0(1-f))$ and $\beta^* = 1 - r_1/m_1$, then plug into a standard two-sample sample-size formula. The model assumes a common effect size, independence or weak dependence, and controls marginal FDR. [unverified in session] — [doi:10.1093/bioinformatics/bti456](https://doi.org/10.1093/bioinformatics/bti456)
- Pounds & Cheng (2005), "Sample size determination for the false discovery rate", Bioinformatics 21(23):4263–4271. An iterative algorithm that controls an "anticipated FDR" (a marginal FDR) and attains a target average power. Effect sizes may vary across features. [unverified in session] — [doi:10.1093/bioinformatics/bti699](https://doi.org/10.1093/bioinformatics/bti699)
- Pawitan, Michiels, Koscielny, Gusnanto & Ploner (2005), "False discovery rate, sensitivity and sample size for microarray studies", Bioinformatics 21(13):3017–3024. They define FDR and sensitivity curves as functions of the critical value $c$ under a mixture of central and non-central $t$ (formulas below). $\pi_0$ and the effect distribution are estimated from data. Implemented in Bioconductor `OCplus`. [unverified in session] — [doi:10.1093/bioinformatics/bti448](https://doi.org/10.1093/bioinformatics/bti448)

$$
\mathrm{FDR}(c) = \frac{\pi_0 (1-F_0(c))}{\pi_0 (1-F_0(c)) + \pi_1 (1-F_1(c))}
$$

$$
\mathrm{sens}(c) = 1 - F_1(c)
$$

- Ferreira & Zwinderman (2006), "Approximate power and sample size calculations with the Benjamini–Hochberg method", Int. J. Biostat. 2(1), Art. 8. Asymptotic BH threshold and average power under the mixture model; see also their Ann. Statist. 34(4):1827–1849 paper "On the Benjamini–Hochberg method". [unverified in session] — [doi:10.2202/1557-4679.1018](https://doi.org/10.2202/1557-4679.1018)
- Liu & Hwang (2007), "Quick calculation for sample size while controlling false discovery rate with application to microarray analysis", Bioinformatics 23(6):739–746. R package `ssize.fdr`. Finds the smallest $n$ such that BH at level $q$ reaches a target average power. Effect sizes are either fixed or drawn from a specified distribution, for one- and two-sample t and F designs. [unverified in session] — [doi:10.1093/bioinformatics/btl664](https://doi.org/10.1093/bioinformatics/btl664)
- Gadbury et al. (2004), Stat. Methods Med. Res. 13(4):325–338. Fit a mixture to pilot-study p-values, then extrapolate EDR, TP and TN to larger $n$. [unverified in session] — [doi:10.1191/0962280204sm369ra](https://doi.org/10.1191/0962280204sm369ra)
- Glueck et al. (2008), "Exact calculations of average power for the Benjamini–Hochberg procedure", Int. J. Biostat. 4(1), Art. 11. Exact (non-asymptotic) average power of BH under independence for small $m$. [unverified in session] — [doi:10.2202/1557-4679.1103](https://doi.org/10.2202/1557-4679.1103)
- Shao & Tseng (2007), "Sample size calculation with dependence adjustment for FDR-control in microarray studies", Stat. Med. 26(23):4219–4237. Accounts for correlation by controlling the variability of the number of true rejections, not only its mean. [unverified in session] — [doi:10.1002/sim.2862](https://doi.org/10.1002/sim.2862)
- Efron's `locfdr` `mult` argument gives hypothetical Efdr at multiples of the current sample size. (verified) — [locfdr manual](https://cran.r-project.org/web/packages/locfdr/locfdr.pdf)

**Microbiome tools, older (single global test).**
- La Rosa et al. (2012), "Hypothesis testing and power calculations for taxonomic-based human microbiome data", PLoS ONE 7(12):e52078. R package `HMP`. Dirichlet-multinomial model for taxa counts; power for comparing whole taxonomic compositions between groups (one global test). [unverified in session] — [doi:10.1371/journal.pone.0052078](https://doi.org/10.1371/journal.pone.0052078)
- Kelly et al. (2015), "Power and sample-size estimation for microbiome studies using pairwise distances and PERMANOVA", Bioinformatics 31(15):2461–2468. R package `micropower`. Simulates distance matrices with a target PERMANOVA effect size ($\omega^2$); power of one community-level test. [unverified in session] — [doi:10.1093/bioinformatics/btv183](https://doi.org/10.1093/bioinformatics/btv183)
- Mattiello et al. (2016), "A web application for sample size and power calculation in case-control microbiome studies", Bioinformatics 32(13):2038–2040. A simulation-based web tool with counts generated from a model fitted to real data and per-taxon tests with multiplicity correction. The exact count model and power definition were not verified. [unverified in session] — [doi:10.1093/bioinformatics/btw099](https://doi.org/10.1093/bioinformatics/btw099)
- Ferdous et al. (2022), "The rise to power of the microbiome: power and sample size calculation for microbiome studies", Mucosal Immunol. 15:1060–1070. A review of microbiome power tools across alpha-diversity, beta-diversity and DA analyses. [unverified in session] — [doi:10.1038/s41385-022-00548-1](https://doi.org/10.1038/s41385-022-00548-1)

**Microbiome tools, recent (2025–2026).**
- Agronah & Bolker (2025), "Investigating statistical power of differential abundance studies", PLOS ONE 20(4):e0318820. A shape-constrained GAM of per-taxon power on log mean abundance and log fold change at fixed $n$. (verified as cited in Agronah & Bolker 2026) — [arXiv:2606.16726 HTML](https://arxiv.org/html/2606.16726v1)
- Agronah & Bolker (2026), arXiv:2606.16726. (verified)
  - Design: DESeq2 negative binomial testing with BH at FDR 0.1. Mean abundances and fold changes come from a mixture-of-Gaussians simulation model fitted to 30 real datasets from Nearing et al. (2022). Each simulated dataset has 1,000 taxa in two groups, $n = 10, 25, \ldots, 100$ per group, with only five replicate datasets per sample size.
  - Results: at $n = 20$ per group, predicted power is well below 80% for all datasets, even for high-abundance taxa with medium-to-high fold change. For high-abundance, large-fold-change taxa, most datasets need more than 45 per group, many more than 100, and several more than 200. They conclude that "many existing microbiome differential abundance studies may be considerably underpowered."
  - Source: [Agronah & Bolker 2026](https://arxiv.org/html/2606.16726v1)
- `power.nb` (CRAN) implements power and sample-size calculation for DA microbiome studies with negative binomial models, based on Agronah & Bolker (2025). (verified, CRAN page) — [CRAN power.nb](https://cran.r-project.org/web/packages/power.nb/index.html)
- mPower (2026, *Microbiome*, doi:10.1186/s40168-026-02427-4) is "a real data-based power analysis tool for microbiome study design". Its authors argue that existing power tools rely mainly on parametric count models, which underestimate the complexity of microbiome data, and it uses LinDA for taxon-level testing by default. Authors and exact power definition not verified, because the article page redirected to a login. (verified at search-snippet level only) — [mPower, Microbiome 2026](https://link.springer.com/article/10.1186/s40168-026-02427-4)

### Inferences
- Every classical method assumes independence or weak dependence and controls marginal FDR. None gives the *distribution* of the realised FDP or of realised power, except Shao & Tseng (2007), who adjust for dependence. Under strong correlation (microbiome compositionality, co-abundance), these methods give the right average but understate the run-to-run spread.
- The recent microbiome evidence (Agronah & Bolker 2026; mPower 2026) points the same way: per-taxon power depends strongly on mean abundance, so a single "average power" hides very low power for rare taxa. Stratified power, as in PROPER and powsimR below, is the more informative report.
- Agronah & Bolker (2026) used only five replicate datasets per sample size. They model power with a smooth GAM across many taxa instead of relying on replicate averaging. This works for per-taxon power curves but would not suffice for estimating FDP variability.

### Gaps
- I could not open the mPower full text: authors, power definition and resampling scheme are unverified.
- I did not verify Mattiello et al.'s model or other microbiome tools (e.g. `powmic`, `MPrESS`). They are omitted from the findings rather than guessed.
- I found no 2020–2026 microbiome tool that reports the variance of realised power or FDP across replicates.

## 4. Power estimation by resampling real data (plasmode, subsampling, semi-parametric simulation)

### Takeaway
"Plasmode" or real-data-based power analysis keeps the real dependence structure and marginal distributions by resampling or subsampling real samples, then inserting known signal, so ground truth is known while realism is preserved. Gadbury et al. (2008) formalised plasmodes for evaluating FDR estimators. PROPER (Wu, Wang & Wu 2015) and powsimR (Vieth et al. 2017) do simulation-based power for RNA-seq with parameters estimated from real data and report stratified TPR and FDR. Binomial thinning (seqgendiff; Gerard 2020) adds signal directly to real counts. mPower (2026) brings the real-data approach to microbiome studies.

### Cited Findings
- Gadbury, Xiang, Yang, Barnes, Page & Allison (2008), "Evaluating statistical methods using plasmode data sets in the age of massive public databases: an illustration using false discovery rates", PLoS Genet. 4(6):e1000098. A plasmode is a real dataset (or one built using a real dataset as a template) "for which some truth is known". They compare estimates of $\pi_0$, FDR and local FDR from 15 methods on plasmodes built from a rat microarray experiment. (verified, abstract-level) — [doi:10.1371/journal.pgen.1000098](https://doi.org/10.1371%2Fjournal.pgen.1000098); [RTI summary](https://www.rti.org/publication/evaluating-statistical-methods-using-plasmode-data-sets-age-massive-public-databases)
- Wu, Wang & Wu (2015), "PROPER: comprehensive power evaluation for differential expression using RNA-seq", Bioinformatics 31(2):233–241. Negative binomial simulation with mean–dispersion parameters estimated from real datasets. Reports marginal power (TPR), power stratified by expression level or effect size, FDR, and false discovery cost (FDC, false discoveries per true discovery). Results are averaged over many simulation replicates. [unverified in session] — [doi:10.1093/bioinformatics/btu640](https://doi.org/10.1093/bioinformatics/btu640)
- Vieth, Ziegenhain, Parekh, Enard & Hellmann (2017), "powsimR: power analysis for bulk and single cell RNA-seq experiments", Bioinformatics 33(21):3486–3488. Fits NB or zero-inflated NB parameters to real pilot data, simulates DE, and reports marginal and conditional (stratified by mean expression) TPR and FDR. [unverified in session] — [doi:10.1093/bioinformatics/btx435](https://doi.org/10.1093/bioinformatics/btx435)
- Gerard (2020), "Data-based RNA-seq simulations by binomial thinning", BMC Bioinformatics 21:206. R package `seqgendiff`. Adds known signal to real count matrices by binomial thinning, preserving the real data's unobserved dependence and confounding; aimed at realistic power and FDR evaluation. [unverified in session] — [doi:10.1186/s12859-020-3450-9](https://doi.org/10.1186/s12859-020-3450-9)
- Assefa, Vandesompele & Thas (2020), "SPsimSeq: semi-parametric simulation of bulk and single-cell RNA-sequencing data", Bioinformatics 36(10):3276–3278. Semi-parametric simulation that preserves the gene–gene correlation of a source dataset. [unverified in session] — [doi:10.1093/bioinformatics/btaa105](https://doi.org/10.1093/bioinformatics/btaa105)
- mPower (2026) uses real reference microbiome datasets instead of parametric count models. (verified, snippet-level) — [mPower, Microbiome 2026](https://link.springer.com/article/10.1186/s40168-026-02427-4)

### Inferences
- Plasmode or subsampling designs give ground truth at the replicate level, so the realised FDP and realised TPR can be computed in every replicate, not only their expectations. This is what lets FDR and power *estimators* (Section 5) be evaluated under realistic dependence.
- A known limitation of plain subsampling is that it estimates power at a sample size $n' < n$ and needs extrapolation. Subsamples overlap, so replicates are positively correlated and the Monte Carlo variance is understated. Signal insertion (thinning, spike-in fold changes) chooses which features are non-null, so $m_1$ and the effect-size distribution are design choices that should mimic plausible biology.

### Gaps
- I did not open PROPER, powsimR or seqgendiff in this session to confirm the exact metric definitions and default replicate counts.
- I did not find a microbiome-specific paper that formally analyses the bias of subsampling-based power estimates.

## 5. How papers evaluate an FDR or power estimator

### Takeaway
Good practice evaluates an FDP/FDR estimator against the *realised* FDP replicate by replicate, not only against the nominal or average FDR. Metrics in use include:

- bias $E[\widehat{\mathrm{FDP}} - \mathrm{FDP}]$
- spread of the error (SD, MSE, MAD of $\widehat{\mathrm{FDP}} - \mathrm{FDP}$, or of $\widehat{\pi}_0 - \pi_0$)
- conservativeness: $E[\widehat{\mathrm{FDR}}] \ge \mathrm{FDR}$, or $P(\widehat{\mathrm{FDP}} \ge \mathrm{FDP})$
- coverage of confidence bounds, $P(\mathrm{FDP} \le \overline{\mathrm{FDP}})$
- the mean, variance and quantiles of the estimator's distribution, compared with analytic approximations

Plasmode studies (Gadbury et al. 2008) and factor-model papers (Fan, Han & Gu 2012; Friguet et al. 2009) are the main examples. Explicit tests of whether an estimator ranks procedures correctly are rare; I found none in this session.

### Cited Findings
- Fan, Han & Gu (2012), "Estimating false discovery proportion under arbitrary covariance dependence", JASA 107(499):1019–1035. They use principal factor approximation (PFA), derive an approximate FDP expression for a common threshold, and give a consistent estimate of the *realised* FDP. In simulations it "compares favorably with Efron (2007)". (verified, abstract) — [arXiv:1010.6056](https://arxiv.org/abs/1010.6056); [doi:10.1080/01621459.2012.720478](https://doi.org/10.1080/01621459.2012.720478)
- The PFA estimator, from memory, is given below. The test statistics follow $N(\mu, \Sigma)$ with $\Sigma$ approximated by $k$ principal factors, $b_i$ is the loading vector, $W$ the estimated latent factors, $\eta_i = b_i^\top W$ and $a_i = (1-\lVert b_i \rVert^2)^{-1/2}$. In the simulations the estimated FDP is compared with the true realised FDP in each replicate: scatter of $\widehat{\mathrm{FDP}}$ against $\mathrm{FDP}$, mean and SD of the error. [unverified in session: exact formula and metric set] — [arXiv:1010.6056](https://arxiv.org/abs/1010.6056)

$$
\widehat{\mathrm{FDP}}_A(t) = \frac{1}{R(t)} \sum_{i=1}^{p} \left[ \Phi\left(a_i (z_{t/2} + \eta_i)\right) + \Phi\left(a_i (z_{t/2} - \eta_i)\right) \right]
$$

- Fan & Han (2017), "Estimation of the false discovery proportion with unknown dependence", JRSS-B 79(4):1143–1164. Extends PFA to an estimated covariance and evaluates realised-FDP estimation error in simulations. [unverified in session] — [doi:10.1111/rssb.12204](https://doi.org/10.1111/rssb.12204)
- Friguet, Kloareg & Causeur (2009), "A factor model approach to multiple testing under dependence", JASA 104(488):1406–1415. Factor-adjusted test statistics; simulations report the variance of FDP and the bias of $\pi_0$ estimates with and without adjustment. [unverified in session] — [doi:10.1198/jasa.2009.tm08332](https://doi.org/10.1198/jasa.2009.tm08332)
- Schwartzman & Lin (2011), "The effect of correlation in false discovery rate estimation", Biometrika 98(1):199–214. They derive approximations for the mean, variance, distribution and quantiles of the standard (Storey-type) FDR estimator for arbitrarily correlated data, and check these approximations against simulation. They give a necessary condition for the estimator to be consistent as $m \to \infty$ and show it fails under exchangeable correlation. (verified, abstract-level) — [doi:10.1093/biomet/asq075](https://doi.org/10.1093/biomet/asq075); [PMC3412603](https://pmc.ncbi.nlm.nih.gov/articles/PMC3412603); [Harvard Biostat WP 106](https://biostats.bepress.com/harvardbiostat/paper106)
- Gadbury et al. (2008) evaluate 15 estimators of $\pi_0$, FDR and local FDR on plasmodes where the true null status is known. (verified, abstract-level) — [doi:10.1371/journal.pgen.1000098](https://doi.org/10.1371%2Fjournal.pgen.1000098)
- Broberg (2005), "A comparative review of estimates of the proportion unchanged genes and the false discovery rate", BMC Bioinformatics 6:199. Simulation comparison of $\pi_0$ and FDR estimators by bias and MSE. [unverified in session] — [doi:10.1186/1471-2105-6-199](https://doi.org/10.1186/1471-2105-6-199)
- Pawitan, Calza & Ploner (2006), "Estimation of false discovery proportion under general dependence", Bioinformatics 22(24):3025–3031. Proposes FDP estimation under dependence via permutation and evaluates it against the realised FDP. [unverified in session] — [doi:10.1093/bioinformatics/btl527](https://doi.org/10.1093/bioinformatics/btl527)
- Efron (2007), "Correlation and large-scale simultaneous significance testing", JASA 102(477):93–103. Shows the realised FDP can vary widely around the FDR under correlation and proposes conditioning on a dispersion variate $A$ to estimate the *conditional* FDR. Fan, Han & Gu use this as the benchmark comparator. [unverified in session] — [doi:10.1198/016214506000001211](https://doi.org/10.1198/016214506000001211)
- Coverage of FDP confidence bounds. Genovese & Wasserman (2004, 2006) and Goeman & Solari (2011) state guarantees of the form $P(\mathrm{FDP} \le \overline{\mathrm{FDP}}) \ge 1-\alpha$. Blanchard, Neuvial & Roquain (2020) and Katsevich & Ramdas (2020) report simulated coverage and tightness of post hoc bounds. [unverified in session] — [Genovese & Wasserman 2004, doi:10.1214/009053604000000283](https://doi.org/10.1214/009053604000000283); [Goeman & Solari 2011, doi:10.1214/11-STS356](https://doi.org/10.1214/11-STS356); [Blanchard, Neuvial & Roquain 2020, "Post hoc confidence bounds on false positives using reference families", Ann. Statist. 48(3):1281–1303, doi:10.1214/19-AOS1847](https://doi.org/10.1214/19-AOS1847); [Katsevich & Ramdas 2020, "Simultaneous high-probability bounds on the false discovery proportion in structured, regression and online settings", Ann. Statist. 48(6):3465–3487, doi:10.1214/19-AOS1938](https://doi.org/10.1214/19-AOS1938)
- Storey, Taylor & Siegmund (2004) define the target property "conservative point estimation", $E[\widehat{\mathrm{FDR}}] \ge \mathrm{FDR}$, and "simultaneous conservative consistency" over thresholds. [unverified in session] — [doi:10.1111/j.1467-9868.2004.00439.x](https://doi.org/10.1111/j.1467-9868.2004.00439.x)

### Inferences
Metric menu for evaluating an FDP or power estimator in a simulation with $B$ replicates (my synthesis of the practices above). Here $b = 1, \ldots, B$ indexes replicates and $\mathrm{TPR}_b = S_b/m_1$.

1. Per-replicate error: $e_b = \widehat{\mathrm{FDP}}_b - \mathrm{FDP}_b$. Report the mean (bias), SD, RMSE and median absolute error, plus a scatter of $\widehat{\mathrm{FDP}}_b$ against $\mathrm{FDP}_b$ with the identity line.
2. Error against the target FDR: $\widehat{\mathrm{FDP}}_b - \mathrm{FDR}$, where $\mathrm{FDR}$ is the replicate mean of $\mathrm{FDP}_b$. Under strong dependence an estimator can be unbiased for FDR yet have zero correlation with the realised FDP. Estimators conditional on latent factors (Efron's $A$, PFA) aim to track the realised $\mathrm{FDP}_b$.
3. Conservativeness: the share of replicates with $\widehat{\mathrm{FDP}}_b \ge \mathrm{FDP}_b$.
4. Tracking: the correlation between $\widehat{\mathrm{FDP}}_b$ and $\mathrm{FDP}_b$ across replicates. The same applies to $\widehat{S}_b$ against $S_b$, and to the estimated average power against the realised $\mathrm{TPR}_b$.
5. Coverage: for $(1-\alpha)$ bounds, the share of replicates with $\mathrm{FDP}_b \le \overline{\mathrm{FDP}}_b$ (or $S_b \ge \underline{S}_b$), plus the mean bound width.
6. Ranking: for procedures $A$ and $B$, whether $\mathrm{sign}(\widehat{\mathrm{pow}}_A - \widehat{\mathrm{pow}}_B)$ matches $\mathrm{sign}(\mathrm{TPR}_A - \mathrm{TPR}_B)$, both per replicate and in the averages. Use paired replicates, with the same data for both procedures.

Evaluating against the realised FDP matters more under dependence because the gap between realised FDP and FDR grows with correlation (Section 6).

### Gaps
- I could not open the full simulation sections of Fan, Han & Gu (2012), Schwartzman & Lin (2011) or Gadbury et al. (2008), because PMC and arXiv PDF fetches failed. The exact metric sets (e.g. whether Fan et al. report $\mathrm{SD}(\widehat{\mathrm{FDP}} - \mathrm{FDP})$ or relative error) and their replicate counts are unverified.
- I found no paper that explicitly evaluates whether an FDR or power estimator ranks multiple-testing procedures correctly. Treat that criterion as a proposal, not established practice.
- Qiu, Klebanov & Yakovlev (2005) on FDR estimation instability is cited in Section 6 but was not verified in session.

## 6. Effect of strong dependence on the variance of FDP and power estimates; implications for the number of simulation replicates

### Takeaway
Dependence leaves the *expected* number of false discoveries unchanged ($E[V] = m_0 t$ for any dependence when null p-values are uniform), but it can inflate $\mathrm{Var}(V)$, $\mathrm{Var}(\mathrm{FDP})$ and the variance of $\widehat{\mathrm{FDR}}$ by orders of magnitude (Owen 2005; Efron 2007; Schwartzman & Lin 2011). Under exchangeable or factor-type correlation the realised FDP does not concentrate as $m \to \infty$, and the Storey-type estimator is inconsistent. So the number of simulation replicates must be set from the *observed* between-replicate SD of FDP and TPR under the actual dependence, not from binomial formulas, and procedure comparisons should use paired replicates.

### Cited Findings
- Owen (2005), "Variance of the number of false discoveries", JRSS-B 67(3):411–426. Dependence between tests greatly affects $\mathrm{Var}(V)$, and assuming independence gives an inadequate variance formula. The variance formula involves $O(d^2)$ correlations (naive cost $O(nd^2)$), and sampling pairs of tests approximates it at a cost independent of $d$. A later paper notes that Owen quantified the variance of the number of discoveries under arbitrary correlation but gave no FDR results. (verified, abstract and citing-paper level) — [doi:10.1111/j.1467-9868.2005.00509.x](https://academic.oup.com/jrsssb/article/67/3/411/7109471); [RePEc record](https://ideas.repec.org/a/bla/jorssb/v67y2005i3p411-426.html)
- Schwartzman & Lin (2011): approximations for the mean, variance, distribution and quantiles of the FDR estimator under arbitrary correlation. They give a necessary condition for consistency and show it fails under exchangeable correlation, so more tests do not reduce the variability. (verified, abstract) — [doi:10.1093/biomet/asq075](https://doi.org/10.1093/biomet/asq075)
- Efron (2007, Ann. Statist.) derives closed-form accuracy formulas for estimated fdr's, used to compare theoretical, permutation and empirical nulls. (verified, abstract) — [doi:10.1214/009053606000001460](https://projecteuclid.org/euclid.aos/1188405614)
- Efron (2007, JASA) and Efron (2010, ch. 7–8) express the correlation penalty through the root-mean-square correlation $\alpha$ of the $z$-values. Even small $\alpha$ (about 0.1) with large $m$ makes the empirical null distribution, and hence $V$, vary substantially between replicates. [unverified in session] — [doi:10.1198/016214506000001211](https://doi.org/10.1198/016214506000001211); [doi:10.1017/CBO9780511761362](https://doi.org/10.1017/CBO9780511761362)
- Qiu, Klebanov & Yakovlev (2005), "Correlation between gene expression levels and limitations of the empirical Bayes methodology for finding differentially expressed genes", Stat. Appl. Genet. Mol. Biol. 4:Art. 34. Using real inter-gene correlation, they show FDR-based and empirical Bayes estimates become highly unstable. Qiu & Yakovlev (2006), "Some comments on instability of false discovery rate estimation", J. Bioinform. Comput. Biol. 4(5):1057–1068, makes a related point. [unverified in session] — [doi:10.2202/1544-6115.1157](https://doi.org/10.2202/1544-6115.1157); [doi:10.1142/S0219720006002338](https://doi.org/10.1142/S0219720006002338)
- Finner, Dickhaus & Roters (2007), "Dependency and false discovery rate: asymptotics", Ann. Statist. 35(4):1432–1455. Under equicorrelated normals, the BH FDP converges to a non-degenerate random limit. [unverified in session] — [doi:10.1214/009053607000000046](https://doi.org/10.1214/009053607000000046)
- Kim & van de Wiel (2008), "Effects of dependence in high-dimensional multiple testing problems", BMC Bioinformatics 9:114. Simulation study of how block and real-data correlation inflates the variability of FDP and power across replicates. [unverified in session] — [doi:10.1186/1471-2105-9-114](https://doi.org/10.1186/1471-2105-9-114)

### Inferences

**(derivation) Variance of $V$ at a fixed threshold.** For null indicators $I_i = 1\{p_i \le t\}$:

$$
\mathrm{Var}(V) = m_0 t(1-t) + \sum_{i \neq j \in \mathcal{H}_0} \left[ P(p_i \le t, p_j \le t) - t^2 \right]
$$

The first term is the binomial (independence) variance. The double sum over $m_0(m_0-1)$ pairs can dominate even when each pairwise covariance is small, which is Owen's point.

**(derivation) Equicorrelated one-sided $z$-tests.** Write $z_i = \sqrt{\rho}\,W + \sqrt{1-\rho}\,\epsilon_i$ with critical value $c$. Conditional on the shared factor $W$, the share of false rejections among the nulls tends to the random limit below. $\mathrm{Var}(V/m_0)$ therefore tends to a positive constant rather than to 0, which is the mechanism behind the Schwartzman–Lin inconsistency.

$$
\frac{V}{m_0} \to \Phi\left( \frac{\sqrt{\rho}\,W - c}{\sqrt{1-\rho}} \right)
$$

**Replicate counts (my derivation).** The Monte Carlo SE of the estimated FDR is $\mathrm{SD}(\mathrm{FDP})/\sqrt{B}$.

- Under independence at BH $q = 0.05$ with about 50 discoveries, $\mathrm{SD}(\mathrm{FDP}) \approx \sqrt{0.05 \cdot 0.95/50} \approx 0.03$. A Monte Carlo SE of 0.005 then needs $B \approx 36$.
- If dependence inflates $\mathrm{SD}(\mathrm{FDP})$ to 0.10, the same precision needs $B = 400$.
- Checking FDR control at $q$ to within ±0.01 at 95% confidence needs $B \approx (1.96 \cdot \mathrm{SD}/0.01)^2$, i.e. about 35 at SD 0.03 and about 385 at SD 0.10.

The same applies to TPR. A pilot run of about 50 replicates to estimate the between-replicate SDs is the practical way to choose $B$.

**Comparing procedures.** Run all procedures on the same simulated datasets and estimate the paired difference. The shared dependence factor cancels to a large extent, so far fewer replicates are needed to rank procedures than to estimate each one's absolute FDR.

**Microbiome implication.** Compositional closure induces negative correlations between taxa, and co-abundance structure adds factor-like dependence. Realised FDP and TPR for DA or feature-selection methods should therefore be expected to vary much more across replicates than binomial formulas suggest. The very low replicate count in Agronah & Bolker (2026), five per $n$, is adequate for their smoothed per-taxon power curves but not for estimating FDP variability. — [Agronah & Bolker 2026](https://arxiv.org/html/2606.16726v1)

### Gaps
- I could not extract Owen's explicit Mehler/Hermite-series variance formula, Schwartzman & Lin's exact consistency condition, or Efron's $\alpha$-based variance formula from the full texts in this session. The structure is described from the verified abstracts plus my derivations above.
- I found no paper that gives a formal rule for the number of simulation replicates needed in FDR or power benchmarks under dependence. The rule above is my inference from standard Monte Carlo error.
