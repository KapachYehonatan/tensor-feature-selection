# Planted real-data truth judges FDR estimators

**The planned E20 design (real X, permuted labels, a multiplicative implant on a planted raw-feature set, no renormalisation) is the right ground truth for this thesis, and its marginal truth table is fair to every pipeline it scores.** It belongs to the only design class in the literature that keeps $10^5$–$7 \times 10^5$ zero-inflated, strongly dependent features intact: real-data implantation, which Wirbel et al. (2024) found indistinguishable from real profiles while almost every parametric simulator was nearly perfectly separable from real data. It makes every untouched feature an exact marginal null. And because every E20 pipeline ends in a marginal Mann-Whitney test, the conditional non-nullness found in the toy check only matters for conditional selectors, which E20 does not score. Without ground truth, the literature offers three kinds of FDR tool, and they answer different questions. Plug-in point estimates (permutation/SAM, Storey's $\hat\pi_0$ and q-value, Efron's local fdr, knockoff ratios) estimate the expected FDR. Factor and conditional estimators (Efron's conditional Fdr, principal factor approximation) target the realized false discovery proportion (FDP) but assume Gaussian statistics. Simultaneous confidence bounds (closed testing, permutation envelopes, reference families, knockoff bounds) bound the realized FDP with probability at least $1-\alpha$. Only the permutation-calibrated tools stay valid with ties, zero inflation and arbitrary dependence. Applied to E20, three findings change the plan. First, for a BH rejection set the Storey estimate is exactly $\hat\pi_0 q$, and the permutation plug-in of a rank test is about $q$ times a tail-calibration factor, so both are calibration checks rather than FDP estimators. Second, the held-out $1-\hat\pi_1$ equals the FDP plus $(1-\mathrm{FDP})$ times twice the rate at which true discoveries flip sign on the held-out rows. Third, none of the three estimators sees the raw-feature FDP of a cluster discovery; that needs a member-level post hoc bound. Two properties of the implant mechanism matter as much as the choice of estimators. A multiplicative implant can move a column's AUROC by at most $\pi^2/2$ for prevalence $\pi$, which favours high-prevalence (coarse) columns. And each scenario favours the feature set that matches its planted unit. Under strong dependence the replicate SD of the FDP is plausibly 0.1–0.2, so 100–400 paired replicates per cohort and setting are needed for a Monte Carlo SE of 0.01; a 50-replicate pilot should fix the number.

*Conventions.* A citation marked **unverified** is a standard paper whose content comes from background knowledge and was not re-checked against the source during the research. **Secondary** means checked only through another paper or a search summary. *Derived here* marks this report's own derivations; those that drive design choices were checked numerically. Notation follows `docs/stages/notation.md`: raw features $j = 1, \dots, d$; columns (cluster features) $z_k$ with member sets $C_k$, $k = 1, \dots, m$; $S^*$ is the planted raw-feature set; $p$ is reserved for p-values.

## Real-data implantation is the only truth design that scales to 10⁵ sparse features

Benchmarks of multiple-testing and differential-abundance (DA) methods create ground truth in seven recurring ways. What separates them is not sophistication but **which null hypothesis each makes exactly true**. The third column of the table is what matters for this thesis.

| Design | How labels and signal are made | What is exactly true | Examples |
|---|---|---|---|
| Parametric simulators, univariate or multivariate | Groups are simulated from a count model (multinomial, Dirichlet-multinomial, NB, ZINB, Gaussian copula, rank-based, multivariate hypergeometric); chosen features get scaled means or prevalences | Nulls hold only inside the model | [McMurdie & Holmes 2014](https://doi.org/10.1371/journal.pcbi.1003531); [Calgaro et al. 2020](https://doi.org/10.1186/s13059-020-02104-1); [SparseDOSSA2](https://doi.org/10.1371/journal.pcbi.1008913); [metaSPARSim](https://doi.org/10.1186/s12859-019-2882-6); [MIDASim](https://microbiomejournal.biomedcentral.com/articles/10.1186/s40168-024-01822-z) (secondary); [Kohnert & Kreutz 2025](https://doi.org/10.1371/journal.pone.0321452) |
| Semi-parametric resampling | Real samples are resampled through a fitted model | As defined by the tool | [Yang & Chen 2022](https://doi.org/10.1186/s40168-022-01320-0); [SPsimSeq](https://doi.org/10.1093/bioinformatics/btaa105) |
| Real-data implantation (plasmode) | Real samples are split at random or labels are permuted; values in one group are multiplied, or zeros and non-zeros are swapped | Untouched features are exact marginal nulls, on the scale of the implant | [Gadbury et al. 2008](https://doi.org/10.1371/journal.pgen.1000098); [Thorsen et al. 2016](https://doi.org/10.1186/s40168-016-0208-8); [Korthauer et al. 2019](https://doi.org/10.1186/s13059-019-1716-1); [Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/) |
| Variant: per-feature null permutation | Real signal features are kept; every other feature is permuted independently | Marginal and conditional nulls, but the dependence is destroyed | [Li et al. 2022](https://doi.org/10.1186/s13059-022-02648-4) |
| Real X, simulated y | y is drawn from a model on a chosen causal set | Conditional nulls, $x_j \perp y$ given all other features | [Candès et al. 2018](https://doi.org/10.1111/rssb.12265); [Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2) |
| Null only | One group is split, or labels are permuted; nothing is planted | Global null; FDR equals $P(V \ge 1)$; no power | [Weiss et al. 2017](https://doi.org/10.1186/s40168-017-0237-y); [Nearing et al. 2022](https://doi.org/10.1038/s41467-022-28034-z) |
| Wet-lab truth | Spike-ins or mock communities | A handful of features | [Gamboa-Tuz et al. 2025](https://doi.org/10.1101/2025.02.13.638109) (preprint) |
| Proxy truth | Known physiology, or concordance between halves or methods | Approximate | [Calgaro et al. 2020](https://doi.org/10.1186/s13059-020-02104-1) |

The decisive evidence on realism comes from Wirbel et al. They trained a cross-validated LASSO to tell real samples from simulated ones. It separated them "with almost perfect accuracy in nearly all cases, except for data generated from sparseDOSSA", and the authors concluded that "all of the assessed simulation frameworks produced unrealistic metagenomic data". Their implanted profiles, by contrast, were "virtually indistinguishable from real samples". They also traced the field's divergent DA recommendations to the choice of simulation framework: under negative-binomial and beta-binomial simulations, **no DA method exceeded a mean AUROC of 0.7** ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)).

The mechanism is a match between generator and method. Weiss et al. found lower FDR on gamma-Poisson data because that distribution is "a closer relative to the negative binomial assumption of edgeR and DESeq" ([Weiss et al. 2017](https://doi.org/10.1186/s40168-017-0237-y)). Calgaro et al. found that "methods perform well on simulated data that conforms to the assumptions of the method" ([Calgaro et al. 2020](https://doi.org/10.1186/s13059-020-02104-1)). Template simulators also miss structure: metaSPARSim underestimates the share of zeros, and bimodality is the worst-matched property ([Kohnert & Kreutz 2025](https://doi.org/10.1371/journal.pone.0321452)). Hawinkel et al. warn that most simulation studies "discard the correlation between species", although that correlation "can negatively affect the performance of statistical methods" ([Hawinkel et al. 2019](https://doi.org/10.1093/bib/bbx104), abstract only).

Two further points are specific to this thesis (*derived here*). First, a simulator that reproduces feature–feature dependence has to model a $d \times d$ correlation, through a copula or a rank-based scheme. At $d = 10^5$–$7 \times 10^5$ that is exactly the dense similarity matrix the project rules out for memory reasons. Second, every published realism check compares marginal or sample-level summaries, never the dependence structure, and the dependence structure is what drives FDP variability. Keeping the real X is the only way to be sure the dependence is right.

The designs guarantee different nulls. With random labels, implantation makes $x_j \perp y$ exact for every untouched feature $j$, because $y$ is independent of X and $x_j$ is unchanged. This holds only on the scale where the signal was planted. After closure, a planted increase changes every other feature's relative abundance. In McMurdie & Holmes's simulation, "fold-change estimates for every other OTU are affected". When 10% of OTUs were increased in one group, "all but ANCOM had a highly inflated average FDR, in some cases exceeding 40%" ([Weiss et al. 2017](https://doi.org/10.1186/s40168-017-0237-y)). Wirbel et al. alternate the implanted group to avoid this. Implanting into one group only "led to abundance shifts in background features", and the observed FDR rose with effect size ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)). Whether those background shifts count as errors depends on the estimand (absolute or relative abundance), not on the method.

Designs that simulate y on real X guarantee the other kind of null: "a variant is null if it is independent of the trait conditionally on all other variants". Under that definition, marginal tests are scored as false on correlated non-causal neighbours, so genomic benchmarks score groups, or clumps that cover a causal variant, instead ([Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2)). Implantation gives the opposite: marginal truth, not conditional truth. The planted feature becomes a collider of its original value and $y$, so conditioning on it makes correlated untouched features informative about $y$. This is *derived here*: no paper was found that discusses it, and the E20 toy check agrees.

Li et al.'s variant permutes each null feature independently. This makes both nulls exact, at the price of destroying exactly the dependence that makes FDR control hard ([Li et al. 2022](https://doi.org/10.1186/s13059-022-02648-4)). Null-only designs give the global null, where FDP equals 1 whenever anything is rejected. Their "FDR" is therefore $P(V \ge 1)$, a family-wise error rate, and they say nothing about power.

Benchmarks summarise results as the observed FDR, which is the replicate mean of $\mathrm{FDP} = V/\max(R,1)$ at a nominal level. They pair it with recall and with a threshold-free ranking score. Wirbel et al. flag a method if its mean observed FDR exceeds 10% in more than 10% of settings, and they rank by AUROC only among calibrated methods ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)). That convention is necessary because "the methods with the highest FPR also had the highest AUC values" ([Thorsen et al. 2016](https://doi.org/10.1186/s40168-016-0208-8)).

Replicate counts range from three (Weiss), through 100 (Gadbury, Korthauer, and Wirbel's main dataset), to 1,000 permutations (Calgaro, Li). Monte Carlo error is rarely reported. Korthauer et al. give the mean and SE over 100 replications ([Korthauer et al. 2019](https://doi.org/10.1186/s13059-019-1716-1)); Sesia et al. give 95% intervals over 10 ([Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2)).

One headline result bears directly on the thesis. In Wirbel's implant benchmark, **Wilcoxon (Mann-Whitney), the t-test, limma, LM and fastANCOM had observed FDR close to the nominal level and high sensitivity**. By contrast, fitZig reached an observed FDR of 80%, and naive tests reached about 40% under moderate confounding (φ = 0.4) ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)). One reporting caveat follows from the FDP convention: a replicate with no discoveries counts as FDP = 0. A low-power method can therefore look calibrated simply by rarely rejecting, so the share of replicates with no discoveries belongs next to every observed FDR.

## Without truth, FDR tools estimate three different quantities

Write $m$ for the number of tests (here, the columns of a feature set) and $\mathcal{H}_0$ for the set of null columns, with $m_0 = \pi_0 m$. At a p-value threshold $t$, $R(t)$ is the number of discoveries and $V(t)$ the number of false ones. The realized proportion is $\mathrm{FDP} = V/\max(R,1)$, and $\mathrm{FDR} = E[\mathrm{FDP}]$ is its expectation. Dependence is what pulls these two apart. If null p-values are marginally uniform, then $E[V(t)] = m_0 t$ under any dependence, but the variance is

$$
\mathrm{Var}(V) = m_0 t (1 - t) + \sum_{i \neq j \in \mathcal{H}_0} \left( P(p_i \le t, p_j \le t) - t^2 \right)
$$

The double sum runs over $m_0(m_0 - 1)$ pairs, so it can dominate even when each covariance is small. Owen showed that dependence greatly affects this variance and that the independence formula is inadequate ([Owen 2005](https://academic.oup.com/jrsssb/article/67/3/411/7109471)). Schwartzman & Lin derived the mean, variance and quantiles of the standard FDR estimator under arbitrary correlation, and showed that it is **not consistent under exchangeable correlation**: more tests do not reduce its variability ([Schwartzman & Lin 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3412603)). Under equicorrelated normals, the BH FDP converges to a random limit rather than a constant ([Finner, Dickhaus & Roters 2007](https://doi.org/10.1214/009053607000000046), unverified).

With co-abundance and compositional dependence, a procedure can control the FDR exactly while its realized FDP in this cohort is far above $q$. Each tool below should therefore be read in terms of which of the two quantities it targets.

### Plug-in estimates target the expectation, not this dataset's FDP

The permutation plug-in replaces the unknown $V(t)$ with the average number of discoveries over $B$ label permutations. Here $R^{*b}(t)$ is the number of columns with $p \le t$ under the $b$-th permutation:

$$
\hat{\mathrm{FDR}}_{\mathrm{perm}}(t) = \frac{\frac{1}{B} \sum_{b=1}^{B} R^{*b}(t)}{\max\left(1, R(t)\right)}
$$

SAM used this estimator with its moderated statistic, taking the median count ([Tusher et al. 2001](https://doi.org/10.1073/pnas.091062498), unverified). Storey & Tibshirani showed that pooled permutation p-values give the same estimator up to the choice of $\hat\pi_0$ ([Storey & Tibshirani 2003](https://doi.org/10.1073/pnas.1530509100), unverified). Its estimand is $E[V]/R$, an mFDR-type quantity, and its known bias is **conservative**. Permuting a feature that carries real signal inflates the null count, most for mean-difference statistics and least for t-statistics ([Jiao & Zhang 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2638866), citing Xie et al. 2005). Hemerik & Goeman turned SAM into **exact $(1-\alpha)$ confidence upper bounds for the FDP**, implemented in the R package confSAM ([Hemerik & Goeman 2018](https://academic.oup.com/jrsssb/article/80/1/137/7048415)).

The SAM form pools test statistics across features. That assumes one shared null distribution, which fails for sparse columns: a column with 3 non-zero values has a different, discrete permutation null from a column with 300 (*derived here*). For rank tests, the pooling must be done on p-values. A permutation FDR for discrete microbiome statistics (DS-FDR) exists ([Jiang et al. 2017](https://doi.org/10.1128/mSystems.00092-17), unverified).

Storey's estimators ([Storey 2002](https://doi.org/10.1111/1467-9868.00346), unverified) are

$$
\hat\pi_0(\lambda) = \frac{\#\{k : p_k > \lambda\}}{m (1 - \lambda)}
$$

$$
\hat{\mathrm{FDR}}_{\lambda}(t) = \frac{\hat\pi_0(\lambda) \, m \, t}{\max\left(1, R(t)\right)}
$$

Let $F_1$ be the CDF of the non-null p-values. By linearity alone,

$$
E\left[ \hat\pi_0(\lambda) \right] = \pi_0 + \pi_1 \frac{1 - F_1(\lambda)}{1 - \lambda}
$$

so $\hat\pi_0$ is biased upward under any dependence, provided the null p-values are uniform or super-uniform. What dependence breaks is concentration. In one dataset the realized null histogram can be tilted and push $\hat\pi_0$ below $\pi_0$. Plug-in adaptive procedures that are valid under independence can lose FDR control under positive dependence ([Blanchard & Roquain 2009](https://jmlr.org/papers/v10/blanchard09a.html), unverified). Storey, Taylor & Siegmund proved finite-sample conservativeness only under independence ([2004](https://doi.org/10.1111/j.1467-9868.2004.00439.x), unverified).

Discrete p-values are super-uniform, so they inflate $\hat\pi_0$ further. Liang gives conservative $\pi_0$ and FDR estimators for discrete p-values, implemented in DiscreteQvalue ([Liang 2016](https://econpapers.repec.org/RePEc:bla:biomet:v:72:y:2016:i:2:p:639-648)). Untestable features push $\hat\pi_0$ toward 1. The standard remedy is a filter that is independent of the test statistic under the null ([Bourgon et al. 2010](https://doi.org/10.1073/pnas.0914005107), unverified).

Only two constructions bound the non-null share from below honestly. Meinshausen & Rice give a lower $(1-\alpha)$ bound on $\pi_1$, but it assumes independence ([Meinshausen & Rice 2006](https://arxiv.org/abs/math/0501289)). Meinshausen & Bühlmann give a lower bound on the number of false nulls that is **valid under general dependence**, through permutations ([Meinshausen & Bühlmann 2005](https://econpapers.repec.org/RePEc:oup:biomet:v:92:y:2005:i:4:p:893-907)).

Efron's two-groups model gives the local false discovery rate:

$$
\mathrm{fdr}(z) = \frac{\pi_0 f_0(z)}{f(z)}
$$

Here $f_0$ can be an empirical null fitted to the central peak of the z-histogram ([Efron 2004](https://doi.org/10.1198/016214504000000089), unverified). Under correlation the realized null is wider or narrower than $N(0,1)$, so Efron proposed conditioning on a dispersion variate whose spread grows with the root-mean-square correlation ([Efron 2007](https://doi.org/10.1198/016214506000001211), unverified). The empirical null adapts to the realized dispersion, and that is why it gets closer to the realized FDP. It is fragile here, however. A spike of tied z-values from zero-inflated columns narrows the central fit, and a null that is too narrow makes the tail fdr too small, which is **anti-conservative**. This is *derived here*; no study was found that tests the empirical null on heavily tied statistics.

Knockoffs and mirror statistics share one more estimator. The count of large negative statistics stands in for the count of large positive null statistics:

$$
\hat{\mathrm{FDP}}_{+}(t) = \frac{1 + \#\{j : W_j \le -t\}}{\max\left(1, \#\{j : W_j \ge t\}\right)}
$$

Stopping at the smallest $t$ with $\hat{\mathrm{FDP}}_{+}(t) \le q$ controls the FDR exactly if the null signs are fair coin flips ([Barber & Candès 2015](https://doi.org/10.1214/15-AOS1337), unverified). Model-X knockoffs need the joint law of X to be known ([Candès et al. 2018](https://doi.org/10.1111/rssb.12265)). Data-splitting mirrors need the null coefficient distributions to be symmetric, which holds only asymptotically ([Dai et al. 2020](https://arxiv.org/abs/2002.08542)). For zero-inflated columns both conditions are doubtful. Gaussian knockoffs cannot reproduce point masses at zero, and a feature with a handful of non-zero values has a skewed, discrete coefficient estimate on each half (*derived here*; no study of either failure was found).

### Factor and conditional estimators target the realized FDP, under Gaussian assumptions

Principal factor approximation conditions on the realized values of a few common factors. Given those factors, the remaining dependence is weak, which gives a **consistent estimate of the realized FDP** under arbitrary covariance ([Fan, Han & Gu 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3983872)). Fan & Han extended it to an unknown covariance estimated by POET ([Fan & Han 2017](https://arxiv.org/abs/1305.7007)). Factor-adjusted testing follows the same route: surrogate variables ([Leek & Storey 2008](https://doi.org/10.1073/pnas.0808709105), unverified), FAMT ([Friguet et al. 2009](https://doi.org/10.1198/jasa.2009.tm08332), unverified), and the Huber-robust FarmTest ([Fan et al. 2019](https://doi.org/10.1080/01621459.2018.1527700), unverified).

The guarantee is consistency, not conservativeness. All these methods assume approximately Gaussian z-statistics and a factor covariance. Here the statistics are discrete and tied, and correlations between rare columns rest on a few shared non-zero values. These estimators are the conceptually right answer to "what is this dataset's FDP", but the wrong tool for sparse counts.

### Confidence bounds cover the realized FDP with probability 1 − α

Closed testing tests every intersection hypothesis $H_I$ locally and rejects $H_I$ only if every superset is rejected. The number of false discoveries in any set $S$ is then bounded by the size $t_\alpha(S)$ of the largest non-rejected subset of $S$, simultaneously for all sets:

$$
P\left( V(S) \le t_\alpha(S) \ \forall S \right) \ge 1 - \alpha
$$

Because the bound holds simultaneously for every set, $S$ can be chosen after seeing the data ([Goeman & Solari 2011](https://doi.org/10.1214/11-STS356)). Simes local tests make this valid under PRDS, and a fast algorithm exists for large problems ([Goeman et al. 2019](https://arxiv.org/pdf/1611.06739), complexity unverified). Only closed-testing procedures are admissible for FDP control ([Goeman, Hemerik & Solari 2021](https://doi.org/10.1214/20-AOS1999), unverified).

Reference families reach the same kind of post hoc bound through joint error rate (JER) control. Calibrate rejection sets $R_k$ with allowances $\zeta_k$ so that, with probability at least $1-\alpha$, every $R_k$ contains at most $\zeta_k$ nulls. Then, for every $S$,

$$
\bar V(S) = \min\left( \lvert S \rvert, \min_{k} \left( \lvert S \setminus R_k \rvert + \zeta_k \right) \right)
$$

This is the post hoc bound of [Blanchard, Neuvial & Roquain (2020)](https://projecteuclid.org/euclid.aos/1594972818). The Simes-type template, with $R_k = \{i : p_i \le \lambda k/m\}$ and $\zeta_k = k - 1$, can be calibrated either parametrically or by permutations (this parametrization is unverified).

Validity under dependence comes from one of three sources. Simes inequalities give it under PRDS. Permutation invariance gives it exactly under arbitrary dependence, provided the null part is exchangeable across samples ([Meinshausen 2006](https://doi.org/10.1111/j.1467-9469.2005.00488.x), unverified; [Hemerik, Solari & Goeman 2019](https://arxiv.org/pdf/1808.05528), details unverified; [Vesely, Finos & Goeman](https://arxiv.org/abs/2102.11759)). The knockoff coin-flip property gives it for knockoff paths. The Katsevich–Ramdas bound on a knockoff path uses the constant

$$
c(\alpha) = \frac{\log(1/\alpha)}{\log(2 - \alpha)}
$$

which is 3.59 at $\alpha = 0.1$ and 4.49 at $\alpha = 0.05$. The high-probability bound on the FDP is therefore **3.6 to 4.5 times the knockoff+ point estimate** ([Katsevich & Ramdas 2020](https://arxiv.org/abs/1803.06790); constant as given in [Li, Maathuis & Goeman 2024](https://arxiv.org/abs/2212.12822v4), which improves on it uniformly). This factor is a useful reminder of how far the realized FDP can stray from a plug-in estimate. Hemerik extends resampling-based FWER control to false discovery exceedance, $P(\mathrm{FDP} \le \gamma) \ge 1-\alpha$ ([Hemerik 2025](https://arxiv.org/html/2509.02376v1)).

Two properties matter for this setting. Permutation bounds remain exactly valid with discrete, tied statistics, only more conservative. And their cost is $B$ permutations times $m$ tests, which is feasible with vectorised rank statistics. Simes-based bounds rely on PRDS, which negative compositional correlation does not guarantee. One caveat is *derived here*. Label permutation is exact only if null columns are exchangeable between groups. Group-dependent sequencing depth breaks that on real data, the Behrens–Fisher problem in another form.

### Replication rates estimate yet another quantity

GTEx used Storey's $\pi_1$ of replication p-values among discoveries to quantify eQTL sharing ([GTEx Consortium 2015](https://doi.org/10.1126/science.1262110), unverified). Jager & Leek's "science-wise FDR" fits a uniform–beta mixture to published p-values below 0.05 ([Jager & Leek 2014](https://doi.org/10.1093/biostatistics/kxt007), unverified). Heller et al.'s r-values control the FDR of replicability claims, which is a stricter estimand than the discovery FDR ([Heller, Bogomolov & Benjamini 2014](https://doi.org/10.1073/pnas.1314814111), unverified). None of these estimates the FDP of a discovery set. The held-out $1-\hat\pi_1$ that E18 uses is analysed exactly in the E20 section below.

### Power has six definitions, and data-driven estimates fail when signals are sparse

Write $S = R - V$ for the true discoveries, $T$ for the missed non-nulls and $m_1 = m - m_0$. "Power" then means one of the following:

| Name | Definition | Behaviour |
|---|---|---|
| Average power (TPR, sensitivity, expected discovery rate) | $E[S/m_1]$ | The benchmark standard, paired with the observed FDR |
| Any-pair power | $P(S \ge 1)$ | Saturates near 1 at large $m$ |
| All-pairs power | $P(S = m_1)$ | Near 0 for large $m_1$ |
| Expected true discoveries | $E[S]$ | Equals $m_1$ times average power when $m_1$ is fixed |
| FNR (Genovese–Wasserman, Sarkar) | $E[T/\max(m-R, 1)]$ | Near 0 when signals are sparse, even with no power |
| Marginal FNR (Sun–Cai) | $E[T]/E[m-R]$ | Used in compound decision theory |
| "FNR" in machine-learning usage | $1 - E[S/m_1]$ | Not the FNR in the row above |

Average power is "the expected ratio of correct rejections to the number of false nulls" (Benjamini & Liu 1999, via [Feser et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095931), secondary). Stepwise FWER and FDR procedures hardly differ in any-pair power, and differ most in all-pairs power ([Horn & Dunnett 2004](https://projecteuclid.org/euclid.lnms/1196285625)). The FNR of [Genovese & Wasserman 2002](https://doi.org/10.1111/1467-9868.00347) (unverified) divides by the non-rejections. When $\pi_1$ is tiny it is near zero whatever the procedure does, so it is useless as a stand-alone power summary in sparse settings (*derived here*). Benchmarks also pool replicates in two ways. The mean of per-replicate ratios estimates FDR and $E[S/m_1]$; the ratio of summed counts estimates $E[V]/E[R]$. Under strong dependence the two differ, and a write-up should say which one it uses.

Without truth, the plug-in power estimate (*derived here* from Storey's estimators) takes $\hat S = R - \hat\pi_0 m t = R(1 - \hat{\mathrm{FDR}})$ true discoveries out of $\hat m_1 = m(1-\hat\pi_0)$ non-nulls. Efron's local-fdr framework gives the more principled diagnostics. The locfdr package returns Efdr, "the expected false discovery rate for the non-null cases, a measure of the experiment's power", and the non-null CDF of fdr. Its `mult` argument projects Efdr to larger sample sizes ([locfdr manual](https://cran.r-project.org/web/packages/locfdr/locfdr.pdf); [Efron 2007](https://projecteuclid.org/euclid.aos/1188405614)). Lower confidence bounds replace point estimates in three ways: on $\pi_1$ ([Meinshausen & Rice 2006](https://arxiv.org/abs/math/0501289)), on the number of false nulls under dependence ([Meinshausen & Bühlmann 2005](https://econpapers.repec.org/RePEc:oup:biomet:v:92:y:2005:i:4:p:893-907)), and on the true discoveries in any selected set, $\lvert S \rvert - \bar V(S)$ from closed testing ([Goeman & Solari 2011](https://doi.org/10.1214/11-STS356)).

Sample-size tools all rest on the two-group mixture with independent tests. Examples are Jung's FDR sample size, Pounds & Cheng, and Liu & Hwang's `ssize.fdr` ([Jung 2005](https://doi.org/10.1093/bioinformatics/bti456); [Liu & Hwang 2007](https://doi.org/10.1093/bioinformatics/btl664); both unverified). Others simulate from models fitted to real data, such as PROPER, powsimR and binomial thinning ([Wu et al. 2015](https://doi.org/10.1093/bioinformatics/btu640); [Gerard 2020](https://doi.org/10.1186/s12859-020-3450-9); both unverified). Microbiome power work points one way. Agronah & Bolker simulate DESeq2 with BH at FDR 0.1 from models fitted to 30 real datasets. At 20 samples per group, predicted per-taxon power is **well below 80% for all datasets, even for high-abundance taxa with medium-to-high fold change**. They conclude that "many existing microbiome differential abundance studies may be considerably underpowered". Their design used only five replicate datasets per sample size ([Agronah & Bolker 2026](https://arxiv.org/html/2606.16726v1)). mPower (2026) brings real-data-based power analysis to microbiome studies ([mPower](https://link.springer.com/article/10.1186/s40168-026-02427-4), details unverified).

The decisive point for this setting is the sparse regime (*derived here*). Under independence at $\lambda = 1/2$, the SD of $\hat m_1$ is $\sqrt{m}$. A simulation gave 701 columns against the predicted 707 at $m = 5 \times 10^5$, and 22 against 22.4 at $m = 500$. A planted set of a few hundred raw features in a feature set of $5 \times 10^5$ columns, or a few planted bacteria among about 500 bacterium columns, therefore sits inside the noise of $\hat m_1$, and dependence widens that noise further. **Data-driven average power is unidentifiable here.** The defensible no-truth power quantities are $\hat S$ and, better, a valid lower bound on the true discoveries.

| Tool | Estimand | Guarantee | Under strong dependence | Ties and zero inflation | Fit for this setting |
|---|---|---|---|---|---|
| Permutation plug-in | $E[V(t)]/R(t)$ | Conservative from non-null contamination (none for rank tests, see below) | Unbiased for $E[V]$; does not track the realized FDP | Valid if p-values, not statistics, are pooled | Yes, as a calibration check |
| Storey $\hat\pi_0$, q-value | FDR | Conservative in expectation | Not consistent under exchangeable correlation | Discrete p-values inflate $\hat\pi_0$ | Only where $\pi_0$ is well below 1 |
| Local fdr, empirical null | Bayes fdr; conditional on dispersion | $\hat\pi_0$ conservative | Conditioning tracks the realized FDP | A tie spike can narrow the null (derived here) | No |
| Factor methods (PFA, FAMT, SVA) | Realized FDP | Consistent, not conservative | Built for factor dependence | Need Gaussian z | No |
| Knockoffs, mirrors | FDR of the stopping rule | Exact (knockoff+) or asymptotic | Valid if the X model is exact | Zeros break exchangeability or symmetry (derived here) | No |
| Simes closed testing | Realized FDP of any set | $1-\alpha$, simultaneous | Needs PRDS | Conservative | Doubtful under negative correlation |
| Permutation bounds (confSAM, envelopes, JER, sum tests) | Realized FDP of any set | $1-\alpha$, simultaneous | Arbitrary, given exchangeability | Valid, conservative | Yes |
| Held-out $1-\hat\pi_1$ | FDP plus non-replication | Conservative (derived below) | Needs independent held-out rows | Inherits the $\hat\pi_0$ issues | Yes, as in E18 |
| Meinshausen–Bühlmann bound | Lower bound on $m_1$ | $1-\alpha$ | Arbitrary, via permutations | Valid | Optional |

## E20's truth is marginal, exact and tied to a resolution

The marginal truth table is fair to every E20 pipeline (*derived here*). The labels are a random permutation, so $y$ is independent of X. Every untouched raw feature is unchanged, hence $x_j \perp y$ exactly. Every column with no planted member is a function of untouched features only, so it is an exact null too, provided its member set does not depend on $y$ (see the partition point below). All final claims in E20 are marginal two-sided Mann-Whitney tests, whether on all columns or on the K screened columns of the second half. The screen on the first half uses rows independent of the second half, so null columns stay exact nulls on the half where they are tested. The toy check showed that untouched features are not conditional nulls given the planted ones, and the collider argument explains why. That matters only if a conditional selector (an L1 path, knockoffs) is scored on its own claims. In that case the marginal truth table would be biased against it, and the genomics remedy is to score groups ([Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2)).

One consequence deserves explicit mention. Under implantation, marginal association does **not** spread to co-abundant partners of the planted features, as it would if a disease changed a bacterium in a real guild. E20's non-null set is exactly $S^*$, which makes it sparser and cleaner than biology.

The column rule "true iff it contains a planted member" is the field standard. The multilayer knockoff filter defines a group as null iff all members are null, and counts a group as selected if any member is selected ([Katsevich & Sabatti 2019](https://ar5iv.labs.arxiv.org/html/1706.09375)). KnockoffZoom counts a discovery as true "if and only if the reported set of SNPs includes a causal variant" ([Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2)). BLiP, Benjamini–Heller cluster FDR and Mandozzi–Bühlmann use the same rule ([Spector & Janson 2025](https://ar5iv.labs.arxiv.org/html/2203.17208); [Benjamini & Heller 2007](https://ideas.repec.org/a/bes/jnlasa/v102y2007mdecemberp1272-1281.html), secondary; [Mandozzi & Bühlmann 2016](https://stat.ethz.ch/Manuscripts/buhlmann/hierarchicaltesting-JASA2016.pdf)).

For E20 the rule is also exactly right for the Mann-Whitney null (*derived here*, sketch). Take enrichment ($c > 1$) and mean aggregation. A case's column value is its untouched value plus a term

$$
\frac{(c-1)}{\lvert C_k \rvert} \sum_{j \in C_k \cap S^*} x_j \ge 0
$$

Under random labels the untouched values are exchangeable between groups. The case distribution therefore stochastically dominates the control distribution, and the column's AUROC exceeds 1/2 whenever a planted member has positive prevalence. Depletion is symmetric. Mixed directions inside one column could cancel, so each replicate should use one direction per column.

The rule says nothing about dilution. A column whose one planted member makes up 2% of its mean is "true" with a negligible effect. This is the microbiome form of the spatial-specificity paradox: a significant cluster says only that "there is at least one active variable in C" ([Mandozzi & Bühlmann 2016](https://stat.ethz.ch/Manuscripts/buhlmann/hierarchicaltesting-JASA2016.pdf)), and in neuroimaging one significant cluster spanned more than 11 anatomical regions ([Woo, Krishnan & Wager 2014](https://pubmed.ncbi.nlm.nih.gov/24412399/)).

The implant can leak into the partition (*derived here*). Signed average linkage and the signed Bernoulli-join are fitted on X. If they are refitted on the implanted data, membership depends on $y$: whether an untouched gene stays in the cluster of a planted gene depends on how the implant changed their correlation. Conditioning on "this column has no planted member" then no longer leaves an exact null. Fitting the partition and the prevalence filter on the un-implanted X removes the problem. Both are label-free, and with random labels they are independent of $y$. It is also the only affordable choice: a signed Bernoulli-join fit took 4–5 minutes and about 19 GB on JoS in E18, and refitting it per replicate is out of reach.

Not renormalising keeps the estimand clean. The truth is "distribution differs on the supplied scale", and the closure artefacts that inflated FDR in Weiss's and Wirbel's one-sided implants cannot arise ([Weiss et al. 2017](https://doi.org/10.1186/s40168-017-0237-y); [Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)). The cost is realism. A real bloom would lower every other relative abundance, and real-data Mann-Whitney would then rightly detect those shifts. Recording the planted share of total abundance per case sample shows how large that missing closure effect would have been.

The multiplicative mechanism limits what Mann-Whitney can see (*derived here*). Take a raw feature with prevalence $\pi_j$, the share of non-zero values, which is equal in the two groups under random labels. Multiplying its values by $c$ in cases changes the order only of case–control pairs where both values are non-zero. Hence

$$
A_j - \frac{1}{2} = \pi_j^2 \left( A_j^{+}(c) - \frac{1}{2} \right)
$$

where $A_j^{+}(c) \le 1$ is the AUROC among non-zero values. The AUROC deviation is therefore **at most $\pi_j^2/2$, however large $c$ is**. A 20,000-sample simulation reproduced the formula: 0.123 against 0.125 at $\pi = 0.5$, and 0.404 against 0.405 at $\pi = 0.9$, for $c \to \infty$. A gene detected in the filter's minimum 5% of samples can reach at most 0.00125. Discreteness adds a second limit. With $n = 100$, 50 cases and 5 detections, the smallest attainable two-sided p-value of the asymptotic test used in E18 is 0.023 (0.0012 at $n = 200$ with 10 detections). The BH threshold at $m = 5 \times 10^5$ lies between about $10^{-7}$ and $10^{-5}$, so such a feature can never be discovered in the small cohorts.

Collapse and cluster columns have the union prevalence of their members, so they can reach far larger deviations. The "sparse random features" scenario will therefore show low raw-feature power almost regardless of $c$, and any power advantage of coarse feature sets is partly a property of the mechanism. Wirbel et al. added a prevalence shift for a related reason: real colorectal-cancer effects were small and prevalence-driven, and scaling factors below 10 were the most realistic ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)).

The raw-feature FDP of a discovered set of columns $\mathcal{R}$ counts the null members of every discovered column:

$$
\mathrm{FDP}_{\mathrm{raw}} = \frac{\sum_{k \in \mathcal{R}} \lvert C_k \setminus S^* \rvert}{\max\left(1, \sum_{k \in \mathcal{R}} \lvert C_k \rvert\right)}
$$

It is the member-level analogue of Perone Pacifico et al.'s area FDP ([Perone Pacifico et al. 2004](https://www.stat.cmu.edu/tr/tr771/tr771.pdf)). It splits exactly into two parts (*derived here*): null members of false columns, which is the size-weighted FDP of Benjamini & Heller, and null "passengers" in true columns. Reporting the two parts separately shows whether a coarse feature set fails by discovering null columns or by dragging nulls along with true ones. Resolution transfer fails in both directions. In a knockoff simulation with 50 groups of 10, feature-level FDP 0.21 became **group-level FDP 0.58** ([Katsevich & Sabatti 2019](https://ar5iv.labs.arxiv.org/html/1706.09375)). Cluster-level control says nothing about members. The partition can also game column FDP: splitting a signal region into many small clusters adds true discoveries. Fixing the partition before testing and reporting a size-aware metric guards against this (*derived here*).

Power needs the same care across resolutions. Coverage power is the share of planted raw features that lie in some discovered column:

$$
\mathrm{Pow}_{\mathrm{cov}} = \frac{\lvert S^* \cap \bigcup_{k \in \mathcal{R}} C_k \rvert}{\lvert S^* \rvert}
$$

Coverage always rises with coarser columns, so Gablenz & Sabatti pair it with precision, measured as the number of features in rejected groups ([Gablenz & Sabatti](https://arxiv.org/html/2306.09976v3)). Resolution-adjusted power credits each true discovery with $1/\lvert C_k \rvert$ ([Mandozzi & Bühlmann 2016](https://stat.ethz.ch/Manuscripts/buhlmann/hierarchicaltesting-JASA2016.pdf); [Spector & Janson 2025](https://ar5iv.labs.arxiv.org/html/2203.17208)). It presumes the raw feature is the target. In the whole-bacterium scenario, a bacterium-collapse discovery that answers the planted question exactly earns $1/\lvert C_k \rvert^2$ of the total: about $4 \times 10^{-6}$ for a 500-gene bacterium. That makes it unfit as the primary score here.

KnockoffZoom's locus detection fits better. A causal region counts as detected if any finding lies near it, and power is the fraction of the 500 causal regions detected ([Sesia et al. 2020](https://doi.org/10.1038/s41467-020-14791-2)). The E20 analogue is planted-unit detection power. Write $S^*$ as the union of planted units $U_1, \dots, U_L$ (bacteria, genes, or single features, by scenario). Then

$$
\mathrm{Pow}_{\mathrm{unit}} = \frac{1}{L} \sum_{l=1}^{L} \mathbf{1}\left( U_l \cap \bigcup_{k \in \mathcal{R}} C_k \neq \emptyset \right)
$$

Every feature set can be scored on this one scale within a scenario. Mandozzi & Bühlmann also prefer reporting discoveries by size class to "compress to one-dimensional performance measures" ([2016](https://stat.ethz.ch/Manuscripts/buhlmann/hierarchicaltesting-JASA2016.pdf)).

## The three planned estimators measure less than they appear to

The Storey estimator applied to a BH rejection set is algebraically fixed (*derived here*). BH at level $q$ rejects at $t^* = qR/m$, so

$$
\hat{\mathrm{FDR}}_{\lambda}(t^*) = \frac{\hat\pi_0 \, m \, t^*}{R} = \hat\pi_0 \, q
$$

whatever the data. It can never exceed $q$, and it says nothing about the realized FDP beyond $\hat\pi_0$. For BY, the threshold is further divided by $H_m = \sum_{i=1}^{m} 1/i$, which is 12.1, 13.7 and 14.0 at $m = 10^5$, $5 \times 10^5$ and $7 \times 10^5$, so the estimate is about $0.007$–$0.008 \, \hat\pi_0$. Comparing this estimator with the true FDP is therefore just comparing $q$ (or $q/H_m$) with the truth, a check of BH's own guarantee under real dependence. The informative parts are elsewhere. One is $\hat\pi_0$ against the true null share of each feature set, with the $\sqrt{m}$ noise floor derived above. The other is the screen-and-clean stage, where BH runs on K columns enriched for signal, $\pi_0$ can be well below 1, and the adaptive estimate carries information. E18's Mann-Whitney p-values are asymptotic, with tie and continuity correction, and for sparse columns they are discrete in both directions (*derived here*, checked by 200,000 permutations). Take a column with 5 detections among $n = 100$, 50 of them cases. It has 1.27 times the uniform mass above $\lambda = 0.5$, which inflates $\hat\pi_0$ as Liang's discrete-p-value analysis expects ([Liang 2016](https://econpapers.repec.org/RePEc:bla:biomet:v:72:y:2016:i:2:p:639-648)). Its most extreme configuration gets an asymptotic p-value of 0.023, while that configuration's exact two-sided probability is 0.056. The normal approximation can therefore be anti-conservative in the tail.

The permutation plug-in with Mann-Whitney behaves similarly, for a different reason (*derived here*). The permutation distribution of a rank statistic depends only on the column's tie pattern. Multiplying non-zero values by $c$ leaves the zeros in place, so a planted column has the same permutation null as an untouched column with the same number of zeros. The Xie / Jiao–Zhang contamination bias therefore vanishes for rank tests, apart from the sum running over $m$ instead of $m_0$ columns. At the BH threshold, the average permuted count is $\sum_k P_{\mathrm{perm}}(p_k \le t^*) = \kappa m t^*$, where $\kappa$ is the average tail-calibration ratio of the asymptotic p-values at $t^*$. The plug-in is then about $\kappa q$. **It is a tail-calibration check of the asymptotic Mann-Whitney p-values at thresholds near $10^{-6}$, not an FDP estimate.** That check is worth having, because the tie-corrected normal approximation is least trustworthy in the far tail.

There is also a trap. Re-running the whole procedure on shuffled labels and averaging its discovery counts (the cached per-shuffle counts) does not give this estimator. Under the global null BH rejects at about $q/m$ rather than $qR/m$, so the procedure-level count underestimates $V(t^*)$ by roughly a factor of $R$. The cached counts answer the global-null question $P(R \ge 1)$, not the plug-in.

The informative permutation output is the bound: the $(1-\alpha)$ quantile of the permuted counts instead of their mean ([Hemerik & Goeman 2018](https://academic.oup.com/jrsssb/article/80/1/137/7048415); quantile construction unverified). Because BH's threshold is data-dependent, the simultaneous versions are the safe choice: envelopes, or JER calibration ([Blanchard, Neuvial & Roquain 2020](https://projecteuclid.org/euclid.aos/1594972818)).

E20 is also a **best case for every permutation method**. Its null randomness is a label permutation of real X, the same mechanism the estimators assume. E20 can expose the gap between $E[V]$ and the realized $V$ caused by dependence, but it cannot expose failures of exchangeability, such as sequencing depth confounded with disease. Wirbel's confounder implant, which uses biased resampling to tie a second label to the main one, is the literature's design for that ([Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)).

The held-out estimator has an exact expectation (*derived here*). Fix the discovery set and take expectations over the held-out rows. Applying Storey's identity to the held-out p-values of the discoveries gives

$$
E\left[ 1 - \hat\pi_1 \right] = \mathrm{FDP} + \left( 1 - \mathrm{FDP} \right) \frac{1 - F_{\mathrm{ho}}(\lambda)}{1 - \lambda}
$$

Here $F_{\mathrm{ho}}$ is the average CDF of the held-out one-sided p-values of the true discoveries. At E18's $\lambda = 1/2$, the second factor is **twice the rate at which true discoveries have a held-out effect of the wrong sign**. A simulation with 100 discoveries and FDP 0.2 reproduced the formula: 0.454 against 0.454 for a held-out mean shift of 1 SD, and 0.203 against 0.202 for 3 SD. The estimator is conservative. It equals the FDP only when every true discovery replicates in sign, and it reaches 1 when true discoveries are as weak as nulls. In E18 terms, a $\hat\pi_1$ of 0.8–0.9 bounds the discovery FDP at about 0.1–0.2 on average. E20 can split that number into false discoveries and sign flips of weak true ones.

Three details follow. First, the estimator targets the FDP of the discovery set built on the training rows, not on the full data, so in E20 it must be scored against the FDP of that same set. Second, it works at column level, so it estimates column FDP, not raw-feature FDP. Third, with a few dozen discoveries $\hat\pi_0$ is noisy, which is why E18 required at least 20 p-values ([3_test.md](../docs/stages/3_test.md)).

None of the three estimators sees the raw-feature FDP of a cluster discovery (*derived here*). Column p-values carry no information about how many members are null. A member-level statement needs the members' own p-values, and those exist because the Identity feature set tests every raw feature. A post hoc bound evaluated on the union of members of the discovered columns gives a $(1-\alpha)$ upper bound on $\mathrm{FDP}_{\mathrm{raw}}$, valid although that union was chosen from the data. All-Resolutions Inference does exactly this for brain clusters, giving a lower bound on the true discovery proportion of any cluster "including clusters chosen from the same data" ([Rosenblatt et al. 2018](https://www.pubmed.gov/30056198/)). Calibrating the bound by permutations avoids relying on PRDS ([Blanchard, Neuvial & Roquain 2020](https://projecteuclid.org/euclid.aos/1594972818)). It may well be close to vacuous for sparse planting and informative for whole bacteria (*conjecture*); E20 would show which.

Each estimator should be scored against the realized FDP replicate by replicate, not only against the average. The metrics are the bias and RMSE of $\hat{\mathrm{FDP}}_b - \mathrm{FDP}_b$, the share of conservative replicates, the correlation between $\hat{\mathrm{FDP}}_b$ and $\mathrm{FDP}_b$ across replicates (tracking), and, for bounds, coverage $P(\mathrm{FDP}_b \le \bar{\mathrm{FDP}}_b)$ together with mean width. This follows the practice of the plasmode and factor-model papers ([Gadbury et al. 2008](https://doi.org/10.1371/journal.pgen.1000098); [Fan, Han & Gu 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3983872)).

The thesis needs one more criterion, which no paper was found to use: **ranking agreement**. Does the sign of an estimated difference between two feature sets match the sign of the true difference? That is exactly how E18 used $\hat\pi_1$. Under strong dependence, the point estimates should vary little across replicates while the realized FDP varies a lot. Their tracking correlation should then be near zero even when their bias is small (*conjecture*, from Schwartzman & Lin's non-consistency result).

Replicate counts follow from Monte Carlo error. With $B$ independent replicates,

$$
\mathrm{MCSE} = \frac{\mathrm{SD}(\mathrm{FDP})}{\sqrt{B}}
$$

Under independence at $q = 0.10$, the SD of the FDP is about $\sqrt{q(1-q)/R}$: 0.095 at 10 discoveries, 0.067 at 20 and 0.042 at 50. Dependence inflates these values. An MCSE of 0.01 needs $B = 100$ at SD 0.1 and $B = 400$ at SD 0.2. Detecting a 0.01 departure from $q$ at 95% confidence needs about 385 replicates at SD 0.1. Paired comparisons need far fewer: every procedure and feature set runs on the same replicate, so much of the dependence-driven variation is shared and cancels in their differences.

Replicates within a cohort share one X, so their FDR is conditional on that cohort. The 15 cohorts are the independent units for any general claim, as in E18. Computation has one useful shortcut (*derived here*). Untouched columns do not change between replicates, and a uniformly random permutation of $y$ is simply a uniformly random label vector. One bank of random label vectors per cohort can therefore serve both as the replicate labels and as the permutation sets, so only the true columns need recomputing in each replicate.

## Recommendations for E20, in priority order

### 1. Fix the truth before running: marginal, on the supplied scale, with a fixed partition

State the estimand in `docs/stages/3_test.md`: "column $k$ is null iff the distribution of $z_k$ is the same in cases and controls, on the supplied relative-abundance scale". Keep the planned rule: a column is true iff it contains a planted member, and the raw-feature truth is $S^*$. Draw the planted features only from features that pass the prevalence filter, and use one implant direction per column. Fit the prevalence filter and every data-driven partition (signed average linkage and the signed Bernoulli-join) once, on the un-implanted X of the cohort. That keeps every column without a planted member an exact null and avoids hundreds of refits. For each true column, record the realized implant effect (the change in its AUROC under the replicate's labels) and the planted share of its mean. With those records, alternative truth rules (majority, true-discovery proportion) and effect-stratified power can be computed afterwards without rerunning anything. Mark the marginal truth as fair to all E20 pipelines, since all final claims are marginal, and as biased against conditional selectors, which E20 does not score.

### 2. Report a fixed metric set at two resolutions, never one scalar

Compute the same tuple in every replicate. On the error side, report the column FDP under the any-member rule, which is each feature set's own guarantee at $q = 0.10$, and the raw-feature FDP split into false columns and null passengers in true columns. On the power side, report **planted-unit detection power as the primary cross-set score within a scenario**, raw-feature coverage power always next to the raw-feature FDP, and column power compared only within a feature set. Add resolution (the median number of members per discovered column and the total number of raw features implicated), the share of replicates with no discoveries, and $P(\mathrm{FDP} > q)$, because FDR control does not bound the realized FDP under dependence. Report resolution-adjusted power only as a secondary score, with the whole-bacterium caveat above. Use the mean of per-replicate ratios and say so.

### 3. Treat scenarios as strata, calibrate effects by AUROC, and add a prevalence arm

Each scenario favours the feature set that matches its planted unit: whole bacteria favour Bacteria collapse, a gene across bacteria favours Gene collapse, and sparse features favour Identity. This is the generator–method match warned about in the literature ([Weiss et al. 2017](https://doi.org/10.1186/s40168-017-0237-y); [Wirbel et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519/)). Report each scenario separately, and phrase the conclusion as robustness across scenarios, not as a pooled average.

Choose the grid of $c$ so that the realized AUROC deviations of the true columns span the held-out deviations of real Top-K columns measured in E19. Stratify the planted raw features by prevalence, because the deviation is capped at $\pi^2/2$. Add one prevalence arm: set the planted unit to zero in a random share of case samples, using the same samples for all genes of a planted bacterium. This keeps untouched features exact nulls. It is not Wirbel's swap, but it serves the same purpose, and it tests whether the ranking of feature sets survives a change of mechanism.

### 4. Compare the estimators by what they actually estimate, and add two bounds

There are four estimators to evaluate, plus a set to leave out.

**Held-out $1-\hat\pi_1$, the primary estimator.** Reproduce E18's protocol: discoveries on the outer training rows, one-sided held-out p-values on the test rows, $\lambda = 0.5$, and at least 20 pooled p-values. Score it against the pooled column FDP of the same training-row discovery sets. Decompose its error with the identity above into the FDP and the sign-flip rate of true discoveries. Judge it mainly by ranking agreement of feature-set differences, because that is how E18 used it.

**Permutation plug-in.** Compute it at the observed BH threshold from pooled per-column p-values, not from procedure-level shuffle counts. Report it as the tail-calibration factor $\kappa$.

**A permutation-calibrated simultaneous bound on the column FDP.** Use either the confSAM-type bound or the JER bound with the Simes template. Score it by coverage, which should be at least $1-\alpha$, and by mean width.

**Storey.** Report $\hat\pi_0$ against the true null share of each feature set. Report the adaptive FDR estimate only on the screen-and-clean stage.

**The same permutation-calibrated bound, applied to the raw-feature p-values of the union of discovered columns.** This is the only no-truth handle on the raw-feature FDP of cluster pipelines.

Leave out knockoffs, mirror statistics, principal factor approximation and Efron's empirical null. Their symmetry or Gaussian assumptions fail on zero-inflated, tied columns, and model-X knockoffs for $10^5$ non-Gaussian features are themselves out of reach.

### 5. Run the global null first, then a dependence ablation

Set $c = 1$, Wirbel's internal negative control. Under the global null, FDR equals $P(R \ge 1)$, so check this against 0.10 per method and cohort. The cached per-shuffle discovery counts already answer it (open question 2 of the research log). It is the cheapest test of whether BH and BY hold their level under the real dependence and the asymptotic tie-corrected p-values.

Then run one ablation in the spirit of Li et al. Draw each null column's p-value from a different random label vector, which keeps every margin and removes all dependence ([Li et al. 2022](https://doi.org/10.1186/s13059-022-02648-4)). The ratio of the FDP SD in the real design to the FDP SD in the ablation, and the change in estimator tracking, directly measure how much the dependence in this data matters. That is the thesis's central premise.

### 6. Size replicates from a pilot and keep everything paired

Pilot 50 replicates on two cohorts, one small and one large (for example JoS_2022 and WallenZD_2022, as in E18), at the middle effect size of each scenario. From the pilot, estimate the SD of the FDP and the SD of paired differences between feature sets, and set $B = (\mathrm{SD}/0.01)^2$ for an MCSE of 0.01. Expect 100–400. Within a replicate, share $y$, $S^*$, the implant, the split and the permutation bank across all feature sets and procedures. Report MCSEs.

Use one shared label bank per cohort with a few hundred vectors. With it, null columns are computed once, and only the true columns are recomputed per replicate. Time this before the full grid. Make cross-cohort claims with the cohort as the unit, using the paired sign-flip test of E18.

### 7. Defer the realism extensions until the core is read

Three extensions can wait until the results above are in. A renormalised implant would add closure realism, at the price of an ambiguous relative-scale truth. A confounder implant that ties sequencing depth or study site to the label is the only way to test exchangeability, the one assumption E20 makes true by construction. A conditional truth table is needed only if conditional selectors are ever scored on their own claims.

## Conclusion

This research reframes what E20 can show. The point estimators that sound like FDR estimators, Storey and the permutation plug-in, reduce for BH sets to $\hat\pi_0 q$ and $\kappa q$. Their comparison with the truth is really a test of BH's calibration and of the asymptotic p-values' far tails. The quantities that can actually track a single dataset's FDP are of a different kind: permutation-calibrated simultaneous bounds, held-out replication (whose bias E20 can now split into false discoveries and sign flips), and member-level bounds for cluster discoveries. The weightiest design choices are not the list of estimators. They are the unit of truth (column, planted unit or raw feature) and the effect mechanism. A multiplicative implant that cannot move a 20%-prevalence gene's AUROC by more than 0.02 will rank feature sets by prevalence as much as by statistical merit unless a prevalence arm and per-scenario reporting are part of the design.

Two gaps make E20 more than a validation step. No paper was found that benchmarks FDP estimators or bounds on zero-inflated data at $10^5$ or more features, and none that discusses the conditional non-nullness that implantation creates. Because E20 is a best case for exchangeability and an exact case for marginal truth, a failure there is decisive evidence against an estimator, while a success is necessary but not sufficient for trusting it on real cohorts.
