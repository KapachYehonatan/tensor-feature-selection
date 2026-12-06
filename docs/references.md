# References

Related work, and how each paper relates to the thesis. Add every literature search here.

Status of the entries below: collected on 2026-11-26 from memory and search abstracts, not
from the full papers. Check details (journal, year, exact claims) before citing them.

## λ and dependence statistics
λ = (n − 1) × the mean ρ² over pairs of cluster features (`evaluation/clustering.py`).

- **Schott (2005).** Testing for complete independence in high dimensions. *Biometrika* 92(4),
  951–956. Centred sum of squared correlations, with null mean $1/(n-1)$ per pair. λ − 1 is
  his statistic per pair, times n − 1.
- **Leung & Drton (2018).** Testing independence in high dimensions with sums of rank
  correlations. *Ann. Statist.* 46(1), 280–307. The rank (Spearman, Kendall) version, and the
  closest match to λ.
- **John (1971).** Some optimal multivariate tests. *Biometrika* 58(1), 123–127. The sphericity
  statistic: on the correlation matrix it equals (m − 1) × the mean ρ². High-dimensional
  version: **Ledoit & Wolf (2002)**, *Ann. Statist.* 30(4), 1081–1102.
- **Nyholt (2004).** A simple correction for multiple testing for SNPs in linkage disequilibrium
  with each other. *Am. J. Hum. Genet.* 74(4), 765–769. $M_{\mathrm{eff}}$ from the variance of the
  correlation eigenvalues, which is (m − 1) × the mean ρ². See also Cheverud (2001) and Li & Ji (2005).
- **Bretherton et al. (1999).** The effective number of spatial degrees of freedom of a
  time-varying field. *J. Climate* 12(7), 1990–2009. The participation ratio, which links to λ.
- **Devlin & Roeder (1999).** Genomic control for association studies. *Biometrics* 55(4),
  997–1004. Origin of the name "inflation factor". Theirs is median-based and ours is mean-based.
- **Peng, Long & Ding (2005).** mRMR feature selection. *IEEE TPAMI* 27(8), 1226–1238. Its
  redundancy term is mean MI ≈ mean ρ²/2 for weak Gaussian dependence: λ is roughly mRMR
  redundancy calibrated to chance.

Reading (derived here): using λ to score partitions and aggregations appears to be new. The
statistic itself is classical.

## Clustering features to reduce dependence
- **Bühlmann, Rütimann, van de Geer & Zhang (2013).** Correlated variables in regression:
  clustering and sparse estimation. *J. Stat. Plan. Inference* 143(11), 1835–1858. Hierarchical
  clustering by correlation, then a lasso on cluster representatives. The discussion notes that
  averaging cancels features with opposite signs.
- **Mandozzi & Bühlmann (2016).** Hierarchical testing in the high-dimensional setting with
  correlated variables. *JASA* 111(513), 331–343. Top-down testing on a correlation tree
  (builds on Meinshausen 2008, *Biometrika* 95(2)). One way to choose the cluster resolution.
- **Park, Hastie & Tibshirani (2007).** Averaged gene expressions for regression.
  *Biostatistics* 8(2), 212–227. Cluster averages ("supergenes"), our mean aggregation.
- **Reid & Tibshirani (2016).** Sparse regression and marginal testing using cluster
  prototypes. *Biostatistics* 17(2), 364–376. The prototype is chosen using y, which breaks
  our rule that stage 1 never uses y.
- **Dai & Barber (2016).** Group knockoffs, *ICML*. **Chu et al. (2023)**, second-order group
  knockoffs, arXiv:2310.15069. Groups with low correlation between them (often single linkage
  at |ρ| ≈ 0.7), then FDR control per group.
- **Sesia et al. (2020).** Multi-resolution localization of causal variants across the genome.
  *Nat. Commun.* 11, 1093 (KnockoffZoom). A tree constrained by adjacency, tested at several cut
  levels. Groups are fixed without y.
- **Ambroise et al. (2019).** Adjacency-constrained hierarchical clustering of a band
  similarity matrix. *Algorithms Mol. Biol.* 14, 22 (adjclust). Constrained Ward in
  quasi-linear time.
- **Thirion et al. (2014).** Which fMRI clustering gives good brain parcellations? *Front.
  Neurosci.* 8, 167. Spatially constrained Ward was the most accurate and reproducible.
- **Chevalier et al. (2018, 2021).** Ensemble of clustered desparsified lasso (MICCAI 2018);
  spatially relaxed inference (arXiv:2106.02590). Ensembles over many clusterings, with δ-FWER control.
- **Chavent et al. (2012).** ClustOfVar: an R package for the clustering of variables. *J.
  Stat. Softw.* 50(13). Homogeneity is the sum of ρ² with the cluster's PC1. This is the basis of
  "PC1 ρ² - bacteria" and a precedent for our fidelity.
- **Ward (1963).** Hierarchical grouping to optimize an objective function. *JASA* 58(301),
  236–244. The basis of "Ward ρ² - bacteria".
- **Nielsen et al. (2014).** Identification and assembly of genomes and genetic elements in
  complex metagenomic samples without using reference genomes. *Nat. Biotechnol.* 32, 822–828.
  Canopy clustering of co-abundant genes into metagenomic species. The closest family to our joins.
- **Plaza Oñate et al. (2019).** MSPminer. *Bioinformatics* 35(9), 1544–1552. Pan-genomes
  from co-abundance, separating core from accessory genes.
- **Huang et al. (2021).** treeclimbR. *Genome Biol.* 22, 157. Picks the level of a tree
  from the data.
- **Bichat et al. (2020).** Phylogeny in microbiome differential abundance has no effect on
  power or FDR. *Front. Microbiol.* 11, 649. A warning for our taxonomy collapses.

## Functional coherence of clusters (GO)
Search on 2026-12-01 (web, abstracts and package docs): an established metric for how functionally coherent
gene clusters are, to replace the hand-made GO lift of stage 1.

- **Pesquita et al. (2008).** Metrics for GO based protein semantic similarity: a systematic evaluation.
  *BMC Bioinformatics* 9(Suppl 5), S4. doi:10.1186/1471-2105-9-S5-S4. simGIC (the information-content
  weighted Jaccard of two genes' GO term sets, with terms propagated to their ancestors) performed best
  overall, ahead of Resnik with best-match average. Candidate gene-pair similarity for GO lift.
- **Datta & Datta (2006).** Methods for evaluating clustering algorithms for gene expression data using a
  reference set of functional classes. *BMC Bioinformatics* 7, 397. The biological homogeneity index (BHI),
  implemented in the R package clValid (Brock et al., *J. Stat. Softw.*, 2008): within-cluster agreement of
  functional classes, averaged over clusters, in [0, 1]. The established cluster-validation index closest to
  GO lift; it averages over clusters, the weighting that the 2026-12-01 audit found misleading here.
- **Gene set coherence from pairwise similarity, against random sets.** Several papers score a gene set by
  the GO similarity of its gene pairs and compare it with random sets (e.g. PMC2680416, PMC2588600); the
  search found no single agreed benchmark that fixes the aggregation and the random baseline.

## Redundancy of a selected feature set
Search on 2026-12-01 (web): an established metric for how redundant a chosen feature set is, per feature (how
far each chosen feature is from a copy of another), for the Top-K and the discoveries.

- **Zhao, Wang & Li (2010).** Efficient spectral feature selection with minimum redundancy. *AAAI 2010*.
  The redundancy rate RED: the mean correlation over the pairs of the selected set (later papers mostly use
  the absolute correlation; e.g. Yamada et al., arXiv:1202.0515). The standard set-redundancy metric, but a
  mean over all pairs: a few near-duplicates are diluted by the many unrelated pairs. Not adopted.
- **Peng, Long & Ding (2005).** mRMR. *IEEE TPAMI* 27(8), 1226–1238. Redundancy as the mean mutual
  information over pairs: the same pairwise mean, as a selection criterion rather than an evaluation metric.
- **Maximum and mean absolute correlation side by side** (e.g. arXiv:2310.20524) are reported as separate
  indices of a selected set. The search found no established name for the per-feature maximum averaged over
  the set, which we use as the nearest-neighbour redundancy (NNR; defined here).

## Reliability of averages (the E14 representation gain)
- **Spearman (1910); Brown (1910).** *Br. J. Psychol.* 3, 271–295 and 296–322. The Spearman–Brown formula: the mean
  of m items with inter-item correlation ρ has reliability mρ / (1 + (m − 1)ρ). Under a one-factor model the E14
  relative gain of the mean equals this reliability divided by ρ, minus 1 (derived 2026-12-06).
- **Binormal ROC model** (e.g. Hanley & McNeil 1982, *Radiology* 143, 29–36): for two normal classes with unit
  variance and standardized shift d, AUROC = Φ(d / √2), so (AUROC − 1/2)² ≈ d² / (4π) for small d.

## Feature–outcome dependence measures (literature search 2026-12-06, for E15)
Collected from search abstracts; check details before citing.
- **Bommert et al. (2020).** Benchmark for filter methods for feature selection in high-dimensional classification
  data. *Comput. Stat. Data Anal.* 143, 106839. 22 filters on 16 data sets; the filters fall into three groups that
  rank features alike; no group always wins. Precedent for checking which of our measures rank alike.
- **Brown, Pocock, Zhao & Luján (2012).** Conditional likelihood maximisation: a unifying framework for information
  theoretic feature selection. *JMLR* 13, 27–66. mRMR, JMI, CMIM and others are low-order approximations of the
  conditional likelihood; JMI gives the best trade-off on small samples.
- **Chatterjee (2021).** A new coefficient of correlation. *JASA* 116, 2009–2022. Rank-based ξ, 0 iff independent,
  1 iff functional dependence; asymmetric; O(n log n).
- **Azadkia & Chatterjee (2021).** A simple measure of conditional dependence. *Ann. Statist.* 49(6). Model-free
  conditional dependence coefficient (a nonlinear partial R²) and FOCI, forward selection that stops by itself.
- **Shah & Peters (2020).** The hardness of conditional independence testing and the generalised covariance measure.
  *Ann. Statist.* 48(3), 1514–1538. No conditional independence test has power against all alternatives; GCM tests
  the covariance of two regression residuals.
- **Candès, Fan, Janson & Lv (2018).** Panning for gold: model-X knockoffs. *JRSS-B* 80, 551–577. Knockoffs and the
  conditional randomization test (CRT); fast variants: distilled CRT (Liu et al.), holdout randomization test
  (Tansey et al. 2022).
- **Williamson, Gilbert, Simon & Carone (2023).** A general framework for inference on algorithm-agnostic variable
  importance. *JASA* 118(543). Importance as a drop in oracle predictiveness (LOCO-type), with inference.
- **Covert, Lundberg & Lee (2020).** SAGE: Shapley values of predictive power. *NeurIPS*. **Strobl et al. (2008)**,
  **Debeer & Strobl (2020)**: conditional permutation importance for correlated predictors.
- **Urbanowicz et al. (2018).** Relief-based feature selection: introduction and review. *J. Biomed. Inform.* 85,
  189–203. Nearest-neighbour feature weights that detect interactions without testing pairs.
- **Taylor & Pollard (2009)**, *Stat. Appl. Genet. Mol. Biol.* 8(1); **Lachenbruch (2001, 2002)**: two-part tests
  for zero-inflated data (zero proportion and positive values).
- **Smyth (2004).** limma moderated t: variances shrunk across features (empirical Bayes).
- **Meinshausen & Bühlmann (2010).** Stability selection. *JRSS-B* 72, 417–473. Selection frequencies over subsamples.
- **van de Geer, Bühlmann, Ritov & Dezeure (2014).** Desparsified lasso. *Ann. Statist.* 42(3), 1166–1202;
  extended to logistic regression.
- **Dependence coefficients compared:** distance correlation and HSIC are more powerful for monotone dependence,
  MIC for some non-monotone forms (empirical study, arXiv 1505.02214); HSIC maximisation can miss features
  (arXiv 2406.06903).
- **Nearing et al. (2022).** *Nat. Commun.* 13, 342. 14 microbiome differential-abundance methods disagree strongly
  on 38 data sets; ALDEx2 and ANCOM-II most consistent.

## Distinct estimands for the E15 enrichment (literature search 2026-12-06)
Collected from search abstracts; check details before citing.
- **Williams & Beer (2010).** Partial information decomposition (I_min redundancy; synergy, unique, redundant atoms).
  **Wollstadt, Schmitt & Wibral** (arXiv 2105.04187): PID-based definitions of relevance and redundancy in feature
  selection. **Westphal, Hailes & Musolesi** (arXiv 2405.19212): feature-wise synergy and redundancy; interaction
  information cannot separate the two. Our synergy metric uses I_min.
- **Fisher, Rudin & Dominici (2019).** All models are wrong, but many are useful. *JMLR* 20(177). Model reliance and
  model class reliance (permutation importance across well-performing models). Considered, not used.
- **Zaneveld, McMinds & Vega Thurber (2017).** Stress and stability: the Anna Karenina principle. *Nat. Microbiol.* 2,
  17121. Dysbiosis shows as dispersion rather than location effects; motivates the dispersion metric.
- **Fan, Ke, Sun & Zhou (2019).** FarmTest: factor-adjusted robust multiple testing. *JASA* 114(528). Removing
  common factors before testing; motivates the factor-adjusted association metric.
- **Feature-selection evaluation beyond accuracy:** reviews of MI-based criteria (arXiv 1509.07577) and
  complementarity / redundancy (arXiv 1502.00231); stability is the main non-accuracy criterion.
