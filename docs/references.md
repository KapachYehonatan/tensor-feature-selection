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

## Comparing prediction across methods and data sets (literature search 2026-12-07)
Collected from search abstracts; details marked "from memory" were not confirmed by the search.
- **Demšar (2006).** Statistical comparisons of classifiers over multiple data sets. *JMLR* 7, 1–30. Data sets are the
  units: Wilcoxon signed-rank for two methods, Friedman with post-hoc tests (Nemenyi, from memory) and critical
  difference diagrams for several. **García & Herrera (2008)**, *JMLR* 9: all pairwise comparisons.
- **Benavoli, Corani, Demšar & Zaffalon (2017).** Time for a change: comparing multiple classifiers through Bayesian
  analysis. *JMLR* 18(77). Bayesian signed-rank test and a hierarchical correlated t-test on the fold-level results
  of repeated CV over many data sets, with a region of practical equivalence (ROPE). **Corani et al.** (arXiv
  1609.08905): the hierarchical model, more conservative than the signed-rank test.
- **Nadeau & Bengio (2003).** Corrected resampled t-test: the variance of CV differences is inflated by
  (1/R + n_test/n_train) because training sets overlap; the plain t-test is anti-conservative (Dietterich 1998).
- **Varma & Simon (2006).** Bias in error estimation when using CV for model selection. *BMC Bioinformatics* 7, 91.
  Tuning inside the same CV loop is biased; nested CV is close to an independent test set.
- **Cawley & Talbot (2010).** On over-fitting in model selection and subsequent selection bias. *JMLR* 11, 2079–2107.
  The variance of the selection criterion lets tuning overfit, with effects as large as the differences between
  methods.
- **Airola et al. (2011).** CV estimation of AUROC. *Comput. Stat. Data Anal.* 55(4), 1828–1844. Many CV schemes are
  biased or highly variable for AUROC on small samples; leave-pair-out CV is nearly unbiased with low variance.
  Pooling fold predictions before computing AUROC can be biased (a related small-sample source).
- **Bouthillier et al. (2021).** Accounting for variance in machine learning benchmarks. *MLSys*. Data splits,
  seeds and hyperparameter choices all move benchmark results; randomize them and repeat.
- **Boulesteix and co-authors** (Weber et al. 2019; Couronné, Probst & Boulesteix 2018; Nießl et al. 2022): neutral
  benchmark design; many data sets with few methods; pre-specification against over-optimism.
- **Microbiome prediction benchmarks.** **Pasolli et al. (2016)**, *PLoS Comput. Biol.* 12(7): MetAML, within-study
  CV on 8 metagenomic cohorts plus cross-study transfer (models transferred between studies are less accurate).
  **Wirbel et al. (2021)**, *Genome Biol.* 22, 93: SIAMCAT, feature selection inside training folds, cross-study
  transfer loses accuracy and disease specificity. **Thomas et al. (2019)**, *Nat. Med.* 25: CRC models trained on
  several cohorts tested on held-out cohorts (mean AUC 0.84; leave-one-dataset-out, from memory).
  **Topçuoğlu et al. (2020)**, *mBio* 11(3): seven models, repeated 80/20 splits with hyperparameters tuned by inner
  CV on the training part (100 splits, from memory).
- **Model and tuning details of the benchmarks (read 2026-12-07 from full texts or code):**
  - Pasolli 2016: SVM (C, γ on 2^k grids by 5-fold stratified inner CV, accuracy), Lasso and ENet (inner 5-fold CV),
    random forest fixed (500 trees, √p features, "no significant variations" when tuned). Outer: 10-fold CV repeated
    20 times, the same folds for all classifiers; paired per-fold AUC differences, t-test with 9 df.
  - Duvallet 2017: random forest, 1000 trees, other defaults, no tuning ("no significant effect of various Random
    Forest parameters"); stratified 5-fold CV, no repeats; the same classifier for all 28 data sets; AUC > 0.7 as
    "classifiable"; no test across data sets.
  - Topçuoğlu 2020: seven models, hyperparameters by grid search with repeated stratified 5-fold CV on the training
    part (AUROC); outer 100 random stratified 80/20 splits; median and IQR, empirical paired p-values over splits;
    test AUROC varied by 0.23 across splits within a model.
  - Bommert 2020 (code): learner chosen among ridge logistic (glmnet, alpha 0), kNN and SVM, plus the filter's
    proportion of features, by random search (100 configurations) with stratified 10-fold inner CV; outer stratified
    10-fold CV (nested); misclassification rate; each filter compared at its best tuned configuration per data set.
  - Wirbel 2021: about 7,000 pipeline configurations per task (normalization, filtering, feature selection, LASSO /
    ENet / random forest); the best CV AUROC per task is compared across algorithms by paired Wilcoxon (best over the
    grid, not nested).
  - Wirbel 2019 (Results verbatim; Methods from a summary, unverified): LASSO logistic regression, lambda by internal
    CV, 10 × 10-fold CV within studies, study-to-study transfer and leave-one-study-out.
  - Couronné, Probst & Boulesteix 2018, *BMC Bioinformatics* 19, 270: random forest with defaults against logistic
    regression on 243 data sets, tuning excluded on purpose to keep the comparison neutral.

## Aggregating a cluster with mixed-sign correlations (literature search 2026-12-07)
- **WGCNA (Langfelder & Horvath 2008, *BMC Bioinformatics* 9, 559; PMC2727539).** Module eigengene = first principal
  component of the standardized members; in an unsigned network a module can hold members anticorrelated with the
  eigengene, so the authors recommend signed (or signed hybrid) networks, where modules share one direction.
  csuWGCNA (bioRxiv 288225) combines both to keep negative relations.
- **ClustOfVar (Chavent et al. 2012)**: the cluster's synthetic variable is its first principal component; membership
  by squared correlation, so signs are absorbed by the loadings.
- **Bühlmann et al. (2013)** with the discussion by **Shah & Samworth**: the cluster-representative lasso (mean of the
  cluster) wins in simulations but can fail when members of a cluster cancel each other out.
- **Hastie et al. (2000), gene shaving**: clusters summarized by their column average ("super gene"). The sign flip
  of anticorrelated members often attributed to it was not confirmed by this search.
- **Greenacre and co-authors** (amalgamations against isometric log-ratio balances, 2020–2021): for compositional
  data, summing parts (amalgamation) is the interpretable aggregation; balances of geometric means are dominated by
  small parts.

## Larger public cohorts (data search 2026-12-07)
Goal: shotgun case-control cohorts with n ≥ ~300 and ≥ ~100 in the smaller class, with species-stratified HUMAnN gene
families or raw reads. Counts come from the local metadata or the ENA portal API; access terms marked "not verified"
were not confirmed.
- **Searched:** the local cMD sample metadata (93 studies, 22,588 samples), the ASAP-MAC metadata and the local
  `metagenomics_mac` parquet (2,833 sample UUIDs), the ENA portal API (runs, bytes), ExperimentHub file sizes, and web
  searches (GMrepo, CRC, IBD, T2D, cardiometabolic, autism, PD).
- **cMD adds nothing new at this size.** Case-control pairs with ≥ 60 per class are ours plus MetaCardis_2020_a subsets
  (IGT 275, CAD 269, HF 95 against 642 study controls) and YachidaS_2019 adenoma (67). The large cMD studies without
  cases: LifeLinesDeep_2016 (1,135), AsnicarF_2021 (1,098), ZeeviD_2015 (900), SchirmerM_2016 (471); VilaAV_2018 has
  355 IBD and no controls.
- **WallenZD_2022** (Wallen et al. 2022, *Nat Commun* 13, 6958): PD 490 / control 234, one sample per participant,
  USA; SRA PRJNA834801 (725 runs, 2.6 TB). All 725 samples are in the local ASAP-MAC parquet (same table and units as
  JoS_2022).
- **MetaCardis_2020_a, second contrast:** ischaemic heart disease (CAD, CAD;T2D, HF;CAD, HF;CAD;T2D) 363 against
  metabolic syndrome (MS) 364; 122 of the 363 have no T2D. No sample is shared with our T2D-vs-healthy cohort, but the
  study, sites and lab are the same. ENA holds 1,985 MetaCardis samples (PRJEB37249 888, PRJEB38742 1,019, PRJEB41311
  63, PRJEB46098 15), close to cMD's 1,831: no larger public version.
- **VilaAV_2018 + LifeLinesDeep_2016** (Vich Vila et al. 2018, *Sci Transl Med*, PMID 30567928, used LifeLines-DEEP
  as controls): IBD 355 against 1,135; both Dutch, HiSeq and Qiagen in cMD, but median reads 21 M against 34 M. cMD
  gene-family files: 1.26 GB + 4.88 GB.
- **Su et al. 2024** (*Nat Microbiol* 9, 2344–2355), autism, Hong Kong: 1,627 participants aged 1–13 from five
  cohorts; SRA PRJNA943687 has 2,089 runs (7.25 TB, median 23 M reads) and no diagnosis in the BioSamples. The
  ASD/neurotypical split was not verified (article page gated).
- **Akiyama et al. 2024** (*Nat Commun* 15, 10291), Japanese 4D cohort: UC 111 + CD 31 against 540 controls; data
  access not verified.
- **IBD family cohort** (2026, *Biomarker Research*; PRJNA1171764, 242 runs, and PRJNA1146994, 497 runs from a separate
  diet study): CD 68 + UC 77 against 497 unrelated controls; raw reads only, 2.15 TB.
- **Wu et al. 2020** (*Cell Metab* 32, 379–390), Swedish prediabetes/T2D, discovery n = 1,011: controlled access
  (NGDC HRA000020, EGA EGAS00001004480).
- **Too small or not public:** ONCOBIOME CRC cohorts (Piccinno et al. 2025, *Nat Med* 31, 2416–2429; PRJEB72523–72526:
  163 trial patients, 203, 124 and 101 runs); Thingholm et al. 2019 (shotgun for 201 of 1,280); Talmor-Barkan et al.
  2022 (ACS metagenomes not public, only the controls, PRJEB11532); iMSMS (Zhou et al. 2022, *Cell*: 576 MS /
  household-control pairs, shallow shotgun, raw location not verified); Mei et al. 2024 (*Nat Med*, T2D, 8,117
  metagenomes from 10 cohorts; access to the new cohorts not verified).
- **GMrepo v3** (*Nucleic Acids Res* 54, D734): 890 projects, 31,917 metagenomic runs, 302 phenotypes; taxonomic
  profiles only (from memory), so it serves as an index to raw reads. Its API returned server errors on 2026-12-07.
- **Large population cohorts with disease labels** (FINRISK 2002, Dutch Microbiome Project, SCAPIS, HCHS/SOL):
  controlled access, from memory, not verified.
- **Revision (same day, user):** raw-read cohorts are dropped and n ≈ 200 is enough, which leaves cMD and ASAP-MAC.
  - cMD at n ≥ 150 adds only the MetaCardis and VilaAV_2018 + LifeLinesDeep_2016 options above; VatanenT_2016
    (infants, repeated samples), XieH_2016 (twins, 49 migraine) and LiJ_2014 (10 controls) do not qualify.
  - ASAP-MAC (local metadata is the newest commit, 2026-10-04; the Hugging Face data are unchanged since 2026-01-06):
    BoktorJC_2023 has PD 95 against 90 population controls; its 59 household controls are paired with cases, and its
    58 "Study Control" rows have donor group BLANK and no age or read count (likely blanks). NishiwakiH_2024 (94/73)
    is just below 200. Correction: the MazmanianS_* datasets and SampsonTR_2025 are mouse studies (host *Mus
    musculus*), not human cohorts.
  - 400 sample UUIDs in the local MAC parquet have no metadata, so their study is unknown.
- **Second revision (same day, user): n ≈ 150.**
  - Human ASAP-MAC cohorts at n ≥ 130: WallenZD_2022, BoktorJC_2023, NishiwakiH_2024 (Japan), JoS_2022 (ours),
    DuruIC_2024 (Finland, 68/66). No household or spouse field in the Nishiwaki or Duru metadata.
  - cMD at n ≥ 120 adds no new disease cohort (YuJ_2015, CRC 74/54, is the next largest). Obesity from BMI (≥ 30
    against < 25, adults, one sample per participant) gives large single studies: AsnicarF_2021 160/581, ZeeviD_2015
    192/390, LifeLinesDeep_2016 136/602, LeChatelierE_2013 169/95 (Danish MetaHIT, may overlap NielsenHB_2014).
  - **Hanley & McNeil (1982).** The meaning and use of the area under a ROC curve. *Radiology* 143, 29–36. Standard
    error of the AUROC from the two class sizes; at AUROC 0.75 it matched a simulation for 82/74 (0.0387 against
    0.0388). Used here to size per-cohort noise: about 0.04 at n ≈ 150 against 0.02 at n ≈ 700.

## Selectors, L1 paths and multiplicity for E18 (citations checked 2026-12-08)
Bibliographic details checked against the publisher or arXiv records; the claims used here are standard results,
not re-read from the full texts.
- **Fan & Fan (2008).** High-dimensional classification using features annealed independence rules. *Ann. Statist.*
  36(6), 2605–2637. FAIR keeps the features with the largest two-sample t-statistics, then fits an independence
  classifier. Our pooled-t ordering is its screening step, followed by the L2 logistic instead.
- **Peng, Long & Ding (2005).** (listed above.) E18 uses their max-relevance min-redundancy greedy form with the mean
  redundancy, and the max form as a variant, both on Spearman correlations instead of mutual information.
- **Tibshirani, Bien, Friedman, Hastie, Simon, Taylor & Tibshirani (2012).** Strong rules for discarding predictors
  in lasso-type problems. *JRSS-B* 74(2), 245–266. The sequential strong rule can discard an active predictor, so it
  is combined with a KKT check; the paper covers penalized logistic regression. Its glmnet strategy solves on the
  ever-active set and adds KKT violators until none remain; the E18 L1 path uses that working set (the strong set
  was too large for liblinear to converge on). Checked 2026-12-08 (web search, arXiv 1011.2234).
- **Minoux (1978).** Accelerated greedy algorithms for maximizing submodular set functions. In *Optimization
  Techniques*, Lecture Notes in Control and Information Sciences 7, Springer (doi:10.1007/BFb0121195). Lazy greedy:
  when a candidate's marginal score can only fall as the selection grows, a stale score is an upper bound, so only
  the candidates with the highest bounds are re-evaluated (later CELF, Leskovec et al. 2007). E18's max-redundancy
  mRMR has this property and uses it; the mean form does not. Checked 2026-12-08 (web search; pages not verified).
- **Rosset, Zhu & Hastie (2004).** Boosting as a regularized path to a maximum margin classifier. *JMLR* 5,
  941–973. L1-regularized paths of convex losses. Cited, with Tibshirani (2013), for the bound of at most n non-zero
  coefficients at one penalty.
- **Tibshirani (2013).** The lasso problem and uniqueness. *Electron. J. Statist.* 7, 1456–1490. A lasso solution
  with at most min(n, p) non-zeros exists, and it is unique when the predictors are continuous (in general position).
- **Westfall & Young (1993).** *Resampling-Based Multiple Testing: Examples and Methods for p-Value Adjustment.*
  Wiley. The step-down max-T procedure: it estimates the dependence between the test statistics by resampling and is
  never less powerful than Holm. Strong FWER control rests on their subset pivotality condition. Used for the E18
  decision family, with joint sign flips of whole cohorts.
- **Fisher (1935), Pitman (1937).** Fisher, *The Design of Experiments*, Oliver & Boyd; Pitman, Significance tests
  which may be applied to samples from any populations, *Suppl. JRSS* 4(1), 119–130. The paired permutation
  (sign-flip) test of the mean difference: exact under symmetry of the differences around 0, with no normality
  assumption. The decision test since 2026-12-10, replacing the Wilcoxon signed-rank so that the size of the
  differences counts, not only their ranks. Cited from memory (not re-checked).
- **Storey (2002).** A direct approach to false discovery rates. *JRSS-B* 64(3), 479–498. The estimate
  $\hat\pi_0 = \#\{p > \lambda\} / ((1 - \lambda) m)$ is conservative (biased upward). E18 uses $1 - \hat\pi_0$ on
  held-out p-values as a lower bound on the share of discoveries that replicate.
- **Nica et al. (2011).** The architecture of gene regulatory variation across multiple human tissues: the MuTHER
  study. *PLoS Genet.* 7(2), e1002003. The "π1 replication" statistic of eQTL genetics: associations discovered in one
  co-twin set, $\hat\pi_1 = 1 - \hat\pi_0$ (Storey) of their p-values in the reciprocal set; argued to be less hit by
  the winner's curse than counting significant overlaps. Later used by GTEx for cross-tissue sharing. Closest
  precedent of E18's held-out $\hat\pi_1$, which differs in using repeated outer folds and pooling them. Checked
  2026-12-10 (web search; article number and the paper's estimator settings not verified).
- **Wasserman & Roeder (2009).** High-dimensional variable selection. *Ann. Statist.* 37(5A), 2178–2201. Screen and
  clean: select on one part of the sample, test the selected variables on the other, so the p-values are valid
  given the selection. Multi-split extension: Meinshausen, Meier & Bühlmann (2009), *JASA* 104, 1671–1681. The
  sample-splitting basis of E18's held-out p-values. Checked 2026-12-10 (web search).

## Held-out marginal and conditional metrics for E19 (literature search 2026-12-13)
Three web searches (MX(2), decorrelated score, group knockoffs); the rest from memory, marked.
- **Katsevich & Ramdas (2022).** On the power of conditional independence testing under model-X. *Electron. J.
  Statist.* 16(2), 6348–6394 (arXiv 2005.05506). The MX(2) assumption: only the conditional mean and variance of
  $X_j$ given the other variables are known, not the whole conditional law; the MX(2) F-test is valid under it
  without resampling. Closest precedent of the conditional correlation considered for E19 (only a conditional-mean
  model of $z_k$: OLS on its nearest selected columns, fitted without labels; no model of $y$). Considered for a
  conditional metric, not used (user, 2026-12-13). Checked 2026-12-13 (web search; the test statistic not re-read).
- **Ning & Liu (2017).** A general theory of hypothesis tests and confidence regions for sparse high dimensional
  models. *Ann. Statist.* 45(1), 158–195. The decorrelated score: project the other covariates out of the tested one
  before scoring. Same projection idea as the conditional correlation. Considered for a conditional metric, not used
  (user, 2026-12-13). Checked 2026-12-13 (web search).
- **Dai & Barber (2016).** The knockoff filter for FDR control in group-sparse and multitask regression. *ICML*
  (arXiv 1602.03574). Group knockoffs: correlated features are grouped and swapped as a whole, since single-feature
  knockoffs lose power when a non-null feature is strongly correlated with a null one. **Spector & Janson (2022)**
  (arXiv 2011.14625): minimum-reconstructability knockoffs for the same power loss. A stage 3–4 candidate on our
  clusters, not an E19 metric. Checked 2026-12-13 (web search, secondary sources).
- **Vinh, Epps & Bailey (2010).** Information theoretic measures for clusterings comparison. *JMLR* 11, 2837–2854. The
  expected mutual information under the hypergeometric (fixed-margins) permutation model, used for adjusted MI; E19's
  exact centring of the balanced information is the same construction with class weights 1/2. From memory.
- **Cui, Li & Zhong (2015)**, *JASA* 110, 630–641 (MV-SIS), and **Li, Zhong & Zhu (2012)**, *JASA* 107, 1129–1139
  (DC-SIS): model-free screening indices for ultrahigh dimensions; for a binary $y$ both measure a distance between
  the class distribution functions, the same family as KS and the binned information. Considered, not used. From
  memory.

## FDR and power estimation, for E20 (literature search 2026-12-13)
Deep research in four parts: ground-truth designs, FDR estimation without truth, power, group-level FDR. Notes in
`research_notes/FDR and power estimation methods/`, report in `reports/FDR and power estimation methods.md`. "Checked"
means the citation (and, where said, the text) was confirmed in that search; the rest come from memory or secondary
sources and must be checked before they are cited in the thesis.
- **Wirbel, Essex, Forslund & Zeller (2024).** A realistic benchmark for differential abundance testing and
  confounder adjustment in human microbiome studies. *Genome Biol.* (doi 10.1186/s13059-024-03390-9). Signal
  implantation into real samples with random groups: abundance scaling or prevalence shift on chosen features. A
  classifier separated real from parametric-simulated samples almost perfectly, but not from implanted ones.
  Implanting in one group only gave spurious signal in untouched features after closure. The basis of the E20
  simulator. Checked (full text).
- **Gadbury et al. (2008).** Evaluating statistical methods using plasmode data sets in the age of massive public
  databases. *PLoS Genet.* (doi 10.1371/journal.pgen.1000098). Plasmodes (real data with planted truth) to compare
  π0, FDR and local-fdr estimators. Checked.
- **Li, Ge, Peng, Li & Li (2022).** Exaggerated false positives by popular differential expression methods when
  analyzing human population samples. *Genome Biol.* (doi 10.1186/s13059-022-02648-4). Permutes each null gene
  separately (exact nulls, dependence removed): the design of the proposed E20 dependence ablation. Checked (full
  text).
- **Weiss et al. (2017).** Normalization and microbial differential abundance strategies depend upon data
  characteristics. *Microbiome* (doi 10.1186/s40168-017-0237-y). Simulators favour the methods that match them;
  closure makes untouched features non-null. Checked (full text).
- **Hemerik & Goeman (2018).** False discovery proportion estimation by permutations: confidence for significance
  analysis of microarrays. *JRSS-B* 80(1), 137–155 (doi 10.1111/rssb.12238). Permutation $(1-\alpha)$ bounds on the
  FDP of SAM-type sets (R package confSAM). Candidate E20 bound. Checked.
- **Blanchard, Neuvial & Roquain (2020).** Post hoc confidence bounds on false positives using reference families.
  *Ann. Statist.* 48(3), 1281–1303 (doi 10.1214/19-AOS1847). JER-calibrated bounds valid for data-chosen sets, with
  permutation calibration (R package sanssouci). Candidate E20 bound, also for the raw-feature FDP of cluster
  discoveries. Checked.
- **Katsevich & Ramdas (2020).** Simultaneous high-probability bounds on the false discovery proportion in
  structured, regression, and online settings. *Ann. Statist.* 48(6), 3465–3487 (doi 10.1214/19-AOS1938). Checked.
- **Goeman & Solari (2011).** Multiple testing for exploratory research. *Statist. Sci.* 26(4), 584–597. Closed
  testing: simultaneous bounds on true discoveries in any post hoc set. Not re-checked.
- **Rosenblatt, Finos, Weeda, Solari & Goeman (2018).** All-Resolutions Inference for brain imaging. *NeuroImage* 181,
  786–796. Lower bounds on the true discovery proportion of data-chosen clusters: the precedent for a member-level
  bound on cluster discoveries. Checked (abstract).
- **Storey (2002)**, *JRSS-B* 64, 479–498; **Storey & Tibshirani (2003)**, *PNAS* 100, 9440–9445; **Tusher, Tibshirani &
  Chu (2001)**, *PNAS* 98, 5116–5121 (SAM). Plug-in FDR estimates. For a BH set the Storey estimate is $\hat\pi_0 q$
  exactly (*derived here*, report). Not re-checked.
- **Efron (2007).** Correlation and large-scale simultaneous significance testing. *JASA* 102, 93–103. **Fan, Han & Gu
  (2012).** Estimating false discovery proportion under arbitrary covariance dependence. *JASA* 107, 1019–1035
  (arXiv 1010.6056; checked, abstract). Estimators of the realized FDP; Gaussian statistics assumed, so not used for
  E20.
- **Owen (2005)**, *JRSS-B* 67(3), 411–426, and **Schwartzman & Lin (2011)**, *Biometrika* 98(1), 199–214 (doi
  10.1093/biomet/asq075; checked). Dependence inflates the variance of the false-discovery count; the FDR estimator is
  not consistent under exchangeable correlation. Why E20 sizes its replicates from a pilot.
- **Liang (2016).** False discovery rate estimation for large-scale homogeneous discrete p-values. *Biometrics* 72(2),
  639–648 (doi 10.1111/biom.12429). Discrete p-values bias $\hat\pi_0$ upward, as for sparse Mann-Whitney columns.
  Checked.
- **Katsevich & Sabatti (2019).** Multilayer knockoff filter. *Ann. Appl. Stat.* 13(1), 1–33 (doi
  10.1214/18-AOAS1185). A group is null iff all its members are null; feature FDP 0.21 became group FDP 0.58 in their
  example. Checked (full text).
- **Sesia, Katsevich, Bates, Candès & Sabatti (2020).** Multi-resolution localization of causal variants across the
  genome. *Nat. Commun.* 11, 1093 (doi 10.1038/s41467-020-14791-2). A discovery is true iff it contains a causal
  variant; power as the share of causal loci detected: the model for E20's planted-unit power. Checked.
- **Mandozzi & Bühlmann (2016).** Hierarchical testing in the high-dimensional setting with correlated variables.
  *JASA* 111(513), 331–343 (doi 10.1080/01621459.2015.1007209). A significant cluster only says "at least one active
  variable"; power weighted by $1/\lvert C \rvert$. Checked (full text). **Spector & Janson (2025)**, *JASA* 120,
  460–471 (arXiv 2203.17208): resolution-adjusted power. **Gablenz & Sabatti** (arXiv 2306.09976): coverage power
  paired with precision. Checked.
- **Benjamini & Heller (2007).** False discovery rates for spatial signals. *JASA* 102(480), 1272–1281. Cluster FDR,
  size-weighted. Checked through secondary sources only.

## Tail accuracy of rank-sum p-values for sparse features and unbalanced classes (search 2026-12-14)
Searched: saddlepoint / SPA for unbalanced case-control; Wilcoxon with zero-inflation in microbiome; Robinson's
saddlepoint for permutation tests; scipy `mannwhitneyu` methods. Finding: the closest documented case is rare variants
in unbalanced case-control GWAS, where the normal approximation of a linear score statistic misses the skewness and
inflates type I error; the standard fix there is a saddlepoint approximation. The same structure as ours: a statistic
linear in the labels with sparse fixed scores (here midranks, mostly one tied zero rank). No microbiome paper found
that quantifies this failure of the Wilcoxon normal approximation.
- **Dey, Schmidt, Abecasis & Lee (2017).** A fast and accurate algorithm to test for binary phenotypes and its
  application to PheWAS. *Am. J. Hum. Genet.* 101(1), 37–49 (PMID 28602423). Score test with a saddlepoint
  approximation of the null; normal approximation fails for rare variants with unbalanced case-control ratios because
  it ignores skewness. Checked (abstract and PMC summary).
- **Robinson (1982).** Saddlepoint approximations for permutation tests and confidence intervals. *JRSS-B* 44(1),
  91–101 (doi 10.1111/j.2517-6161.1982.tb01191.x). Saddlepoint for the permutation distribution of linear two-sample
  statistics: the candidate for exact-tail Mann-Whitney p-values. Checked (bibliographic record only).
- **arXiv 2110.04025 (2021).** Reads the SPA test as an approximation to the conditional distribution of the score
  statistic, i.e. the permutation-type null. Not read in full.
- **Wang, Chen & Li (2023).** Truncated rank-based tests for two-part models with excessive zeros, applications to
  microbiome data. *Ann. Appl. Stat.* 17(2) (doi 10.1214/22-AOAS1688; arXiv 2110.05368). Hallstrom's truncated Wilcoxon
  for unequal group sizes, referred to a normal; about power under zero-inflation, not tail validity. Checked
  (abstract).
- **scipy `mannwhitneyu`** (docs, 1.18): `method="auto"` uses the exact null only without ties and with a sample of
  at most 8, otherwise the tie-corrected normal approximation; `method="exact"` ignores ties. Our `mann_whitney`
  reproduces `method="asymptotic"` exactly (tests). Checked.

## Is the exact rank-sum null for sparse columns known? (search 2026-12-15)
Searched: exact rank-sum with ties; Klotz 1966; exact Wilcoxon with many zeros; fast exact Wilcoxon for sparse data;
two-part permutation tests. Finding: yes. The exact null given the ties is classical, and the split by the number of
non-zero cases with hypergeometric weights is already in R's `choplump`. Not found: a version that shares one set of
tables across all columns and label vectors of a data set (absence from five searches, not proof of novelty).
- **Klotz (1966).** The Wilcoxon, ties, and the computer. *JASA* 61(315), 772–787. The null of the rank sum depends on
  the tie pattern; gives an algorithm for exact probabilities. Checked (abstract).
- **Streitberg & Röhmel (1986).** Exact distributions for permutation and rank tests. *Statistical Software
  Newsletter*. The shift algorithm: a recursion over all n scores, valid with ties. Used by R's `exactRankTests` and
  `coin`, and by `wilcox.test` with ties in the development version of R. Checked (package documentation only). Our
  p-values equal it (3_test.md).
- **Follmann, Fay & Proschan (2009).** Chop-lump tests for vaccine trials. *Biometrics* 65(3), 885–893 (doi
  10.1111/j.1541-0420.2008.01131.x), abstract only; R package **choplump** (Fay), source read: `wilcox.manyzeros.exact`
  lists every a-subset of the non-zeros with weight `dhyper(a, M, K, n1) / choose(M, a)`, our decomposition. It lists
  the subsets instead of counting their rank sums, so it suits few non-zeros, and it doubles the smaller tail.
- **Neuhäuser, Boes & Jöckel (2005).** Two-part permutation tests for DNA methylation and microarray data. *BMC
  Bioinformatics* 6, 35. Permutes all labels, zeros included, with the sum of squares of a zero-proportion statistic
  and a Wilcoxon statistic on the non-zeros. The precedent of `two_part_exact`, which instead multiplies an exact Fisher
  and a conditional exact Wilcoxon p-value; that combination was not found. Checked (full text, through a page reader).
- **Marx et al. (2016).** EDISON-WMW: exact dynamic programming for the rank-sum test with ties. Search summary only.
- **Packages that test many columns at once** (second search, 2026-12-15): none found that is exact with ties. `presto` (R)
  and `illico` (Python): normal approximation with tie correction (documentation). `matrixTests` (R): exact only
  without ties, else the normal approximation (source). `hpdex` (Python): its exact p-value takes only U, n1 and n2,
  so it ignores ties (source). `multtest::mt.maxT(test = "wilcoxon")` (R): Westfall-Young permutation over all columns
  jointly, which controls the FWER, not the FDR (documentation). One column at a time, exact with ties: `coin`
  (checked here against enumeration and our tables) and `exactRankTests`.

## Clumped false discoveries and redundant hypotheses (search 2026-12-15)
Searched: duplicated or redundant hypotheses under BH; weighted BH; GWAS discoveries as correlated SNPs; variability of
the FDP. Finding: the phenomenon (burstiness) and the weighted procedure are known. The formula for unequal blocks of
copies, $1 + \mathrm{CV}^2$ (research log, 2026-12-15), was not found in four searches, which is not proof of novelty.
- **Kluger & Owen (2024).** A central limit theorem for the Benjamini-Hochberg false discovery proportion under a factor
  model. *Bernoulli* 30(1), 743–769 (arXiv 2104.08687). BH "might typically yield no false discoveries while
  occasionally yielding" many; severe with many strong long-range correlations, "but does not otherwise". The name for
  what E20a shows. Checked (abstract and introduction).
- **Benjamini & Hochberg (1997).** Multiple hypotheses testing with weights. *Scand. J. Statist.* 24, 407–418. BH with a
  weight per hypothesis in the error rate; controls the weighted FDR. BH on duplicated columns is this procedure with
  weights = number of copies (derived here). Checked (abstract and secondary sources; pages from memory).
- **Brzyski et al. (2017).** Controlling the rate of GWAS false discoveries. *Genetics* 205(1), 61–75 (doi
  10.1534/genetics.116.193987). FDR "is intimately tied to the precise way in which discoveries are counted"; clusters
  correlated SNPs before testing. The closest precedent in another field. Checked (abstract fragments only).

## Testing groups of features: p-values and correction (search 2026-12-15)
Question: is averaging a cluster and testing the average the standard way to test groups? Finding: it is common in
applied work, but the multiple-testing literature on groups mostly tests every feature and combines the p-values per
group (Simes by default), then corrects over groups and, if needed, inside the selected groups. The two test different
nulls: "the average is not associated" against "no member is associated". Corrections for groups and trees: also
`research_notes/FDR and power estimation methods/group_level_fdr.md`. Volume and page numbers are from memory unless
the entry says checked.
- **Summarise, then test.** WGCNA module eigengene (first PC; "can alleviate the multiple testing problem"); genus sums
  in microbiome studies; burden tests in rare-variant genetics (sum of variants; loses power when effects have
  opposite signs, SKAT paper); species abundance as the mean of co-abundant marker genes (HGMA, PMC11293553).
  **Minot & Willis (2019)**, *Microbiome* 7 (doi 10.1186/s40168-019-0722-6): co-abundant gene groups of 2–23,856 genes
  tested against colorectal cancer and IBD, the closest application to ours; abstract only, their summary and test were
  not readable. Search summaries, except where said.
- **Test, then combine.** **Lun & Smyth (2014)**, *NAR* 42(11), e95, and the csaw guide (Bioconductor 3.22, ch. 7; checked): one
  Simes p-value per cluster of windows, "the joint null hypothesis for each region", then BH over clusters. Its example:
  2 false windows of 20 are a window FDR of 10%, but 1 false region of 2, a region FDR of 50%.
  **Yi, Pimentel, Bray & Pachter (2018)**, *Genome Biol.* 19, 53 (preprint text checked): transcript p-values combined
  per gene (Lancaster, a weighted Fisher), then BH over genes; more sensitive than summing the transcripts first, which
  fails by cancellation, domination and collapsing. **ACAT** (Liu et al. 2019, *AJHG* 104(3), 410–421): Cauchy combination, robust to
  correlated p-values, strong when few members carry the signal (search summary).
- **One joint test per group.** SKAT, the global test, OMiAT; **coMethDMR** (Gomez et al. 2019, *NAR* 47(17), e98): clusters of
  correlated CpGs found without the outcome, then one mixed model per cluster (search summary).
- **Nulls.** **Goeman & Bühlmann (2007)**, *Bioinformatics* 23(8), 980–987: self-contained (no member is associated)
  against competitive (no more than the features outside); they recommend self-contained tests (secondary sources).
- **Correction.** **Benjamini & Bogomolov (2014)** (arXiv text checked): after selecting R of m groups, test inside each
  selected group at level $R q / m$; valid for independent groups, and under PRDS with Bonferroni or BH inside.
  **Bogomolov, Peterson, Benjamini & Sabatti (2021)**, TreeBH, *Biometrika* 108(3), 575–590 (arXiv 1705.07529; sections
  1–3 checked): Simes p-value per group, BH over groups, BH inside the selected groups at the level above; a parent is
  the intersection of its children; PRDS conditions; R package; applied to gut microbiome and colorectal cancer data
  (abstract). **massMap** (Hu et al. 2018, *Microbiome* 6): OMiAT per higher-rank taxon, then taxa inside the significant ones
  (search summary).
- Toy check (2,000 draws, 50 + 50 samples, 10 members, noise correlation 0.7, level 0.05), power of averaging against
  Simes: all members shift together 0.81 / 0.75; one member shifts 0.08 / 0.98; half up and half down 0.05 / 1.00;
  no signal 0.05 / 0.03.

## Procedures for E20b: TreeBH, ARI and alternatives (search 2026-12-15)
Question: which procedures test groups of genes from shared gene p-values, and does BH hold for two-sided tests?
Finding: TreeBH (FDR, selects clusters and then genes) and ARI (a guaranteed count for every cluster) answer different
questions; ARI was run in E20b and removed on 2026-12-16 (bound too loose for our use); BH can exceed its level for correlated two-sided tests, but only slightly.
- **Bogomolov et al. (2021)**, TreeBH (entry above, "Testing groups of features"). Their version for arbitrary dependence
  "is not required for many types of dependencies encountered in applications"; their microbiome example uses the same q
  at every level (q = 0.05, 177 samples, 496 OTUs). Text checked (arXiv 1705.07529). For more than two levels (checked
  2026-12-16): a parent's p-value is Simes over the p-values of its *direct children*, "working up from the bottom level of
  the tree"; BH in a family runs at q times the selected shares of the families of its ancestors (eq. 5). Theorem 3: with
  Simes and the same q at every level, the selective FDR is at most q at every level if the p-values of the finest level
  are PRDS.
- **Rosenblatt, Finos, Weeda, Solari & Goeman (2018)**, all-resolutions inference, *NeuroImage* (pubmed 30056198): a lower
  bound on the number of active voxels in every brain cluster at once, so clusters can be chosen after seeing the data.
  Abstract checked.
- **Andreella, Hemerik, Finos, Weeda & Goeman (2023)**, permutation-based ARI, *Stat. Med.* (arXiv 2012.00368; text checked):
  the bound holds for all sets, "regardless of how they were selected"; needs exchangeable labels; gains over the
  parametric ARI under dependence. Our λ is their Simes family with δ = 0, calibrated as Blanchard et al. 2020.
- **Barber & Ramdas (2017)**, p-filter, *JRSS B* (arXiv 1512.03397; text checked): controls the FDR of genes and of groups at
  once; its genes are always a subset of BH's. In our toy check close to TreeBH (cluster FDR 0.073 against 0.083, cluster
  power 0.82 against 0.83), so not included.
- **Dobriban (2026)**, arXiv 2607.12208: BH at level q can exceed q for correlated two-sided Gaussian tests. The
  excess is small: 0.0104 against 0.01 (our simulation of their one-factor model: 0.01036 at m = 20,000).

## Two-sample tests for sparse, zero-inflated features (search 2026-12-14)
Searched: two-part tests; ZINQ; accurate small permutation p-values (moments, GPD, saddlepoint); microbiome
differential-abundance benchmarks; FDR procedures for discrete tests; structured zeros. Finding: the zero-inflation
tests (two-part, truncated Wilcoxon, ZINQ) improve power for mixed presence / abundance effects but refer their
statistics to asymptotic normal, χ² or Cauchy laws, so they inherit our far-tail problem; the methods built for
small p-values are permutation-tail approximations (moments, saddlepoint, GPD). Discreteness of the null is handled
on the multiplicity side (Tarone, Heyse, discrete BH).
- **Lachenbruch (2001), two-part test;** used for microbiome by **Wagner, Robertson & Harris (2011)**. Presence test
  plus Wilcoxon on the non-zeros, combined as χ² with 2 df; assumes the two parts independent. Checked (secondary).
- **Hallstrom (2010)** truncated Wilcoxon (equal sizes); **Wang, Chen & Li (2023)** (entry above) for unequal sizes.
- **Ling et al. (2021).** ZINQ: zero-inflated quantile test. *Microbiome* 9, 181 (doi 10.1186/s40168-021-01129-3).
  Logistic test for presence plus quantile rank-score tests on the non-zero part, combined by MinP or Cauchy;
  better type I error than parametric DA methods. Checked (abstract).
- **Zhou & Wright (2015).** Hypothesis testing at the extremes: fast and robust association for high-throughput data.
  *Biostatistics* (PMC4804120; arXiv 1405.2350). Moment-corrected correlation: the first four exact permutation moments
  of a linear statistic give accurate p-values near 10⁻⁷ for skewed data; the closest published fit to our problem.
  Checked (abstract and summary).
- **Knijnenburg et al. (2009).** Fewer permutations, more accurate P-values. *Bioinformatics* 25, i161 (GPD tail fit);
  **Peschel et al. (2026, arXiv 2602.22975)** permApprox fixes zero p-values. Needs permutations per column. Checked
  (abstracts).
- **Kolassa & Robinson (2011).** Saddlepoint approximations for likelihood ratio like statistics with applications to
  permutation tests. *Ann. Statist.* 39(6), 3357–3368: relative error O(1/n) in the tail. Checked (abstract).
- **Hawinkel, Mattiello, Bijnens & Thas (2019).** A broken promise: microbiome differential abundance methods do not
  control the FDR. *Brief. Bioinform.* 20(1), 210–221. Checked (abstract).
- **Wirbel et al. (2024)** (entry above): only linear models, Wilcoxon, t-test, limma and fastANCOM controlled false
  discoveries at good sensitivity in their implantation benchmark. Checked (abstract).
- **Döhler, Durand & Roquain (2018).** New FDR bounds for discrete and heterogeneous tests. *Electron. J. Stat.* 12
  (doi 10.1214/18-EJS1441); R package DiscreteFDR. FDR control under independence for discrete p-values with
  known supports, less conservative than BH. **Tarone (1990)**, **Gilbert (2005)**, **Heyse (2011)**: excluding or
  re-weighting hypotheses by their minimum attainable p-value. Checked (abstract) / from memory.
- **Abegaz et al. (2024).** Group-wise structured zeros (taxa absent from a whole group) cause separation in
  likelihood methods. *Sci. Rep.* 14, 12433. Checked (abstract).
- **Finner & Roters (2002).** Multiple hypotheses testing and expected number of type I errors. *Ann. Statist.*
  30(1), 220–238. The exact law of the number of BH rejections under the global null with independent p-values,
  used as the reference of the burst size in E20b (`bh_null_count`). From memory;
  the formula was checked here by simulation (m = 20, 300) and by hand (m = 2).

## Redundant discoveries, and power from not testing the same signal twice (search 2026-12-16)
Question: does the multiple-testing literature treat redundancy inside a discovery set, and does testing a repeated
signal once give power? Searched: filtered rejection sets; duplicated hypotheses; GWAS locus-level FDR and LD; topological
FDR; scan statistics; resampling FDR; weights; tree aggregation; group knockoffs; unique patterns in bacterial GWAS;
co-abundant gene groups. Finding: redundancy is a known problem, stated mostly as "what is one discovery?". The power
gain is clear for FWER (Bonferroni pays for every copy); for BH, no source was found that says when it exists (absence
from these searches, not proof of novelty).
- **Derived here.** BH's p-value threshold is $q R / m$. With clusters of exact copies, testing each cluster once raises it only
  if the share of selected clusters exceeds the share of selected genes, i.e. if signals sit in smaller clusters than noise.
  Toy check (2,000 clusters of exact copies, 200 signals with shift 3, q = 0.10, 400 draws), clusters found / share of false
  clusters, BH on genes against BH on clusters: signals in large clusters (20 against 4 copies) 0.88 / 0.256 against
  0.72 / 0.091; equal sizes 0.72 / 0.090 for both; signals in small clusters (1 against 6) 0.45 / 0.019 against 0.72 / 0.091.
  Bonferroni gains in all three (0.09–0.10 against 0.18–0.19).
- **Our data (E20b tables, real labels, TreeBH).** Share of selected clusters over Identity's share of selected genes, median over
  cohorts: average linkage 0.64 (Mann-Whitney) and 0.44 (two-part), below 1 in 13 of 15 and 11 of 13 cohorts; signed
  Bernoulli-join 0.51 for both; random clusters 1.11 and 1.29. So our clusterings make BH stricter, not more lenient.
- **Brzyski et al. (2017)** (entry above; preprint read in part). Grouping the rejections after BH "results in inflation of the
  relevant FDR". Their fix: one representative SNP per cluster, chosen by p-value, then BH at level $q \lvert S \rvert / M$, so
  with the thresholds of BH on all M SNPs: the choice is paid for. Control of the full procedure is shown by simulation only.
  They quote Siegmund & Zhang: many correct rejections at one location "can inflate the denominator".
- **Siegmund, Zhang & Yakir (2011).** False discovery rate for scanning statistics. *Biometrika* 98(4), 979–985. Neighbouring
  rejections count as one discovery; FDR over these groups. Checked (abstract).
- **Chumbley & Friston (2009)**, *NeuroImage* 44, 62–70; **Chumbley, Worsley, Flandin & Friston (2010)**, *NeuroImage* 49. FDR of
  voxels is not FDR of activations: an example with a voxel FDR of about 5% and a region FDR above 80%. Checked (search
  excerpts).
- **Finner & Roters (2001).** On the false discovery rate and expected type I errors. *Biometrical J.* 43. "Cheating with FDR":
  adding hypotheses that are surely rejected loosens the threshold for the rest. Checked through citing papers only.
- **Katsevich, Sabatti & Bogomolov (2023).** Filtering the rejection set while preserving FDR control. *JASA* 118(541), 165–176
  (arXiv 1809.01792; first part read). Focused BH: the largest t with $m t / \lvert F(R(t)) \rvert \le q$, F the filter that removes
  redundant rejections. Valid for monotone filters under PRDS; a permutation version has no proof. Always rejects a subset
  of BH: non-redundancy costs power. **Bogomolov & Nandi (2025)**, arXiv 2509.15444: weights win part of it back.
- **Organ, Kenney & Gu (2026)**, arXiv 2603.02160 and 2606.20514 (read in part). Nested clusters of correlated predictors; a rejected
  cluster counts $1 / \lvert C \rvert$ discoveries (generalized FDR); conditional nulls ("no true predictor in the cluster"). Gains
  power because single correlated predictors mask each other. At most 604 predictors.
- **Spector & Janson (2025)** and **Gablenz & Sabatti** (entries above): disjoint regions, each with a signal, so that no signal is
  counted twice; the first Bayesian, the second with knockoff e-values.
- **Meinshausen, Maathuis & Bühlmann (2011).** Asymptotic optimality of the Westfall–Young permutation procedure for multiple testing
  under dependence. *Ann. Statist.* 39(6) (doi 10.1214/11-AOS946; arXiv 1106.2068). Permutation max-T adapts to dependence and
  reaches the oracle threshold under block dependence: copies cost nothing and no clustering is needed. FWER only. Checked
  (abstract).
- **Yekutieli & Benjamini (1999)**; **Reiner, Yekutieli & Benjamini (2003)**; **Romano, Shaikh & Wolf (2008)**, *Test*. FDR procedures
  that resample the joint law of the statistics; more powerful in their simulations, under extra assumptions. Checked
  (abstracts). **Fithian & Lei (2022)**, dBH, *Ann. Statist.* 50(6) (arXiv 2007.10438): uniformly better than BH under PRDS, but
  needs a known dependence model. Checked (abstract).
- **pyseer** (bacterial GWAS, documentation read): suggests Bonferroni over the number of *unique* presence / absence patterns,
  not over all k-mers. The closest practice to ours, exact copies only and FWER.
- **Minot & Willis (2019)** (entry above): co-abundant gene groups to reduce dimension; no statement on FDR power found.
- **Li, Sung & Xie (2023)**, DART, *JMLR* 24(169) (first part read). Combines p-values up a distance tree; power comes from adding up
  weak signals, not from fewer tests. Needs nearly independent p-values, so not for near-copies.
- **Benjamini & Heller (2007)** (entry above): power from averaging inside clusters (search excerpt; the paper was not readable).
- **Dai & Barber (2016); Chu et al. (2023)** (entries above): group knockoffs. Conditional nulls, so a cluster that only repeats
  another is null. Grouping correlated features restores the power that single-feature knockoffs lose.

## Is a discovery set more redundant than its shared association with y explains? (search 2026-12-17)
Question: is there a test or measure of whether a selected or discovered set is more redundant (correlated) than its common
association with the outcome explains, and how is that baseline defined? Searched: statistics (partial correlation, tests of a
diagonal residual covariance, conditional permutation, selection formulas), feature selection (relevance and redundancy, Markov
blankets, information criteria, stability under correlation), genomics (gene-set tests, co-expression of DE genes, GWAS conditional
analysis, LD contrast, network connectivity of GWAS genes), psychometrics (local independence), neuroscience (signal and noise
correlations), ecology and microbiome networks (shared environmental response). Volume and page numbers are from memory unless the
entry says checked.

Finding:
- No test was found that asks whether a discovered set is more redundant than its shared association with y explains, nor a
  comparison of procedures on such a measure (absence from these searches, not proof).
- The baseline itself is defined the same way in every field that has one: redundancy beyond shared association is the dependence
  left *given y*: within-class, residual or partial correlation; "noise correlation" in neuroscience; residual correlation in
  ecology and psychometrics. The null is that the features are independent (or uncorrelated) within each class. It is used in three
  ways: correlation computed within class or on residuals; each feature shuffled within each class, which keeps its association with
  y and removes the rest ("shuffled" responses in neuroscience; exact under the null); or comparison with sets matched on a nuisance
  (DAPPLE; $Q_3$ against its mean).
- Two other notions must not be confused with it: redundancy *for predicting y* (a feature adds nothing given another: Markov
  blanket, GWAS conditional analysis), whose null is the opposite end; and information-theoretic redundancy (interaction information,
  synergy), which counts the shared association itself as redundancy.

Derived here: if $z_k$ and $z_l$ are uncorrelated within each class, the law of total covariance gives
$\mathrm{Cov}(z_k, z_l) = \mathrm{Var}(y) \delta_k \delta_l$, with $\delta_k$ the difference of the class means of $z_k$, so for any
marginal laws (Pearson)

$$
\rho_{kl} = \rho(z_k, y) \rho(z_l, y)
$$

which is the statement that the partial correlation of $z_k$ and $z_l$ given $y$ is 0. Shared association alone therefore gives at
most $\rho_{kl}^2 \le \min(\rho(z_k, y)^2, \rho(z_l, y)^2)$.
- Toy check (`shared_assoc_nnr.py`, scratchpad; n = 200 with 100 cases, 50 lognormal columns independent given y, seed 42): mean
  $\rho_{kl}$ 0.070 against the predicted 0.070 at AUROC 0.71, 0.186 against 0.188 at AUROC 0.90. The Spearman NNR of the 50 columns
  rises with the effect: 0.04, 0.08, 0.15, 0.32 at AUROC 0.61, 0.71, 0.79, 0.90, while our chance level (independent shuffles)
  stays at 0.03. With 60% zeros (AUROC at most 0.57) the NNR stays at chance.
- Identity's Top-50 on all samples (E19 `all_samples.csv`) has mean AUROC 0.60–0.90 over cohorts, median 0.72. Conjecture: shared
  association explains about 0.05 of the Top-50 NNR of about 0.75 in a typical cohort and up to about 0.3 in the strongest
  (QinN_2014). The chance level we report does not contain this part, and it grows with the effect sizes of the set.
- Direction (known): independence given y is the right null when y is a common cause of the features (the disease changes the
  microbiome). If the features cause y and samples are drawn by class, conditioning on y makes independent causes dependent within
  each class (Berkson, collider bias), so the within-class correlation is not 0 even without redundancy.

Statistics:
- **Lan, Luo, Tsai, Wang & Yang (2015).** Testing the diagonality of a large covariance matrix in a regression setting. *J. Bus.
  Econ. Stat.* 33(1), 76–86. Tests whether the residual covariance after regressing out covariates is diagonal, with p large; null:
  every residual off-diagonal is 0. Assumes a linear model and moment conditions; a Frobenius-type (sum) statistic, weak against a
  few large correlations (arXiv 1809.03105). Fit: with y as the only covariate its null is exactly "no redundancy beyond shared
  association", but the null is false for almost any set of our genes (co-abundance inside a bacterium), so it would reject for
  every set and does not compare two sets. Checked (abstract and search summaries).
- **Cai & Jiang (2011).** Limiting laws of coherence of random matrices with applications to testing covariance structure and
  construction of compressed sensing matrices. *Ann. Statist.* 39(3), 1496–1525. Coherence, the largest absolute off-diagonal
  sample correlation, has a Gumbel limit under independence: a max-type test of a diagonal covariance. Assumes i.i.d. samples and
  moment conditions. Fit: the max-type relative of NNR; within class it tests the same null, with the same problem. Checked
  (abstract). **Schott (2005); Leung & Drton (2018)** (entries above, "λ and dependence statistics") are the sum-type tests,
  Pearson and rank.
- **Within-class permutation** (known; stratified permutation): for a binary y, shuffling a feature's values within each class is
  exact under independence given y, because each class's values are then exchangeable. **Berrett, Wang, Barber & Samworth (2020)**,
  The conditional permutation test for independence while controlling for confounders, *JRSS B* 82(1), 175–197 (arXiv 1807.05405),
  extend it to a continuous conditioning variable through an approximate law of X given Z. Fit: no model; keeps the zeros, the
  class sizes and each feature's association with y. It is our chance level with the shuffle restricted to each class. Checked
  (abstract).
- **Pearson (1903); Lawley (1943)** selection formulas: under multivariate normality, how selection on one variable changes the
  correlations of the others (range restriction). The normal-theory form of correlation induced through a selection variable; not
  for sparse columns. Checked (secondary sources).

Feature selection:
- **Guyon & Elisseeff (2003).** An introduction to variable and feature selection. *JMLR* 3, 1157–1182. Toy examples:
  "presumably redundant" variables can improve class separation; "perfectly correlated variables are truly redundant", but "very
  high variable correlation does not mean absence of variable complementarity". Not a test. Checked (secondary summary only).
- **Koller & Sahami (1996)**, Toward optimal feature selection, *ICML*; **Yu & Liu (2004)**, Efficient feature selection via analysis
  of relevance and redundancy, *JMLR* 5, 1205–1224 (FCBF). A feature is redundant if a more relevant one is an approximate Markov
  blanket for it; FCBF removes $z_l$ when a more relevant $z_k$ has $\mathrm{SU}(z_k, z_l) \ge \mathrm{SU}(z_l, y)$ (SU: normalized
  mutual information). A heuristic, no null. Derived here: in correlation terms, $\lvert \rho_{kl} \rvert \ge \lvert \rho(z_l, y)
  \rvert$ cannot hold under independence given y unless $\lvert \rho(z_k, y) \rvert = 1$ or $z_l$ is unrelated to y, so the rule
  flags only pairs that shared association cannot explain: a crude form of the baseline. Fit: SU needs discretized columns; one pair
  at a time. Checked (abstract; the SU rule from memory).
- **Brown, Pocock, Zhao & Luján (2012).** Conditional likelihood maximisation: a unifying framework for information theoretic
  feature selection. *JMLR* 13, 27–66. mRMR, JMI, CMIM and others as approximations of one criterion whose redundancy part has a
  term $I(z_k; z_l)$ and a class-conditional term $I(z_k; z_l \mid y)$ (from memory; check before citing). The class-conditional term
  is the dependence beyond shared association; their difference (interaction information) is positive under independence given y,
  so these criteria count shared association as redundancy for prediction. Selection criteria, no null. Fit: mutual information of
  sparse columns needs binning (as in E19). Checked (abstract).
- **Friedman, Geiger & Goldszmidt (1997).** Bayesian network classifiers. *Mach. Learn.* 29, 131–163. TAN adds to naive Bayes a tree
  of feature dependences, chosen on the class-conditional mutual information (from memory): again the dependence given y. Not a
  test. Checked (abstract).
- **Zuber & Strimmer (2009).** Gene ranking and biomarker discovery under correlation. *Bioinformatics* 25(20), 2700–2707 (arXiv
  0902.0751). CAT score: t-scores decorrelated by the inverse square root of the pooled *within-class* correlation (shrinkage
  estimate); the squares sum to Hotelling's $T^2$. A ranking that discounts redundant genes, with redundancy measured within class;
  not a test. Fit: needs a within-class correlation matrix, possible inside a discovery set, not over all genes. Checked (abstract).
  Known, the linear-discriminant view: two standardized features with equal shift $\delta$ and within-class correlation $r$ have
  Mahalanobis $D^2 = 2 \delta^2 / (1 + r)$, so with $r = 0$ the evidence adds fully and shared association alone is not redundancy.
- **Sechidis, Papangelou, Nogueira, Weatherall & Brown (2020).** On the stability of feature selection in the presence of feature
  correlations. *ECML PKDD 2019* (doi 10.1007/978-3-030-46150-8_20). Stability across runs that counts a correlated substitute as
  partial agreement; about stability, not redundancy within a set. Checked (abstract).

Genomics:
- **Wu & Smyth (2012).** Camera: a competitive gene set test accounting for inter-gene correlation. *NAR* 40(17), e133. Estimates
  the mean inter-gene correlation of a set from the residuals of the linear model (group effect removed) and inflates the variance
  of the set statistic with it. Not a redundancy test, but the standard estimate of gene-gene dependence in gene-set testing removes
  the shared group effect first. Assumes a linear model and one mean correlation per set. Fit: a mean, not a nearest-neighbour
  statistic. Checked (abstract; residual estimation from a secondary copy).
- **Tibshirani & Wasserman (2006).** Correlation-sharing for detection of differential gene expression. arXiv math/0608061. Assumes
  that differentially expressed genes stay correlated after the treatment effect is removed, and reports the mean absolute residual
  correlation of genes with $\lvert T \rvert > c$; uses it to borrow strength, not to test it. The closest to "residual redundancy
  of a discovery set" found. Checked (search summary).
- **Co-expression across pooled conditions** (known in practice): mean shifts between conditions create gene-gene correlation, so
  networks are built within condition or with the condition regressed out (WGCNA practice; Hsieh et al. 2023, *Bioinformatics*,
  PMC10598588; Wang, Hicks & Hansen 2022, *PLoS Comput. Biol.* 18, e1009954). Differential co-expression tests (Kostka & Spang
  2004; Choi & Kendziorski 2009, GSCA) compare the within-class correlations of the two classes (from memory). No set-level
  redundancy test found. Checked (search summaries).
- **Rossin et al. (2011).** Proteins encoded in genomic regions associated with immune-mediated disease physically interact and
  suggest underlying biology. *PLoS Genet.* 7(1), e1001273 (DAPPLE). Tests whether the genes of GWAS loci are more connected in a
  protein interaction network than chance; null: protein labels permuted among proteins of equal degree. The redundancy is measured
  on data that never saw the trait, so shared association cannot inflate it, and the baseline matches the nuisance (degree). Fit: we
  have no external gene network, but the same separation is possible with other cohorts or the controls only. Checked (abstract).
  Same idea: **Menche et al. (2015)**, disease modules, *Science* 347, 1257601 (abstract; null not checked).
- **Yang et al. (2012).** Conditional and joint multiple-SNP analysis of GWAS summary statistics identifies additional variants
  influencing complex traits. *Nat. Genet.* 44, 369–375 (GCTA-COJO). Counts independent signals: a SNP is a new signal if it stays
  associated given the selected ones, with LD from a reference sample. Null per SNP: no association given the others (fully
  redundant for y), the other notion of redundancy. Assumes a linear model and a matching LD reference. Fit: conditional
  association of sparse columns is the hard part (E19 dropped $u_k$). Checked (abstract).
- **Zhao, Jin & Xiong (2006).** Test for interaction between two unlinked loci. *AJHG* 79(5), 831–845. Compares LD between cases and
  controls: unlinked loci are independent in the population, and an interaction makes them dependent among cases. The formal
  treatment of dependence created by sampling on y; its null is "no interaction", not "no redundancy". Checked (abstract).
  Background: **Berkson (1946)**; **Cole et al. (2010)**, *Int. J. Epidemiol.* 39(2), collider bias (secondary sources).

Psychometrics:
- **Yen (1984)**, *Appl. Psychol. Meas.* 8(2), 125–145: $Q_3$, the correlation of two items' residuals after the item response
  model; null: local independence (items independent given the latent trait); known small negative bias. **Christensen, Makransky &
  Horton (2017)**, Critical values for Yen's $Q_3$, *Appl. Psychol. Meas.* 41(3) (doi 10.1177/0146621616677520): no single critical
  value fits; judge $Q_3$ against the *mean* residual correlation (maximum minus mean), with a bootstrap per data set. A
  permutation test for $Q_3$: PubMed 29881045. Fit: with y as an observed trait, $Q_3$ is the within-class correlation; "against
  the mean" removes the correlation shared by all pairs. Checked (abstracts and package docs).

Neuroscience:
- **Schneidman, Bialek & Berry (2003).** Synergy, redundancy, and independence in population codes. *J. Neurosci.* 23(37),
  11539–11553. Separates signal correlation (shared tuning to the stimulus, our shared association with y) from noise correlation
  (dependence given the stimulus); three information measures, at least two needed. **Averbeck, Latham & Pouget (2006)**, *Nat. Rev.
  Neurosci.* 7(5), 358–366: $\Delta I_{\mathrm{shuffled}}$ compares real responses with responses shuffled across trials within each
  stimulus, which keeps the tuning and removes noise correlation: our within-class shuffle. **Latham & Nirenberg (2005)**, *J.
  Neurosci.* 25(21), 5195–5206: synergy and $\Delta I_{\mathrm{shuffled}}$ can mislead about whether correlations matter for
  decoding; their $\Delta I$ does not. Fit: the closest match in concept; tens to hundreds of neurons with repeated trials. Checked
  (abstracts).
- **Moreno-Bote et al. (2014).** Information-limiting correlations. *Nat. Neurosci.* 17(10), 1410–1417. Only noise correlations along
  the signal direction (differential correlations) limit the information of a large population. Conjecture for us: within-class
  correlation between genes that shift together makes their evidence redundant; within-class correlation unrelated to y does not.
  Checked (abstract).
- **Williams & Beer (2010).** Nonnegative decomposition of multivariate information. arXiv 1004.2515. Splits the information sources
  carry about a target into redundant, unique and synergistic parts; redundancy *about y*, so shared association counts as
  redundancy; no agreed redundancy function (Bertschinger et al. 2014, arXiv 1404.3146). Fit: a few discrete variables. Checked
  (abstract).

Ecology and microbiome networks:
- **Joint species distribution models**: **Pollock et al. (2014)**, *Methods Ecol. Evol.* 5, 397–406; **Warton et al. (2015)**, *Trends
  Ecol. Evol.* 30, 766–779; **Ovaskainen et al. (2017)**, HMSC, *Ecol. Lett.* 20, 561–576. Split co-occurrence into shared responses
  to measured covariates and residual correlation; the residual part also absorbs missing covariates (**Blanchet, Cazelles & Gravel
  2020**, Co-occurrence is not evidence of ecological interactions, *Ecol. Lett.* 23, 1050–1063). With y as the only covariate the
  residual correlation is our "beyond shared association". Model-based (latent factors, probit or Poisson links), hundreds of
  species at most. Checked (search summaries).
- **mLDM** (Yang et al. 2017, *Bioinformatics*), **kLDM**, **EnDED** (Deutschmann et al. 2021, *Microbiome*): microbial association
  networks adjusted for environmental factors; EnDED flags edges explained by a shared environmental driver. y would be the
  environmental factor. Hundreds of taxa, not millions of genes. Checked (search summaries).

## Similarity within a set of features and between sets (search 2026-12-20)
Question (user): stage 1 fidelity and redundancy reduction use the cluster mean, which is no longer what we test. Which
established measures describe (a) how similar the features of one set are, and (b) how different two sets are?
Notation: $\bar\rho^2_{AB}$ is the mean squared correlation over all pairs of one feature of $A$ and one of $B$;
$\bar\rho^2_{AA}$ is the same within $A$, with each feature's correlation with itself.

Within a set:
- **Homogeneity and separation (Sharan, Maron-Katz & Shamir 2003**, CLICK and EXPANDER, *Bioinformatics* 19(14), 1787–1799).
  Homogeneity: the mean over elements of the similarity (correlation) to their cluster's fingerprint. Separation: the mean
  similarity of the fingerprints of two clusters, weighted by the product of their sizes. With the mean as fingerprint and $\rho^2$ as
  similarity, homogeneity is our current fidelity. Formulas checked in Shamir's lecture notes
  (cs.tau.ac.il/~rshamir/algmb/00/scribe00/html/lec11/node40.html), not in the paper. Used by **Chen et al. (2002)**, *Statist.
  Sinica* 12, 241–262, to compare clusterings of gene expression (search summary).
- **Average within-cluster distance**, R package fpc, `cluster.stats`: `average.within` is "reweighted so that every observation,
  rather than every distance, has the same weight", which is our weight per gene; `wb.ratio` = average within / average between.
  Needs the full distance matrix, "isn't suitable for large data sets". Checked (package documentation).
- **Module density**, WGCNA (**Langfelder et al. 2011**, *PLoS Comput. Biol.* 7(1), e1001057) and NetRep: the mean correlation
  (`avg.cor`) or mean edge weight inside a module; module coherence = variance explained by the module's first PC. They keep density
  and separability apart, and found density more useful for module preservation. Checked (first part of the paper; NetRep
  documentation).
- **Silhouette (Rousseeuw 1987)**: within against the nearest other cluster, per element (from memory). Singletons score 0 by
  convention, so Identity would be 0 everywhere. Not suited here.

Between two sets:
- **RV coefficient (Escoufier 1973; Robert & Escoufier 1976)**. Review: **Josse & Holmes**, arXiv 1307.7383. With standardized
  columns the numerator is the sum of squared correlations between the two sets; RV lies in [0, 1] and equals $r^2$ for one
  variable per set. Used between groups of genes by Mayer et al. (2011). Checked (arXiv text).
  *Derived here*, checked on numbers: $\mathrm{RV}(A, B) = \bar\rho^2_{AB} / \sqrt{\bar\rho^2_{AA} \bar\rho^2_{BB}}$, so set sizes cancel,
  and the mean RV over all pairs of clusters is exact through one n × n matrix.
- **High-dimensional bias of RV**: large for small n and many weakly correlated variables, even under independence (toy: two unrelated
  noise sets of 3,000 columns, n = 150, RV = 0.95). Corrections: modified RV (**Smilde et al. 2009**, *Bioinformatics* 25, 401–405) and
  adjusted RV (**Mayer et al. 2011**, adjusted $r^2$). Checked (arXiv text). Tight sets are hardly affected (toy: 0.006).
- **Linear CKA (Kornblith et al. 2019**, arXiv 1905.00414) equals RV. They show that **CCA** and anything invariant to invertible linear maps
  is meaningless when a set has more features than samples, which holds for our large clusters. Checked (abstract, search summary).
- **HTMT (Henseler, Ringle & Sarstedt 2015**, *J. Acad. Mark. Sci.*), psychometrics: mean correlation between the items of two constructs /
  geometric mean of the mean correlations within each. The same form as RV, without squares; below 0.85–0.90 = distinct
  constructs. Checked (search summaries; semTools documentation).
- **dCor, HSIC**: also catch non-linear dependence; they carry the same high-dimensional bias. Not needed on ranks with monotone
  relations.

Toy check (n = 200; one signal split in two sets of 40 features): as the noise grows, the mean between-set $\rho^2$ falls (0.83, 0.51, 0.24) but
RV stays near 1 (0.99, 0.98, 0.93); two unrelated signals give 0 on both. So the plain between-set average makes loose clusters look
distinct, and RV does not.

Recommendation (user to decide): within = the mean within-cluster $\rho^2$ per gene; between = the mean RV over pairs of clusters, with the
adjusted RV as a check for loose clusters.

## Measuring how much redundancy a clustering removes (search 2026-12-20)
Question (user): a correlation-based measure on which Identity scores badly, so that it can show that clustering helps. The mean adjusted RV fails
(E22): an average over all pairs is dominated by weakly related pairs, and RV corrects clusters for noise but not single genes.

- **Separation index (Hennig 2013; Akhanli & Hennig 2020**, *Statist. Comput.*, arXiv 2002.01822; R package fpc, `cluster.stats`, `sindex`). For every point, the
  distance to the closest point **not in the same cluster**; then the mean of the smallest share $p$ of these per cluster (default 0.1). Larger =
  better separated. With similarity instead of distance and $p = 1$: the mean over genes of the largest $\rho^2$ with a gene outside the own cluster.
  Formula checked (arXiv HTML, fpc documentation). They calibrate indexes against random clusterings of the same data (abstract), the role of our
  Random clusters.
- **LD score (Bulik-Sullivan et al. 2015**, *Nat. Genet.* 47, 291–295): the sum of $r^2$ of a variant with all others, corrected for its upward bias of about 1/n.
  Read as the number of copies of a gene. With self-pairs, the mean LD score is $m \bar\rho^2$, so it falls with the number of clusters alone. Checked (search summaries).
- **Effective number of tests** (Nyholt 2004; Li & Ji 2005; Gao et al. 2008; Galwey 2009) and **Vendi score (Friedman & Dieng 2023**, arXiv 2210.02410): number of
  distinct signals from the eigenvalues; divided by $m$ it is a share of non-redundant units. Li & Ji: c copies of N/c independent tests must count as N/c.
  At most $n - 1$ eigenvalues are non-zero, so with $m \gg n$ the share mostly measures $n / m$, i.e. compression. Checked (search summaries).
- **LD pruning** (PLINK) and **CD-HIT**: remove redundancy by a threshold on the pairwise similarity of the kept items, so the remaining redundancy is a
  nearest-neighbour quantity, not an average over all pairs. No standard name for the resulting metric was found. Checked (search summaries).
- **Redundancy rate (Zhao et al. 2010)**: the mean $\lvert \rho \rvert$ over all pairs; the same dilution as λ.

Recommendation (user to decide): the mean over genes of the largest $\rho^2$ with a gene outside the own cluster, read together with the within-cluster $\rho^2$.
Merging only removes candidates from each maximum, so Identity is the worst partition by construction (derived here). Look: `docs/research_log.md`, 2026-12-20.

## What counts as a known gene, and filtering by annotation (search 2026-12-21)
Question (user): how do gene and microbiome studies define a known gene, from which databases, and do they filter on it before testing?
"Quoted" = the sentence was read on the page; "summary" = from an automatic summary of a part that was not read word for word, to be checked before citing.

Definitions of known (*characterized*) proteins:
- **MetaWIBELE (Zhang et al. 2022**, *Nature*, doi:10.1038/s41586-022-04648-7). A protein family of the gut (HMP2) is characterized if it is a strong homologue
  (at least 90% identity, 80% coverage) of a UniProt protein "with GO annotations"; without any GO annotation it is uncharacterized. About 70% of the
  families are uncharacterized. Quoted.
- **FUGAsseM (Zhang et al. 2025**, *Nat. Biotechnol.*, doi:10.1038/s41587-025-02813-7). Stricter: *informative* GO biological process terms, i.e. terms with at
  least 20 annotated proteins none of whose child terms reaches 20. Only 14.3% of the gut families qualify; 60.5% have no biological process term. Even in the *E. coli*
  pangenome 24.9% of the families have no GO term. Quoted.
- **AGNOSTOS (Vanni et al. 2022**, *eLife* 11, e67667). Known = has a Pfam domain of known function, or is homologous to a characterized protein; proteins with only
  domains of unknown function (DUF) are unknown. 71% of the genes in human-related metagenomes are known. Quoted. Proteins called "hypothetical" count as
  unknown (summary).
- **UniProt / NCBI protein names.** A protein in which no domain or motif is found gets the default name "hypothetical protein" or "uncharacterized protein" (International
  Protein Nomenclature Guidelines, 2020; quoted). A UniRef90 cluster takes its name from its representative member, chosen by annotation quality first (Swiss-Prot
  before TrEMBL before UniParc; UniRef90 README, quoted).
- **HUMAnN.** `humann_rename_table` writes `NO_NAME` for a family missing from its name file; `humann_regroup_table` puts families without a group (KO, EC, Pfam, GO, eggNOG,
  MetaCyc reaction) in `UNGROUPED`. Read in the v3.9 code. The documentation does not say why a family has no name; checked by us (research log, 2026-12-21).

Filtering by annotation before testing:
- **genefilter `nsFilter`** (Bioconductor, microarrays) drops features "without an Entrez Gene ID annotation" by default (`require.entrez=TRUE`); a GO term can be required too. Its
  help page notes that annotation criteria do not depend on the data. Quoted. The closest precedent for our filter.
- **Bourgon, Gentleman & Huber (2010)**, *PNAS* 107, 9546–9551. Filtering before the correction keeps the type I error if the null distribution of the test statistic is the same
  after the filter as before it. Quoted. A filter on the gene's identity meets this (*derived here*): it uses neither X nor y, so it only fixes which hypotheses are tested.
  They do not discuss annotation filters in the part read.
- **Gut disease studies** mostly do not filter gene families by name; they *regroup* them into functions, which leaves the unannotated genes out of the tested features.
  Wallen et al. 2022 (our WallenZD_2022): UniRef90 → KO groups and MetaCyc pathways, present in at least 5% of the samples. Wirbel et al. 2019 (our WirbelJ_2018): eggNOG and KEGG groups.
  Both summary.
- **Gene-level disease studies** test the genes without looking at their annotation; they filter on prevalence (follow-up search, same day; all quoted, read in NCBI's open-access text):
  - **Tierney et al. 2021** (*Nat. Commun.*, doi:10.1038/s41467-021-23029-8), the closest to our setting: UniRef90 gene families from curatedMetagenomicData, one regression per gene, 7
    diseases, 13 cohorts. Kept if present in at least 2 cohorts and 10% of the samples: 1,167,504 of about 4 million families. No annotation filter is described. Discoveries are read
    through their taxonomy (e.g. hundreds of genes of one *S. moorei* strain).
  - **Thomas et al. 2019** (*Nat. Med.*): 33,840 of the 2,479,274 gene families detected at least once are associated with colorectal cancer and 30,475 with controls (FDR < 0.05). No annotation
    filter is described.
  - **Jie et al. 2017** (*Nat. Commun.*, our JieZ_2017): genes in fewer than 10 samples removed; the genes are clustered by co-abundance into 2,982 linkage groups (MLGs, more than 100
    genes each), and the groups are tested (536 differ, q < 0.05). Groups without a known species are kept and shown by number.
  - **MetaWIBELE (Zhang et al. 2022)**: 348,973 families differ in abundance in IBD dysbiosis, and half of them are uncharacterized. Unknown families get a taxon by co-abundance ("guilt by
    association"), and domain and localization predictions. Follow-up: knocking out uncharacterized homologues of von Willebrand factor impaired *Bacteroides* biofilm formation.
- **Against it:** RNA-seq workflows (edgeR / limma `filterByExpr`) filter on expression, not annotation, and forum advice is to test everything and restrict to annotated genes
  afterwards (search summaries).
- Not found: a gut case-control study that drops unnamed UniRef90 families and then tests the remaining ones one by one. The gene-level studies found describe
  no such filter, so "common practice" does not support it; it holds only for testing annotated functions instead of genes.

Decision (user, 2026-12-21): keep all genes, no filter by annotation (research log, 2026-12-21).

## Power from cohorts of the same phenotype (search 2026-12-21)
Question: is there a standard way to estimate the power of a multiple testing procedure from independent cohorts of one phenotype? *Read* = the paper's own text (through NCBI's
text-mining API; supplements not read); *abstract* = abstract or search summary only.

- **A set of findings from more data as the truth** (gives a recall):
  - **Sweeney et al. 2016** (*Nucleic Acids Res.*, PMC5224496; read): "silver standard" = genes significant at q < 0.01 by three random-effects meta-analyses of all cohorts of a disease
    (more than 10 studies, more than 1,000 samples); all other genes count as true negatives. Meta-analyses of subsets of the cohorts are scored against it. The authors claim relative differences
    between methods, not absolute truth. The subsets are part of the reference, so the two are not independent.
  - **Schurch et al. 2016** (*RNA*, PMC4878611; read): 48 yeast replicates per condition; each tool's own result on all clean replicates is its gold standard, and TPR and FPR are computed on subsamples.
    Our toy shows that a reference per method can reverse the order of methods.
- **Replication between cohorts** (no recall):
  - **Pelto et al. 2025** (*Brief. Bioinform.*, PMC11937625; read): the closest study in our field. 14 differential abundance methods on taxa, 53 studies, random halves and separate studies.
    Replicated = significant in the second dataset with the same direction; conflicting = significant with the opposite direction. Sensitivity = number of significant taxa, read as power only
    together with few conflicts and high replication. They avoid the word "correct" because the truth is unknown.
  - **Nearing et al. 2022** (*Nat. Commun.*, PMC8763921; read in part): 14 tools on 38 datasets; consistency across diarrhoea and obesity datasets at genus level.
  - **Palmer & Pe'er 2017** (*PLoS Genet.*, PMC5536394; read in part): 793 of 1,652 GWAS loci replicate at p < 0.05; 1,498 expected from the raw effects and 888 after correcting the winner's curse.
    So a replication rate must be compared with the power of the second cohort.
  - **Ganna et al. 2015** (*Brief. Bioinform.*, doi:10.1093/bib/bbu033; abstract): the rediscovery rate, the expected share of findings that validate, depends on the false positive rate and the power of
    both samples.
- **Formal tests that a finding holds in several studies** (gives a definition of truth): partial conjunction hypothesis "non-null in at least u of n studies"; Benjamini, Heller & Yekutieli 2009, usually
  u = 2; repfdr (Heller & Yekutieli 2014, arXiv 1209.2829: 219 of 803 type 2 diabetes SNPs found by meta-analysis are replicated); review by Bogomolov & Heller, arXiv 2210.00522 (all: abstract).
  The review warns that a meta-analysis finding can come from a single study.
- **Average power** $E[S/m_1]$ and its data-only estimators: "FDR and power estimation, for E20" above and `research_notes/FDR and power estimation methods/power_estimation.md`.
- Not found: a study that leaves one cohort out and uses the others to estimate the power of BH, TreeBH or a similar procedure. The parts are established; this combination would be ours.

## Discoveries counted as signals (search 2026-12-22)
Question: is there research on selecting without redundancy and without losing power, and how is success measured? Yes, in genetics: the goal is stated in signals, not in single variables. *Read* = the
paper's own text in part; *abstract* = abstract or search summary only.

- **Goal.** Spector & Janson (2025, BLiP; arXiv 2203.17208; abstract): "output as many disjoint regions containing a signal as possible, each as small as possible, while controlling false positives".
  Gablenz & Sabatti (arXiv 2306.09976; abstract): many "somewhat redundant" hypotheses, report the most precise rejections with FDR control.
- **SuSiE** (Wang, Sarkar, Carbonetto & Stephens 2020; PMC10201948; read in part): when two variables are completely correlated, no analysis can say which one is relevant, so the output is a *credible set*, as small
  as possible, that captures one relevant variable. A set whose members correlate below 0.5 is not reported (susieR documentation, summary).
- **Difference from ours.** These methods ask which variable matters given the others (a regression model or knockoffs). We test each gene on its own, with hundreds of thousands of genes and 125–767
  samples. For that setting TreeBH and Focused BH (entries above) are the procedures found.
- **Coverage** (tag SNPs; PMC2574965 read in part, others summary): the share of variants with $r^2$ above a threshold (often 0.8) with at least one tag SNP. On our data random genes beat BH on it
  (research log, 2026-12-22), so it is not used.
- **Weight 1 / number of similar items**: Morcos et al. (2011, *PNAS*; arXiv 1110.5223; summary) weight each protein sequence by the inverse of the number of sequences at least 80% identical to it, itself
  included; the sum of the weights is the effective number of sequences. We tried this weight on the reference genes and dropped it: it favours our clusterings (research log, 2026-12-22). Mandozzi & Bühlmann (2016) and BLiP weight a found *cluster* by
  its size instead.
- Not found: a comparison of BH and TreeBH in distinct signals at equal length or equal error on gene-level microbiome data.

## Defining the true genes and their error (search 2026-12-22, for E23)
Question: which list of "true" genes, built from other cohorts, favours no method, and how is its error controlled? *Read* = the paper's own text in part; *abstract* = abstract or search summary only.

- **At least 2 of n studies as a p-value.** Benjamini & Heller 2008 (*Biometrics*): the partial conjunction p-value. The form $(n - u + 1) p_{(u)}$, for u = 2 our $S_g$, is Theorem 3.1(c) in arXiv 2105.09032 (read).
- **AdaFilter** (Wang, Gui, Su, Sabatti & Owen, arXiv 1610.03330; read): BH on $S_g$ is very conservative, because most genes are null in all studies. AdaFilter counts only the genes that already pass in one study
  ($F_g$). It controls the FDR for independent studies and weak dependence within a study. On our data plain BH on $S_g$ gives an empty list for 3 of 6 cohorts.
- **Same direction.** Heller & Yekutieli (arXiv 1209.2829; read in part) and Owen 2009 test each direction on its own. In a simulation, Heller & Yekutieli take the SNPs with a small partial
  conjunction p-value (Bonferroni cut) as the truth: the one precedent found for using it as a true list.
- **Intersecting BH lists is not enough.** Bogomolov & Heller (review, arXiv 2210.00522; read in part): declaring a finding replicated because BH reports it in each study can highly inflate the FDR of replicability.
  It is still common practice: Duvallet et al. 2017 (*Nat. Commun.*, PMC5716994; read in part) call a genus consistent if it is significant (q < 0.05) in the same direction in at least two studies of a disease.
- **Error from the direction.** Storey's estimate of the null share at $\lambda = 0.5$, on one-sided p-values (entries "FDR and power estimation" above). Not found with this use for comparing procedures.
- **Cohorts.** curatedMetagenomicData (Pasolli et al. 2017, *Nat. Methods*) through ExperimentHub: YuJ_2015, ZellerG_2014, VogtmannE_2016, FengQ_2015, WirbelJ_2018, YachidaS_2019. ASAP-MAC Parkinson table: WallenZD_2022,
  NishiwakiH_2024, JoS_2022, DuruIC_2024. The smaller and the unusable ones are in the research log, 2026-12-22.

## Replacing AdaFilter: partial conjunction under dependence (search 2026-12-22)
Question: is there a published method, by permutation if possible, for "true in at least 2 of n studies" when genes are dependent within a study? No permutation method for this was found (four searches).
- **Benjamini & Heller 2008** (*Biometrics*; entry above): partial conjunction p-values with Fisher, Stouffer, Simes or Bonferroni. For u = 2, Fisher's method is applied to the n - 1 largest p-values.
- **Bogomolov 2023** (*EJS* 17(1), doi 10.1214/22-EJS2100, arXiv 2105.09032; read in part, no simulations found): BH on these p-values controls the FDR for independent studies and positive dependence (PRDS) within each study; for Fisher and Stouffer
  this needs uniform null p-values (continuous statistics). BY needs only valid p-values, under any dependence (Benjamini & Yekutieli 2001).
- **Dickhaus, Heller & Hoang** (arXiv 2110.06692; search summary): BH on partial conjunction p-values can be very conservative; they select first and use conditional p-values.
- **ReAD** (arXiv 2404.05808) and **repLIS** (*BMC Bioinformatics* 2019) (search summaries): hidden Markov models for two studies and neighbouring SNPs. Our genes have no such order.
- **Wirbel et al. 2019** (search summary; the paper could not be opened): Wilcoxon test blocked by study, on colorectal cancer cohorts. It tests association over all studies together, so one study can drive a finding.

## Defining a signal (search 2026-12-22)
Question: which published, neutral unit can replace the gene when error and power are counted?
- **Barber & Ramdas 2017** (p-filter; entry above): a group is falsely discovered if at least one of its hypotheses is rejected and all of them are null; the groups are fixed in advance. This is our definition with species as groups.
- **Anpan** (Huttenhower lab, bioRxiv 2025.01.06.631550, PMC11741421; search summary): gene-level association of metagenomes with the FDR correction done inside each species. It shows that the species is a unit used in the field.
- **Katsevich & Sabatti 2019.** Multilayer knockoff filter: controlled variable selection at multiple resolutions. *Ann. Appl. Stat.* 13(1) (arXiv 1706.09375; search summary). FDR control "depends crucially on how one defines
  discoveries"; one list of discoveries is evaluated at several resolutions at once. Precedent for comparing methods over several definitions of a discovery.

## What one discovery is, and the error at coarser levels (search 2026-12-22, for E25)
Question: how do other fields define one discovery and redundancy, and is the link between gene-level and unit-level error published? *Read* = the paper's own text, in the parts used (Europe PMC, PMC or ar5iv); searches for the link in imaging gave nothing beyond the sources below.

- **Katsevich & Sabatti 2019.** Multilayer knockoff filter. *Ann. Appl. Stat.* 13(1) ([arXiv 1706.09375](https://arxiv.org/abs/1706.09375); section 2.1 read). **The published form of the link:** if false discoveries are "dispersed across groups", then
  $\mathrm{FDP}_{\mathrm{grp}} \approx (\lvert S_{\mathrm{ind}} \rvert / \lvert S_{\mathrm{grp}} \rvert) \, \mathrm{FDP}_{\mathrm{ind}}$; "this factor is high when we make several discoveries per group". Example: 0.21 for variables, 0.58 for groups. Ours adds only the false genes per false unit, which makes it exact.
- **Barber & Ramdas 2017.** The p-filter. *JRSS B* 79(4) ([arXiv 1512.03397](https://arxiv.org/abs/1512.03397); read). A null group holds only null hypotheses; a group is discovered if it holds a rejected one; layers are any partitions, "possibly non-nested"; FDR at most $\alpha_m$ in all layers at once under PRDS. Algorithm 1 is `p_filter`.
- **Reiter et al. 2009.** MAYU. *Mol. Cell. Proteomics* 8 ([PMC2773710](https://pmc.ncbi.nlm.nih.gov/articles/PMC2773710); main text read, supplement not). "Controlling quality on the level of PSMs does not ensure quality at the (biologically relevant) level of protein identifications"; protein FDR about 5 times the spectrum FDR, over 20 times in the largest data set, and growing with the data.
  Estimator: chance hits (decoys) that fall on truly present proteins are not false; the number of false proteins is hypergeometric given the target hits, the decoy hits and the database size, inside bins of proteins of similar size. The weighting over the unknown number of true proteins is our reading of the main text; on their example (19, 11, 7) it gives 4.5 where 5 are drawn.
- **Nesvizhskii 2010.** Survey of error rates in shotgun proteomics. *J. Proteomics* 73 ([PMC2956504](https://pmc.ncbi.nlm.nih.gov/articles/PMC2956504); section 7.1 read). "Amplification of error rates": correct matches group into few proteins, "almost every high scoring incorrect PSM adds another incorrect protein". The same mechanism as species here.
- **The, Tasnim & Käll 2016.** How to talk about protein-level FDRs. *Proteomics* 16 ([PMC5096025](https://pmc.ncbi.nlm.nih.gov/articles/PMC5096025); read). Two nulls in use: the protein is absent ($H_A$), or its best evidence is wrong ($H_I$); their FDRs "diverge rapidly". Estimating the share of absent proteins "is not trivial". Groups built after seeing the data make the null hypothesis itself depend on the data.
- **Brzyski et al. 2017.** Controlling the rate of GWAS false discoveries. *Genetics* 205(1) ([PMC5223524](https://pmc.ncbi.nlm.nih.gov/articles/PMC5223524); read). Geneticists "equate discovery with the identification of a genomic location"; aggregating rejections afterwards "results in inflation of the relevant FDR"; the correlation at which two SNPs count as one is chosen a priori.
- **Sesia et al. 2020.** KnockoffZoom. *Nat. Commun.* 11 ([PMC7046731](https://pmc.ncbi.nlm.nih.gov/articles/PMC7046731); read). Partitions at several resolutions from cutting one LD dendrogram "at different heights", fixed "before looking at the" phenotype; a group is null iff all its subgroups are. The model for our levels; their nulls are conditional, ours marginal.
- **Chumbley, Worsley, Flandin & Friston 2010.** Topological FDR. *NeuroImage* 49 ([PMC3221040](https://pmc.ncbi.nlm.nih.gov/articles/PMC3221040); read). Controls "the false-discovery rate of peaks, not voxels"; the unit is a feature of the statistic, not a partition fixed before, so it does not carry over to genes without coordinates.
- **Supek et al. 2011.** REVIGO. *PLoS ONE* 6 ([PMC3138752](https://pmc.ncbi.nlm.nih.gov/articles/PMC3138752); read). Redundancy "confounds interpretation and inflates the perceived number of biologically relevant results"; one representative per cluster of similar terms.
- **Katsevich, Sabatti & Bogomolov 2023.** Focused BH ([arXiv 1809.01792](https://arxiv.org/abs/1809.01792); read). Filtering a list for redundancy after BH can invalidate its FDR; the filter must be part of the procedure.
- **Wirbel et al. 2024.** *Genome Biol.* 25 ([PMC11423519](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423519); implantation methods read). Random groups; "count values in one group were multiplied with a scaling factor"; "identifying non-zero counts in one group and randomly exchanging a specific percentage of those with occurrences of zero abundances in the other group"; the group that gets the signal alternates between features. Their single moderate setting is scaling 2 and prevalence shift 0.2. The protocol of design B. Full grid: scaling 1, 1.25, 1.5, 2, 5, 10, 20 and shift 0, 0.1, 0.2, 0.3; "a scaling factor of less than 10" was "the most realistic" (read 2026-12-23, for the strong signal of goal 2).
- **Savitski et al. 2015.** Picked protein FDR. *Mol. Cell. Proteomics* 14 ([PMC4563723](https://pmc.ncbi.nlm.nih.gov/articles/PMC4563723); read in part). The plain decoy count overestimates the protein error in large data sets, because true proteins are hit by chance too: the bias of our shuffle plug-in.

## Finding a species-wide signal and a gene that stands out from its species (search 2026-12-23, for E26)
Question: is there a published procedure that could beat both TreeBH species → gene and the 10% filter, and which parts of ours are known? *Read* = the paper's own text, in the parts used; the others are known from abstracts or search summaries only.
**Not found:** a procedure that asks a species-wide and a gene-specific question in every group and controls the FDR of the joint gene list; a species-then-gene FDR scheme made for microbiome genes.

*Two questions per group*
- **Liu et al. 2019.** ACAT. *AJHG* 104 ([PubMed 30849328](https://pubmed.ncbi.nlm.nih.gov/30849328/); search summary). ACAT-O combines tests for dense and for sparse signals in a variant set, because no single test is best for both. The same principle; the result is one p-value per set, not a list of variants.
- **Ebrahimpoor et al. 2020.** *Brief. Bioinform.* ([PMC7373179](https://pmc.ncbi.nlm.nih.gov/articles/PMC7373179); search summary). Self-contained and competitive questions about gene sets in one framework. Our broad question is a self-contained one with a minimum share.
- **Benjamini & Heller 2007.** *JASA* 102 ([RePEc](https://ideas.repec.org/a/bes/jnlasa/v102y2007mdecemberp1272-1281.html); abstract). FDR for clusters, with testing inside the discovered ones.
- **microSLAM** ([PMC12136445](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12136445/); read in part) tests, inside one species, the strain structure (a random effect) and then each gene given that structure. The closest idea for microbiome genes. It uses gene presence, and a local FDR for each of the two tests on its own; no control of the joint list or of coarser levels is described in the parts read.

*A gene beyond the shift of its species*
- **Fan, Han & Gu 2012.** *JASA* 107 ([arXiv 1010.6056](https://arxiv.org/abs/1010.6056); sections 3.2 to 3.4 read). With test statistics $z = \mu + b W + \epsilon$, the realised factor $W$ is estimated by an $L_1$ regression on the genes with small scores, and $(z - b \hat W)/\sqrt{1 - b^2}$ has a higher signal-to-noise ratio
  ("dependence-adjusted procedure"). Our narrow question uses it with one factor per species, a trimmed fit, a null that lets a gene count only beyond its species' shift in either direction, and shuffled labels instead of the normal tail.
- **Fan et al. 2019.** FarmTest. *JASA* ([arXiv 1711.05386](https://arxiv.org/abs/1711.05386); read in part): the same idea from the data matrix, with heavy tails. **Efron 2007** ([RePEc](https://econpapers.repec.org/RePEc:bes:jnlasa:v:102:y:2007:p:93-103); abstract): an FDR conditional on the realised dependence.

*Levels set by shuffled labels*
- **Yekutieli & Benjamini 1999.** *J. Stat. Plan. Inference* 82 ([record](https://cris.tau.ac.il/en/publications/resampling-based-false-discovery-rate-controlling-multiple-test-p/); abstract). FDR adjustment with resampled counts of false discoveries. It assumes subset pivotality and independence of null and associated genes ([arXiv 2008.10108](https://arxiv.org/pdf/2008.10108); search summary). Our rule for the broad question is
  in this spirit; the exact form of their estimator was not checked.
- **Blanchard & Roquain 2009.** *JMLR* 10 ([paper](https://jmlr.csail.mit.edu/papers/v10/blanchard09a.html); search summary). Storey's estimate of the null share with $\lambda$ at the level itself instead of 0.5 stays robust under dependence: the reason for a small $\lambda$ (0.05).

*Hierarchical and grouped FDR, considered and not used as candidates*
- **Heller, Chatterjee, Krieger & Shi 2018** ([bioRxiv](https://www.biorxiv.org/content/10.1101/058404.full.pdf); read in part), **Lynch & Guo 2016** ([arXiv 1612.04467](https://arxiv.org/pdf/1612.04467); read in part), **Ramdas, Barber, Wainwright & Jordan 2019**, the generalised p-filter ([arXiv 1703.06222](https://arxiv.org/abs/1703.06222); read in part): select
  groups, then test inside at an adjusted level, or control several partitions at once with weights and estimated null shares. As the tree, they ask one question per group, so a signal in part of a species is tested against the noise of the whole species.
- **Hu, Zhao & Zhou 2010** ([PMC3175141](https://pmc.ncbi.nlm.nih.gov/articles/PMC3175141); search summary) and **sGBH** ([arXiv 1908.05319](https://arxiv.org/abs/1908.05319); abstract): weights from the estimated null share of each group, with the error controlled for genes only. On our data a gene-level guarantee fails at the coarser levels (E25).
- **TreeQTL** ([Bioinformatics 2016](https://academic.oup.com/bioinformatics/article/32/16/2556/1743546)) and **eigenMT** ([PMC4716687](https://pmc.ncbi.nlm.nih.gov/articles/PMC4716687)) (search summaries): gene-then-variant FDR, and an effective number of tests from the correlation matrix. On our toy the effective number gave no gain.

*Genes and clusters reported together, and a level for the whole rule from shuffles (second search, for candidate 3)*
- **Ramdas, Barber, Wainwright & Jordan 2019.** *Ann. Statist.* 47 ([arXiv 1703.06222](https://arxiv.org/abs/1703.06222); rule 3.2 and Theorem 3.1 read). The generalised p-filter reports a gene if its group passes in every layer, with group weights that average one. With Simes p-values for the groups and PRDS, the FDR is at most $\alpha$ in every layer at once (Theorem 3.1b);
  with estimated null shares only under independence. Candidate 3 runs it inside each species, with the genes and the cohort's own clusters as layers.
- **Genovese, Roeder & Wasserman 2006.** *Biometrika* 93 ([RePEc](https://econpapers.repec.org/RePEc:oup:biomet:v:93:y:2006:i:3:p:509-524); abstract): BH with weights that average one. In **Benjamini & Heller 2007** (above) the weights of the clusters are proportional to their sizes ([arXiv 1307.3286](https://arxiv.org/pdf/1307.3286); search summary), as in our cluster layer.
- **Tusher, Tibshirani & Chu 2001.** SAM. *PNAS* 98 ([PMC33173](https://pmc.ncbi.nlm.nih.gov/articles/PMC33173); search summary): a threshold is chosen by the share of calls that shuffled samples would make. The same principle for a whole list of species, clusters and genes gives candidate 3 its level.
- **Li & Ghosh 2014.** *BMC Bioinformatics* 15:108 ([paper](https://link.springer.com/article/10.1186/1471-2105-15-108); search summary): select gene sets, then test inside them, with one FDR over sets. **Sohn et al. 2011.** *BMC Bioinformatics* 12:209 ([PMC3131260](https://pmc.ncbi.nlm.nih.gov/articles/PMC3131260); search summary): an FDR for gene sets from permutations. Neither combines the two.
- **Soloff, Xiang & Fithian 2024.** *Ann. Statist.* 52 ([arXiv 2207.07299](https://arxiv.org/abs/2207.07299); search summary) and **Mostow & Xiang 2026** ([arXiv 2603.26955](https://arxiv.org/html/2603.26955v1); definition and theorem read): the support line procedure bounds the chance that the *last* discovery is false, under independence. Tried on the toy against stray genes next to
  a large module, and rejected: used inside species it doubled that error.
- **Not found:** a published procedure that sets one level for selecting species and testing inside them from shuffled labels, or that takes the union of two such trees.

## Measuring error and power with shuffled labels, and genome blocks (search 2026-12-23, for E27)
Question: is there an established estimator of power that compares discoveries under real and shuffled labels, and are our counting units known? *Read* = the paper's own text, in the parts used.
**Not found:** a paper that uses $RP - SP$ as an estimator of power in this form; a metagenomic gene test whose discoveries are counted in genome windows.

*Real against shuffled labels*
- **Shtossel, Finkelstein & Louzoun 2024.** miMic. *Genome Biol.* 25:113 ([PMC11064322](https://pmc.ncbi.nlm.nih.gov/articles/PMC11064322); passages on RSP read, and the authors' code). $\mathrm{RSP}(\beta) = (\beta RP - SP) / (\beta RP + SP)$; $SP$ is "the number of significant taxa when the test is applied on the same microbial data, but shuffled labels" (separate runs).
  $\beta = 0.05$ "implies a willingness to forgo 20 RP to avoid 1 SP". The authors present RSP as covering both real positives and the control of shuffled ones. It depends on $SP / RP$ only (*derived here*), so a list with one safe discovery gets the best score: we report $RP - SP$ next to it.
- **Storey 2002.** *JRSS-B* 64:479–498 ([PDF](http://genomics.princeton.edu/storeylab/papers/directfdr.pdf); sections 3 and 5 read). For a fixed rejection region the FDR is estimated as $\hat \pi_0 m \gamma / R(\gamma)$: expected null rejections over all rejections. Our $SP$ is not this numerator: it comes from separate runs, each with its own cutoff, not from a fixed region.
  Methods are compared by power at the same estimated error, as in our power-against-error figure.
- **Storey 2007.** Optimal discovery procedure. *JRSS-B* 69:347–368 ([record](https://biostats.bepress.com/uwbiostat/paper259/); abstract). "Maximize the number of expected true positives for each fixed number of expected false positives": the target that $RP - SP$ estimates.
- **Kursa & Rudnicki 2010.** Boruta. *J. Stat. Softw.* 36(11) ([paper](https://www.jstatsoft.org/article/view/v036i11); section 2 read). Every attribute gets a "shadow" attribute, "obtained by shuffling values of the original attribute across objects"; real and shadow attributes go into one run, repeated with new shuffles. Not used in E27 since 2026-12-27, when the joint test was removed.
- **Elias & Gygi 2007; 2010** ([PMC2922680](https://pmc.ncbi.nlm.nih.gov/articles/PMC2922680)): target-decoy search in proteomics. *Not read* (the pages refuse automated reading).

*Power and its comparison*
- **Soneson & Robinson 2016.** iCOBRA. *Nat. Methods* 13:283 ([bioRxiv 033431](https://www.biorxiv.org/content/10.1101/033431v1.full); read in part). Observed TPR against observed FDR at adjusted p-value cutoffs, with the full curve over all cutoffs: the form of our power-against-error figure.
- **Benjamini & Liu 1999** and **Dudoit, Shaffer & Boldrick 2003** (average power): *not read* (no readable copy found); cited for the name only.

*Units*
- **Pfam coverage** ([Sci. Data 2024](https://doi.org/10.1038/s41597-024-03131-4); search summary): about 38% of the UHGP-50 gut protein clusters have a Pfam domain; among our tested genes, 67 to 69%.
- **Neighbouring genes** ([PMC3735515](https://pmc.ncbi.nlm.nih.gov/articles/PMC3735515); search summary): genes close together on a bacterial genome often share function and regulation (operons, "guilt by association"). Our windows are not operons.

## Pathway tests and hierarchies with overlapping groups (search 2026-12-24)
Question: how are pathways tested in microbiome studies, and can such a test be the parent of gene tests? *Read* = the relevant passages of the paper or code.

*How a pathway gets a value or a p-value*
- **HUMAnN 3** ([readme v3.9](https://github.com/biobakery/humann/blob/v3.9/readme.md), [modules.py](https://github.com/biobakery/humann/blob/v3.9/humann/quantify/modules.py); read). Pathway abundance is the harmonic mean of its required reactions, the maximum over alternative routes, after filling one gap. It is computed for the community and again per species; the community value is not the sum of the species values.
- **Wallen et al. 2022** (our WallenZD_2022, [PMC9663292](https://pmc.ncbi.nlm.nih.gov/articles/PMC9663292); passages read): 407 MetaCyc pathways tested one by one with MaAsLin2 and ANCOM-BC. KO groups were tested separately, not as children.
- **Anpan** ([PMC11741421](https://pmc.ncbi.nlm.nih.gov/articles/PMC11741421); pathway model read): log pathway abundance on log species abundance, with random intercepts and group effects per pathway, inside one species. Hits come from posterior intervals, not p-values; zeros are discarded.
- **Goeman & Bühlmann 2007** ([Bioinformatics 23:980](https://doi.org/10.1093/bioinformatics/btm051); search summary): self-contained against competitive tests of gene sets, see the entry above.
- **ReporterScore** ([CRAN](https://cran.r-project.org/package=ReporterScore); search summary): pathway score from the summed Z-scores of its KOs, standardised against random KOs, hence competitive.

*Hierarchies*
- **TreeBH, conditions on the parents** (Bogomolov et al. 2021, [arXiv 1705.07529](https://arxiv.org/abs/1705.07529); theorems read). It accepts "any collection of valid p-values for the hypotheses in the tree". Theorem 1: any valid p-values, under positive dependence across relatives. Theorem 3 (PRDS leaves only) needs parents that are monotone combinations of the children's p-values, which a pathway-abundance test is not. Theorem 4: arbitrary dependence, stricter levels.
- **DAGGER** (Ramdas, Chen, Wainwright & Jordan, [arXiv 1709.10250](https://arxiv.org/abs/1709.10250); section 3 read). FDR over all rejected nodes of a DAG; a node is tested only if all its parents are rejected; a shared child gives an equal part of its count to each parent.
- **Toy** (scratchpad; 100 against 100 samples, 10 genes per pathway, 2,000 runs, level 0.05): the abundance test beats Simes when all genes shift weakly the same way (0.65 against 0.56 at correlation 0.5) and misses one strong gene (0.09 against 1.00) and opposite shifts (0.10 against 1.00).

## Overlapping groups: from the tree to a DAG (search 2026-12-29, E28)
Question: which published procedures test a hierarchy in which a gene has several parents, and what do they guarantee? *Read* = the paper's own text, in the parts used.

- **Focused BH** (Katsevich, Sabatti & Bogomolov 2023, [arXiv 1809.01792](https://arxiv.org/abs/1809.01792); filters and Theorem 1 read). Largest $t$ with $m t / \lvert F(t) \rvert \le q$, where $F(t)$ is what the filter keeps of the hypotheses with $p \le t$.
  Theorem 1: FDR at most $q$ for a monotone filter and PRDS p-values. "The best pathway of every fixed group" is monotone, because the number of groups with a pathway below $t$ only grows with $t$ (*derived here*). The theorem covers the list of pathways, not the genes tested inside them afterwards.
- **DAGGER** (Ramdas, Chen, Wainwright & Jordan, [arXiv 1709.10250](https://arxiv.org/abs/1709.10250); read, and the [authors' code](https://github.com/Jianbo-Lab/DAGGER)). Goes down the DAG layer by layer; a node is tested only if *all* its parents are rejected. Our two-layer version has the same critical values as the code (compared by reading).
  Consequence for pathways: one unselected pathway blocks a gene, also when its other pathways have nothing to do with it.
- **Meijer & Goeman 2015** (*Biometrical J.* 57; search summary): a DAG procedure for GO that controls the FWER, with the "all parents" or the "any parent" rule. Stricter error rate than ours, not run.
- **Bogomolov & Nandi 2025** ([arXiv 2509.15444](https://arxiv.org/abs/2509.15444); search summary): weights in Focused BH, against its loss of power. Left for later.
- **p-filter with overlapping groups** (Ramdas, Barber, Wainwright & Jordan 2019, [arXiv 1703.06222](https://arxiv.org/abs/1703.06222)): *not read* (no readable copy), so not used as a baseline.
- **Not found:** a published guarantee for the gene list of TreeBH when genes are copied under each of their parents. Its error is therefore measured (E28, scenario A), not claimed.

*Data*
- **HUMAnN 3.9 pathway files** (`metacyc_reactions_level4ec_only.uniref.bz2`, `metacyc_pathways_structured_filtered_v24_subreactions`): reactions with their UniRef90 families, and pathways with their reactions, as HUMAnN uses by default. Our copy and its origin are in `cache/annotations/metacyc/`.
- **GSEABenchmarkeR** ([Bioconductor vignette](https://bioconductor.org/packages/GSEABenchmarkeR); read): 42 public human expression data sets, each with a disease and its target KEGG pathway (Tarca et al.). A possible example outside the microbiome.

## How signals are planted, and how many units differ in real data (search 2026-12-30, for E29)
Question: which share of the features, which strengths and which scenarios do published simulations use, and what do real studies report? *Read* = the paper's own text, in the parts used.

*Planted signals*
- **Wirbel et al. 2024** (entry above; read again): 10% of the features, random groups, scaling 2 and prevalence shift 0.2 as the single moderate setting; targets among all features or only low-abundance ones (75th percentile equal to 0).
- **MaAsLin 2** (Mallick et al. 2021, [PMC8714082](https://pmc.ncbi.nlm.nih.gov/articles/PMC8714082); read): 10% of the features, fold change 1, 2, 5, 10, then renormalized. **MaAsLin 3** ([PMC12982127](https://pmc.ncbi.nlm.nih.gov/articles/PMC12982127); read): 10% of the feature-metadata pairs, half of them negative.
- **Yang & Chen 2022** ([PMC9392415](https://pmc.ncbi.nlm.nih.gov/articles/PMC9392415); read): 5, 10 and 20% of the taxa, abundant or rare ones. **Cappellato et al. 2022** ([PMC9488820](https://pmc.ncbi.nlm.nih.gov/articles/PMC9488820); read): 5, 15 and 20%, fold change 2 to 5. **LinDA** (Zhou et al. 2022, [PMC9012043](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012043); read): 5 and 20%.
- **Not found:** a benchmark that plants whole pathways or Pfams in species-stratified tables.

*Real studies*
- **Thomas et al. 2019** ([PMC9533319](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533319); read): 173 of 590 pathways associated with colorectal cancer (136 higher in cases, 37 in controls), meta-analysis.
- **Wirbel et al. 2019** ([PMC7984229](https://pmc.ncbi.nlm.nih.gov/articles/PMC7984229); read): 94 of 849 species at FDR 0.005, meta-analysis of eight studies.
- **Morgan et al. 2012** ([PMC3506950](https://pmc.ncbi.nlm.nih.gov/articles/PMC3506950); read): in inflammatory bowel disease 12% of the pathways change, against 2% of the genera.
- **Piccinno et al. 2025** ([PMC12283368](https://pmc.ncbi.nlm.nih.gov/articles/PMC12283368); read): in 62 of 179 species, strains carry at least one gene family more or less often in colorectal cancer, typically without a change of the species. The reason for the scenario "strain change".
- **FishTaco** (Manor & Borenstein 2017, [PMC5316541](https://pmc.ncbi.nlm.nih.gov/articles/PMC5316541); read): several taxa drive a functional shift while others attenuate it. The reason for the scenario "mixed copies".
- **Our 12 cohorts** (exploratory look, `outputs/3_test/looks/2026-12-30_real_signal/`): share of units rejected by BH at 0.10 in the published tables, median over cohorts: species 21%, pathways 14%, Pfams 24%; range 0 to 92%.

## Combining p-values: Cauchy and partial conjunction (search 2026-12-30, for E29)
- **Cauchy combination test** (Liu & Xie 2020, *JASA* 115, [arXiv 1808.09011](https://arxiv.org/abs/1808.09011); **ACAT**, Liu et al. 2019, entry above). Used here for TreeBH-CCT. The authors' [ACAT code](https://github.com/yaowuliu/ACAT/blob/master/R/ACAT.R) (read) only warns about p-values of exactly 1; [STAAR's CCT](https://github.com/xihaoli/STAAR/blob/master/R/CCT.R) (read) returns 1 for the whole set.
- **Truncated Cauchy** (Fang, Chang, Park & Tseng 2023, *Statistica Sinica* 33, [arXiv 2103.12967](https://arxiv.org/abs/2103.12967); section 2.2 read). P-values above $1 - \delta$ count as $1 - \delta$, for example $\delta = 0.01$. Its null law is no longer the standard Cauchy; they use a limit theorem or importance sampling. We use $\delta = \min(0.01, 1/n)$ with the standard law instead (*ours*, checked by simulation).
- **Positive Cauchy** ([arXiv 2410.10345](https://arxiv.org/abs/2410.10345); read in part): another answer to large p-values, not used.
- **Partial conjunction with Simes** (Benjamini & Heller 2008, *Biometrics* 64; formula read in [arXiv 2105.09032](https://arxiv.org/abs/2105.09032), sections 1 and 2): apply the combination to the $m - u + 1$ largest p-values. The same paper studies when BH over such p-values controls the FDR.
- **Not found:** a published rule for choosing $u$ as a share of the genes of a species, pathway or Pfam.
