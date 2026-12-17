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
