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
