# Notation (shared by all stage docs)

## Data
- Samples $i = 1, \dots, n$, with binary target $y_i \in \{0, 1\}$ (control, disease).
- Features $j = 1, \dots, d$: the (bacterium, gene) cells kept by the prevalence filter. A
  feature has bacterium $b(j)$ and gene $g(j)$, a UniRef90 family.
- $x_j \in \mathbb{R}^n$: the raw relative abundance of feature $j$ in every sample, used unchanged.
- $\delta_j \in \{0, 1\}^n$: its detections, $\delta_{ij} = 1$ if $x_{ij} > 0$.
- Prevalence filter: keep feature $j$ if $\sum_i \delta_{ij} \ge \max\left( 5, \lceil 0.05 n \rceil \right)$.
- $p$ is reserved for p-values and probabilities, never for the number of features.

## Partitions and cluster features
- A partition assigns every feature to a cluster $c(j) \in \{1, \dots, m\}$. Cluster $C_k$ is
  the set of features with $c(j) = k$; it is a singleton if $|C_k| = 1$.
- $z_k \in \mathbb{R}^n$: the cluster feature that represents $C_k$ in the later stages. It
  is produced by an aggregation.
- A partition with several levels is nested: each cluster of a finer level lies inside
  one cluster of the level above it.

## Correlations
- $\rho(u, v)$: Spearman correlation, the Pearson correlation of average ranks (ties share
  their mean rank).
- $\phi(u, v)$: phi coefficient, the Pearson correlation of two binary vectors. On 0/1
  vectors it equals Spearman.
- $\rho_{kl} = \rho(z_k, z_l)$: the correlation between two cluster features.
- $\mathrm{NNR}(S)$: nearest-neighbour redundancy of a chosen set $S$ of $K$ cluster features,
  $\frac{1}{K} \sum_{k \in S} \max_{l \in S, l \neq k} \rho_{kl}^2$ (Top-K and discoveries).

## Merge levels (within-bacterium agglomeration)
- $r$: merge level; two single features merge iff $\left| \rho \right| \ge r$.
- $M_j$: the largest $\left| \rho \right|$ of feature $j$ with a partner of its bacterium after
  shuffling every feature's samples independently.
- $r_b$, $r_D$: the $1 - \alpha$ quantiles of $M_j$ within bacterium $b$ and over the whole cohort
  (adaptive and fitted-fixed rules); $\alpha$ is the share of features allowed a chance partner above
  the level. These are scalars, unlike the rank vectors $r_j$ of stage 1.

## Feature-outcome dependence (stage 2)
- $n_1$, $n_0$: the numbers of cases ($y_i = 1$) and controls.
- $F_{k1}$, $F_{k0}$: the distribution of $z_k$ among cases and among controls; hats mark their empirical
  versions. A statistic that depends only on $(F_{k1}, F_{k0})$ does not depend on the share of cases.
- $\pi_{k1}$, $\pi_{k0}$: the prevalence of $z_k$ (share with $z_k > 0$) among cases and among controls.
- $s_k$: a per-feature effect statistic of $z_k$ against $y$; $s_k^{(b)}$ is the same on the $b$-th label
  permutation, $b = 1, \dots, B$.
- Feature set: the $m$ columns $z_1, \dots, z_m$ one clustering method produces in one cohort.
- $R_i$: the rank of $y_i$, $\#\{ j : y_j \le y_i \}$ (FOCI). $N(i)$, $M(i)$: nearest neighbours of sample $i$
  (stage 2 doc, FOCI).
- $\Delta$, $C(q)$, $1 - \hat\pi_0$: signal density, concentration and non-null share of a feature set
  (`docs/stages/2_selection.md`).
- $D$: the diagonal matrix of inverse training SDs of the columns (the scaling of the logistic model);
  $K = Z D^2 Z^\top + 1 1^\top$ is the model's kernel.
- $\mathrm{rel}(k) = \left| \rho(z_k, y) \right|$ and $\mathrm{red}(k, s) = \left| \rho(z_k, z_s) \right|$:
  relevance and redundancy in mRMR (stage 2 doc, E18).
- $\hat\pi_1 = 1 - \hat\pi_0$ of held-out p-values: the replication rate of a set of discoveries
  (`docs/stages/3_test.md`).
- $T_f$, $V_f$: the training and test rows of outer fold $f$ (E19). $\mu_k(T)$: a per-column metric of $z_k$
  against $y$ on the rows $T$.
- $\hat d_k = \hat A_k - 1/2$: the signed AUROC deviation. $\hat I_k$: the balanced information of the zero / low /
  high bins (plug-in); $\tilde I_k = \hat I_k - \sum_b h(c_{kb})$ its centred version, with $c_{kb}$ the rows in bin
  $b$ and $h(c)$ the expected term of a bin with $c$ rows under label permutations (stage 2 doc, E19).
- $S_{f,K}$: the training Top-K of a metric in fold $f$. $H_{f,K}$: the mean held-out value of its columns;
  $\bar H_K$: the mean of $H_{f,K}$ over the outer folds (the CV score).
- $R_b$: the number of discoveries of a pipeline on label permutation $b$; $\hat P_c$: the share of the $B$
  permutations of cohort $c$ with $R_b \ge 1$ (the FDR under the global null, E20a).
- $\kappa(t)$: the tail calibration of null p-values, observed over expected counts at or below $t$
  (`docs/stages/3_test.md`, E20a). $H_m = \sum_{i=1}^{m} 1/i$: the BY factor.
- $N_b(t)$: the null p-values at or below $t$ on permutation $b$ (`docs/stages/3_test.md`, E20a).
- $V_b$: false discoveries on permutation $b$ ($= R_b$ under the global null); $V^{\mathrm{raw}}_b$: the raw features
  inside them; $p$: raw features after the prevalence filter.
- $L_c$: the mean of $V^{\mathrm{raw}}_b / p$ over the permutations of cohort $c$ with $R_b \ge 1$ (how large false
  rejections are when they happen); the mean false-rejection share is $\hat P_c \, L_c$ (E20a).
- Grouped testing (`docs/stages/3_test.md`, E20b): $s_k$, the number of genes in cluster $C_k$ (in this section only, not
  the effect statistic of stage 2); $P_k$, its Simes p-value; $R$, the number of clusters (TreeBH) or bacteria (TreeBH
  2-level) selected at the top; $r_k$, the genes kept in $C_k$; $h = 1, \dots, M$, the bacteria; $m_h$, the clusters of
  bacterium $h$; $Q_h$, its Simes p-value over its clusters; $R_h$, its selected clusters; $B_0$, the mean number of false discoveries given
  at least one, for independent genes (the unit of the burst size).
- Focused BH (`docs/stages/3_test.md`, E21): $N_{\mathrm{c}}(t)$, the number of clusters with at least one gene at $p_j \le t$;
  $\bar N_{\mathrm{c}}(t)$, its mean over the shuffled labels; lead gene of a cluster: its gene with the smallest p-value.
- Exact tests (`docs/stages/3_test.md`): $\nu_k$, the number of non-zero samples of $z_k$ (`s` in code);
  $\nu_{\max} = 200$, the largest $\nu_k$ with an exact p-value; $J_k$, the cases among the non-zero samples;
  $Q_k$, the sum of their ranks within the non-zeros; $\eta_\nu(a)$, the hypergeometric law of $J_k$;
  $N_\nu(a, v)$, the number of $a$-subsets of $\{1, \dots, \nu\}$ with sum $v$; $W_k$, the Mann-Whitney case rank
  sum; $p_{1k}$, $p_{2k}$, $G_k$: presence and abundance p-values of the two-part test and their combination.
- Power across cohorts (`docs/stages/3_test.md`, E23 and E24): $n_g$, the number of reference cohorts that test gene $g$; $T_g$ and
  $P_g$, its Fisher statistic and partial conjunction p-value (E24); $S_g$ and $F_g$, its selection and filtering
  statistics, and $\gamma$, the AdaFilter cut (E23); $T$, the true genes of a left-out cohort;
  $D$, the discoveries of a method; $\hat F$, the estimated share of them that does not repeat.
- Error at several levels (`docs/stages/3_test.md`, E25): $s$, a level, i.e. a partition of the genes into units fixed without the tested data (in this
  section only, not the effect statistic); $r$, the smallest correlation inside a unit in the reference cohort; $R$, the reported genes and $V$ the false ones
  among them; $R_s$, $V_s$, the reported and the false units; $\mathrm{FDP}_s$, $\mathrm{FDR}_s$, their ratio and its mean; $\lvert R \rvert / R_s$, the redundancy
  (reported genes per reported unit); $\pi_u$, the chance that a null unit is reported; $h_u$, the shuffles in which unit $u$ is reported; $\hat V_s$, an estimate of $V_s$.
- New methods for the error at every level (`docs/stages/3_test.md`, E26): $W_i$, the realised shift of species $i$, and $b_g$, the loading of gene $g$ on it; $s_g$, how far the
  gene goes beyond the shift, and $\tilde p_g$, its p-value; $x_g$, the evidence a tree runs on ($p_g$ or $\tilde p_g$); $K_i$ and $U_i$, the genes and SAL clusters reported in species $i$;
  $n_C$ and $P_C$, the size and Simes p-value of cluster $C$; $\hat \pi_i$, the estimated share of null genes; $a$, the level of a tree; $V_b(a)$, its reports under shuffle $b$.
- One combined comparison (`docs/stages/3_test.md`, E27): $T_s$, the true units of level $s$; $F_s$, those in which a true gene is reported; $RP_s$ and $SP_s$, the units reported with the real labels
  and with shuffled labels alone; $\hat e_s = SP_s / RP_s$, their ratio (not an FDR estimate); $\beta$, the error that RSP tolerates; $\widehat{TD}_s$, the estimated number of true discoveries.
- Overlapping groups (`docs/stages/3_test.md`, E28): $a = 1, \dots, m$, the pathways; $L$, the genes with a pathway; $n_a$, the genes of pathway $a$; $k_g$, the pathways of gene $g$; copy, one (gene, pathway) pair;
  $Q_a$, the Simes p-value of pathway $a$; pathway group, a fixed set of pathways with many genes in common; $N(t)$, the groups with a pathway at $Q_a \le t$; $\ell_a$, the effective number of genes of $a$ in DAGGER; $R_1$, the pathways DAGGER rejects.
- Discovery levels (`docs/stages/3_test.md`, E29): $u = 1, \dots, m$, the units (species, pathways or Pfams) of a discovery level; $G_u$ and $n_u$, the tested genes of a unit and their number; copy, the part of a unit
  in one species; $Q_u$, the Simes p-value of a unit; $H_u^{flat}$ and $H_u^{tree}$, the null hypotheses about its total and about its genes; $H_n$, the sum of $1/k$ for $k \le n$; $T$, the planted units (targets);
  $R_T$, $R_L$, $R_0$, the reported targets, linked and untouched units.

## Fitting rule
Stages 1 and 2 never use $y$, except where a stage doc says so. Everything is fitted on the
training rows of a fold, or on all samples in the full-data scope.
