# Stage 1: Clustering

Reduce the $d$ features to $m$ cluster features $z_1, \dots, z_m$, one per cluster.
Notation: [notation.md](notation.md). The stage never uses $y$.

## 1. Methods
A **clustering method** is a **partition** procedure (which features form a cluster) followed by an
**aggregation** (how a cluster becomes one feature).

### Partitions
**Identity.** Every feature is its own cluster: $c(j) = j$ and $m = d$. This is the raw reference.

**Bacteria collapse.** One cluster per bacterium: $c(j) = b(j)$.

**Gene collapse.** One cluster per gene, across bacteria: $c(j) = g(j)$.

**Bernoulli-join.** Features are joined when their detection patterns are strongly correlated.
- Build the graph $G_t$ that connects features $j$ and $l$ when $\left| \phi(\delta_j, \delta_l) \right| \ge t$,
  with edge weight $\left| \phi(\delta_j, \delta_l) \right|$. The weight uses the absolute value, so
  strongly anti-correlated features are joined too. We use $t = 0.7$.
- The clusters are the Leiden modularity communities of $G_t$ (resolution 1).
- Features without an edge are singletons.
- If $G_t$ exceeds 500M edges, $t$ is raised in steps of 0.05. This is a memory limit, not a
  modelling choice.

**Bernoulli-join - bacteria.** The Bernoulli-join at $t = 0.7$, using only the edges with
$b(j) = b(l)$. Its clusters are gene modules that are co-detected within one bacterium.

**Signed Bernoulli-join - bacteria (E18).** Bernoulli-join - bacteria on the positive edges only,
$\phi(\delta_j, \delta_l) \ge t$. Genes that replace each other (anti-co-detected, $\phi \le -t$) are never joined,
so the mean of a cluster does not mix opposite detection patterns. The unsigned version is justified only for data
where such edges are rare; the signed version needs no such assumption. Its labels are cached under their own key.

**Block co-clustering.** A cluster is a (bacteria group, gene group) block.
- **Bacteria groups.** Average-linkage clustering of the bacteria with distance
  $1 - \rho$. Each bacterium is represented by the mean of its features. The tree is cut
  at height 0.3.
- **Gene groups.** The Bernoulli-join at $t = 0.7$ on gene detections. A gene is detected
  in a sample if any of its features is.
- Only (bacteria group, gene group) pairs that exist as features become clusters.

**Within-bacterium agglomeration: common setup** (for the two methods below).
- Each bacterium's features $F_b = \{ j : b(j) = b \}$ are clustered separately, so features
  of different bacteria never share a cluster.
- For each feature, $r_j \in \mathbb{R}^n$ is its standardized average ranks: its abundances
  across the $n$ fitting samples, ranked, centered and scaled. With $u_j = r_j / \sqrt{n}$, the
  Spearman correlation is $\rho(x_j, x_l) = u_j^\top u_l$, used for all pairs within the bacterium.
- Features with constant abundance across the fitting samples stay singletons.
- The merge level $r$ is calibrated so that two single features merge iff $\left| \rho \right| \ge r$.
  Four rules set it, and each gives its own partition (E9; E6 used the nested levels 0.5, 0.7, 0.9):
  - **fixed 0.5:** $r = 0.5$ for every bacterium.
  - **Shuffle levels.**
    - Shuffle each feature's fitting samples independently, then let $M_j$ be the largest
      $\left| \rho \right|$ of feature $j$ with any partner of its bacterium.
    - A small bacterium pools up to 50 shuffles, so that its quantile rests on at least 1,000 maxima.
    - Only the fitting rows are used, so in CV the levels are fitted per training fold.
  - **adaptive:** $r_b$ is the $1 - \alpha$ quantile of $M_j$ over $j \in F_b$.
  - **fitted-fixed:** $r_D$ is the $1 - \alpha$ quantile of $M_j$ over all features of the cohort (first
    shuffle).
  - **adaptive-floor:** $\max(r_b, r_D)$, so a bacterium is cut at least as strictly as with fitted-fixed.
  - $\alpha = 0.05$. Ward ρ² and PC1 ρ² use the same shuffles (seed 42), so they get the same levels.

**Ward ρ² - bacteria.** Ward's method on squared correlations. Each feature is mapped to
$\Phi_j = u_j u_j^\top$; the squared distance between two maps ignores the sign of $\rho$:

$$
\left\| \Phi_j - \Phi_l \right\|_F^2 = 2 \left( 1 - \rho_{jl}^2 \right)
$$

Ward merges, at each step, the two clusters whose union increases the within-cluster sum of
squares least. Around the mean map $\bar{\Phi}_A$, this increase is:

$$
\Delta(A, B) = \frac{|A| |B|}{|A| + |B|} \left\| \bar{\Phi}_A - \bar{\Phi}_B \right\|_F^2
$$

- Level $r$ cuts the tree where $\Delta \le 1 - r^2$. Two single features merge iff
  $|\rho| \ge r$; larger clusters merge more reluctantly.

**PC1 ρ² - bacteria.** A scalable ClustOfVar (clustering of variables around latent
components). A cluster's homogeneity is the variance its first principal component explains,
the top eigenvalue of its correlation matrix:

$$
H(A) = \mu_1(A) = \sum_{j \in A} \rho\left( x_j, \mathrm{PC1}_A \right)^2
$$

The greedy merging joins the pair that gives up the least homogeneity:

$$
L(A, B) = H(A) + H(B) - H(A \cup B)
$$

- For two single features, $L = 1 - |\rho_{jl}|$, so level $r$ is the partition at the first
  time the cheapest merge loses more than $1 - r$.
- **Two approximations make it scale** (validated against exact ClustOfVar in E7b, ARI ≥ 0.97):
  - **Candidates.** Clusters may merge only if one contains one of the 50 nearest neighbours
    (by $\rho^2$) of a feature in the other.
  - **PC1 summaries.** A cluster keeps only its top eigenvalue $\mu_A$ and PC1 direction
    $v_A$. The merged eigenvalue is estimated as the top eigenvalue of
    $\mu_A v_A v_A^\top + \mu_B v_B v_B^\top$. This estimate is never above the exact value,
    so the method never merges more than exact ClustOfVar would.

**Size consistency (derived here, 2026-12-01).** Both costs grow with cluster size, while $r$ is
calibrated on two single features. Ward's $\Delta$ carries the factor $|A||B| / (|A| + |B|)$, and
$L$ sums over the members. So two large clusters stay apart even when their cluster features are
nearly collinear: on QinJ_2012, every same-bacterium pair of Ward or PC1 discoveries with $\rho^2 > 0.5$
lies above the cut (research log, 2026-12-01). E11 tests four size-consistent variants at the
fitted-fixed level $r_D$, all calibrated so that two single features still merge iff $|\rho| \ge r$:
- **Average ρ² - bacteria** (average linkage, UPGMA, on $1 - \rho^2$): $A$ and $B$ merge iff the mean
  $\rho^2$ between their members is at least $r^2$. Average linkage is reducible, so the in-place
  nearest-neighbour chain gives the exact tree, at Ward's time and memory.

$$
\frac{1}{|A| |B|} \sum_{j \in A} \sum_{l \in B} \rho_{jl}^2 \ge r^2
$$

  **Signed variant** (E16, `SignedAverageLinkage`; the default stage 1 procedure from 2026-12-07, at r = 0.7): the same with the distance $1 - \rho \lvert \rho \rvert$, so that
  $A$ and $B$ merge iff the mean of $\mathrm{sign}(\rho_{jl}) \rho_{jl}^2$ is at least $r^2$. It equals the unsigned rule
  when every pair is positive; an anticorrelated pair counts against merging, so the mean of a cluster's members does
  not cancel. The Lance–Williams update is exact for the mean of any pairwise quantity, so time and memory are the same.

- **PC1-corr ρ² - bacteria:** PC1 with the cost $1 - |v_A^\top v_B|$, i.e. the clusters merge iff
  their PC1 scores correlate at $|\rho| \ge r$. Candidates and summaries are as above. This cost can
  drop after a merge, so the method is run at one level. Dropped from E11 (2026-12-02): started from
  single features, it chains whole bacteria into one cluster (99% of JoS_2022's largest bacterium at
  $r = 0.464$), because a large cluster's PC1 tracks the bacterium's abundance, which correlates above
  $r$ with most of its genes.
- **Ward ρ² + merge - bacteria** and **PC1 ρ² + merge - bacteria:** a second pass over the cached
  fitted-fixed clusters of Ward or PC1. Each cluster starts from its exact top eigenvalue and PC1
  direction, and the PC1-corr merging runs on the clusters, with 50 nearest clusters as candidates.

**Random control.** The Bernoulli-join labels, shuffled across features with one seeded
permutation (seed 42). It keeps the Bernoulli-join cluster sizes but gives random members, so
it shows what the metrics give for a partition of the same shape with no structure.

### Aggregations
**Mean** (the default from 2026-12-06, E14). The average abundance of the members.

$$
z_k = \frac{1}{|C_k|} \sum_{j \in C_k} x_j
$$

**Detected fraction.** The share of members detected in each sample.

$$
z_k = \frac{1}{|C_k|} \sum_{j \in C_k} \delta_j
$$

**Medoid.** The most central member: the one with the largest total $|\rho|$ to the other members, computed exactly.

$$
z_k = x_{j^*}, \qquad j^* = \arg\max_{j \in C_k} \sum_{l \in C_k} \left| \rho(x_j, x_l) \right|
$$

Cluster features that are constant on the fitting rows are dropped, so $m$ counts the remaining ones.

## 2. Metrics
All are label-free and computed on all samples, once per partition (and aggregation where it matters).

**Compression** (partition): the number of tested features per raw feature. $m = d$ means no reduction; lower means fewer tests.

$$
\mathrm{compression} = \frac{m}{d}
$$

**Redundancy reduction** (partition and aggregation): the share of the raw features' excess
dependence that the cluster features remove. It is built from λ, the mean pairwise
independence statistic $(n-1)\rho^2$ over all pairs of a set of features:

$$
\lambda = \frac{2(n-1)}{m(m-1)} \sum_{k<l} \rho_{kl}^2
$$

- **λ anchor:** under independence $E[\rho_{kl}^2] = 1/(n-1)$ exactly, so λ = 1 means "as
  independent as chance". For $m \gg n$, λ = 1 is also the lowest value any set of features can reach.
- **λ alone is not comparable across datasets:** $\lambda - 1$ grows with $n$. It is $n - 1$
  times the bias-corrected mean $\rho^2$, an effect size on the $\rho^2$ scale.

The redundancy reduction compares the cluster features' λ with the raw features' λ
(Identity) of the same dataset, so the $n - 1$ cancels:

$$
\mathrm{RR} = 1 - \frac{\lambda - 1}{\lambda_{\mathrm{Identity}} - 1}
$$

- **Reading:** RR = 0.6 means the clustering removes 60% of the raw excess squared
  correlation. 1 = cluster features at chance level, 0 = no reduction, below 0 = more
  redundant than the raw features. Higher is better.
- **Range:** at most about 1 (slightly above only when $m < n$), with no lower bound.
- **Still per pair:** λ averages over pairs, so partitions with very different $m$ are
  compared per pair of cluster features.
- **Computation:** exact, through the $n \times n$ Gram matrix of the ranks.

**Fidelity** (partition and aggregation): the mean share of a raw feature's rank variance
that its own cluster feature explains, over all $d$ features, singletons included. Higher is
better; 1 means every feature equals its cluster feature.

$$
\mathrm{fidelity} = \frac{1}{d} \sum_{j=1}^{d} \rho\left( x_j, z_{c(j)} \right)^2
$$

Under mean and medoid, a singleton scores exactly 1. Under detected fraction it scores below 1.
A feature whose cluster feature was dropped (constant) scores 0, because nothing represents it.

**GO lift** (partition, revised 2026-12-01): how much more similar in function a clustered feature is to its
cluster-mates than to random features. 1 means random; higher is better.
- **Annotation.** $\Gamma(g)$ is the set of GO terms of gene $g$: its direct UniRef90 → GO terms (HUMAnN map),
  propagated to all their ancestors (is_a, part_of) in the GO ontology (go-basic.obo, release 2026-07-26).
  Biological process and molecular function terms are pooled; cellular component terms (a location, not a
  function) are left out. Genes without such a term are unannotated. Pooling two branches departs from the
  per-branch convention of the GO similarity tools; it keeps one number with about half of the features
  annotated (BP alone: about 28%).
- **Gene similarity: simGIC** (Pesquita et al. 2008). Each term has the information content
  $\mathrm{IC}(t) = -\ln p_t$, where $p_t$ is the share of the cohort's annotated genes that carry $t$, so
  generic terms count little:

$$
s(g, h) = \frac{\sum_{t \in \Gamma(g) \cap \Gamma(h)} \mathrm{IC}(t)}{\sum_{t \in \Gamma(g) \cup \Gamma(h)} \mathrm{IC}(t)}
$$

- **Scored features.** A cluster is scored if its annotated members have at least two different genes. $F$ is
  the set of annotated features in scored clusters, and $m_j$ is feature $j$'s mean $s$ to its valid
  cluster-mates (annotated members with a different gene). The null $c_0$ is the mean $s$ of random feature
  pairs with different annotated genes.

$$
\mathrm{lift} = \frac{1}{c_0} \cdot \frac{1}{\lvert F \rvert} \sum_{j \in F} m_j
$$

- **Feature weighting.** Every scored feature counts once, as in fidelity. Averaging over clusters instead
  (the earlier definition, and the BHI of Datta & Datta 2006) let a few small coherent clusters dominate while
  most features sat in large clusters of chance-level coherence (2026-12-01 audit). With equal numbers of
  valid mates per member (always within one bacterium) the lift equals the cluster coherences weighted by
  their annotated member counts.
- **Estimation.** $10^6$ features are drawn uniformly from $F$, each with one valid cluster-mate drawn
  uniformly; the null uses $10^6$ random pairs (seed 42). On FengQ_2015 the lift varies by SD 0.003 between
  seeds.
- **Companion: GO coverage**, the share of annotated features in $F$. A partition that clusters only a few,
  coherent features scores high with coverage near 0, so the two are read together.
- **Caveat (composition).** The null is the same for every partition, so a partition that clusters an
  unusually richly annotated subset gets a lift above 1 even with random members (behaviour test S5: 2.4).
  For the real partitions this effect is 1–1.2% at most (FengQ_2015, WirbelJ_2018).

### Similarity within and between clusters, without a cluster feature (E22)
Genes are now tested one by one, so these two metrics use the genes themselves (`cluster_similarity`). Write
$\bar\rho^2(A, B)$ for the mean of $\rho(x_j, x_l)^2$ over all $j \in A$ and $l \in B$, self-pairs included when $A = B$, and
$c = 1 / (n - 1)$ for its chance value.

**Within-cluster similarity** (partition): the mean $\rho^2$ of a gene with the genes of its own cluster. 1 = only copies; a singleton
scores 1, so it is read together with compression. Every SAL cluster has a mean signed $\rho^2$ of at least $r^2$ by construction.

$$
W = \frac{1}{d} \sum_{k=1}^{m} \lvert C_k \rvert \, \bar\rho^2(C_k, C_k)
$$

**Between-cluster similarity** (partition): the adjusted RV coefficient of two clusters (Escoufier 1973; Mayer et al. 2011), averaged over all
pairs of clusters with weights $\lvert C_k \rvert \lvert C_l \rvert$. So every pair of genes in different clusters counts equally, as every
gene does in $W$. 0 = chance, 1 = the clusters carry the same signal; lower is better.

$$
\mathrm{RV}_{\mathrm{adj}}(A, B) = \frac{\bar\rho^2(A, B) - c}{\sqrt{(\bar\rho^2(A, A) - c)(\bar\rho^2(B, B) - c)}}
$$

- **Computation:** exact, through $n \times n$ matrices, never a gene-by-gene matrix.
- **Use only at equal $W$,** against SAL cut at several levels $r$. Merging never raises $W$, and it divides the RV by a smaller within similarity, so
  on the 15 cohorts the weighted RV rises as clusters get coarser, and Identity is best on both metrics (E22). It does not measure how much redundancy a
  clustering removes and cannot choose $r$.
- **Weights.** Unweighted, every pair of clusters counts equally, so the many single-gene clusters dominate the mean (68–95% of the SAL and SBJ
  clusters in NielsenHB_2014_unique and RubelMA_2020). The unweighted mean is in the table; it falls as clusters get coarser.
- **Without $c$** (plain RV) the coefficient is biased upwards for large loose clusters and small $n$; it is not used.
- **Caveat (behaviour test).** In small, loose clusters the self-pairs weigh more and RV understates how similar two clusters are;
  singletons are the extreme. The weights limit this for the clusterings, but not for Identity, whose RV is not a baseline for them.

### Summary
| Metric | Depends on | Range | Best |
|---|---|---|---|
| Compression | Partition | (0, 1] | Lower (trade-off with fidelity) |
| Redundancy reduction | Partition, aggregation | ≤ about 1 | 1 |
| Fidelity | Partition, aggregation | [0, 1] | 1 |
| GO lift | Partition | ≥ 0 (1 = random) | Higher, with its GO coverage |
| Within-cluster similarity | Partition | (0, 1] | 1 (trade-off with RV) |
| Adjusted RV between clusters | Partition | about 0 to 1 (0 = chance) | 0 |

**Caveat on λ (2026-11-25).** On synthetic blocks λ and fidelity behave as expected, except under
a strong global factor, where averaging amplifies the shared factor and λ penalizes aggregation
itself ([notebooks/01_clustering_metric_validation.ipynb](../../notebooks/01_clustering_metric_validation.ipynb)).
The redundancy reduction inherits this: a collapse can score below 0 for this reason.
Projecting out the top principal components is an open fix; it would change only how λ is
computed, not the partitions.
