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
- Three nested levels are set by $r \in \{0.5, 0.7, 0.9\}$, coarse to fine. Each is calibrated
  so that two single features merge iff $\left| \rho \right| \ge r$.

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

**Random control.** The Bernoulli-join labels, shuffled across features with one seeded
permutation (seed 42). It keeps the Bernoulli-join cluster sizes but gives random members, so
it shows what the metrics give for a partition of the same shape with no structure.

### Aggregations
**Mean.** The average abundance of the members.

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
All five are label-free and computed on all samples, once per partition (and aggregation where it matters).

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

**Genus purity** (partition): the share of features in non-singleton clusters whose cluster
is taxonomically pure. Higher is better.
- A cluster is **pure** if all its members come from one bacterium, or from bacteria of one
  known genus (MetaPhlAn taxonomy).
- An unknown genus never matches another bacterium.
- **Singletons are excluded** because they involve no merge. Including them would add the
  share of singleton features and reward leaving features unmerged. Fidelity includes
  singletons on purpose, because it measures the representation of every feature.

**GO lift** (partition): how much more functionally coherent the clusters are than random
feature pairs. 1 means random; higher is better.
- Let $\Gamma(g)$ be the GO terms of gene $g$, from the direct UniRef90 map only. Genes
  without a direct annotation are left out.
- **Coherence of a set of pairs:** the mean Jaccard similarity of their GO term sets.

$$
J(g, h) = \frac{\left| \Gamma(g) \cap \Gamma(h) \right|}{\left| \Gamma(g) \cup \Gamma(h) \right|}
$$

- **Partition coherence:** in each cluster with at least two different annotated genes, sample
  up to 200 member pairs with different genes and average their $J$. Then average over these
  clusters. Most clusters have fewer than 200 possible pairs, so this is close to exact.
- **Null coherence:** the mean $J$ of $10^6$ random feature pairs with different annotated
  genes, computed once per dataset. It is the expected coherence of a random partition, but
  much less noisy than scoring one random partition.

$$
\mathrm{lift} = \frac{\mathrm{coherence}(\mathrm{partition})}{\mathrm{coherence}(\mathrm{random\ pairs})}
$$

Sampling uses seed 42. On JoS_2022 the lift varies by about 0.2% between seeds.

### Summary
| Metric | Depends on | Range | Best |
|---|---|---|---|
| Compression | Partition | (0, 1] | Lower (trade-off with fidelity) |
| Redundancy reduction | Partition, aggregation | ≤ about 1 | 1 |
| Fidelity | Partition, aggregation | [0, 1] | 1 |
| Genus purity | Partition | [0, 1] | 1 |
| GO lift | Partition | ≥ 0 | Higher |

**Caveat on λ (2026-11-25).** On synthetic blocks λ and fidelity behave as expected, except under
a strong global factor, where averaging amplifies the shared factor and λ penalizes aggregation
itself ([notebooks/01_clustering_metric_validation.ipynb](../../notebooks/01_clustering_metric_validation.ipynb)).
The redundancy reduction inherits this: a collapse can score below 0 for this reason.
Projecting out the top principal components is an open fix; it would change only how λ is
computed, not the partitions.
