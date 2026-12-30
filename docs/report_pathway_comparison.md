# From species to pathways: testing groups that overlap (E28)

**Answer.** The method extends to pathways, where a gene can have several parents. Two versions are worth keeping, both without SAL:
- **To report pathways: Focused BH.** It lists one pathway per group of similar pathways, with a pathway FDR of 0.02. With planted signal it finds nearly as many true groups as TreeBH (power 0.58 against 0.60).
- **To report genes: TreeBH.** It finds more genes. At the same counted FDR the two find equally many.

SAL costs power here, as it did for species. DAGGER, the published method for such hierarchies, finds almost nothing on real disease labels.

The study is descriptive. All cohorts had been used before, so nothing here is a confirmation.

## The method
Each gene is *copied* under each of its pathways. The overlapping hierarchy becomes a tree, and TreeBH runs on it as before. A gene is reported if one of its copies is.

Pathways that share most of their genes would be reported together. We therefore put them into fixed *pathway groups* before testing (mean Jaccard index of at least 0.5; about 880 pathways form about 400 groups). **Focused BH** keeps only the best pathway of each group, and accounts for this while it chooses the cutoff.

If every gene has one species and every species is its own group, this is exactly the earlier method: it returns the saved lists of E27.

## What was compared
Mann-Whitney p-values and cohorts are those of E27. The pathways come from MetaCyc. Only the 7 to 10% of tested genes with a pathway are used, by every method. The nominal level is $q = 0.10$.

| Method | How it works |
|---|---|
| BH | genes only; a pathway counts as reported if one of its genes is |
| BH + 10% filter | keeps pathways in which BH reports at least 10% of the genes |
| TreeBH | pathway → gene, on copies |
| Focused BH | the same, one pathway per group |
| TreeBH + SAL, Focused BH + SAL | with correlation clusters inside each pathway |
| DAGGER | pathway → gene; tests a gene only if *all* its pathways are selected |

| Scenario | Data | What it gives |
|---|---|---|
| A. Planted signal | shuffled labels, signal added to 10 pathways; 15 cohorts, 999 shuffles | FDR and power, counted |
| B. Real against shuffled | real labels, and shuffled labels alone; 17 cohorts | number of reported units |
| C. Leave one cohort out | genes that replicate in the other cohorts; 5 colorectal cancer cohorts | power; share of unconfirmed genes |

A pathway is truly associated if it holds an associated gene.

## Results

| Method | A: gene FDR (highest) | A: gene power | A: pathway FDR (highest) | A: group power | B: pathways / groups | C: gene power | C: unconfirmed |
|---|---|---|---|---|---|---|---|
| BH | 0.07 (0.08) | 0.29 | **0.17** (**0.43**) | 0.64 | 752 / 333 | 0.59 | 0.89 |
| BH + 10% filter | 0.02 (0.03) | 0.12 | 0.02 (0.03) | 0.15 | 468 / 221 | 0.45 | 0.83 |
| TreeBH | 0.06 (0.10) | 0.32 | 0.05 (0.05) | 0.60 | 690 / 314 | 0.56 | 0.88 |
| TreeBH + SAL | 0.06 (**0.11**) | 0.31 | 0.05 (0.06) | 0.60 | 703 / 313 | 0.51 | 0.86 |
| Focused BH | 0.03 (0.05) | 0.28 | 0.02 (0.03) | 0.58 | 262 / 262 | 0.36 | 0.80 |
| Focused BH + SAL | 0.03 (0.05) | 0.27 | 0.03 (0.03) | 0.58 | 260 / 260 | 0.25 | 0.78 |
| DAGGER | 0.02 (0.03) | 0.27 | 0.00 (0.00) | 0.53 | 243 / 106 | 0.04 | 0.84* |

A and C are means over cohorts, B is the median. "Highest" is the worst of the six kinds of planted signal; bold means above 0.10. *Three cohorts: DAGGER reports no gene in the other two.

![Planted signal, genes](../outputs/3_test/E28_pathway_comparison/figures/1_planted_genes.png)

One dot is one cohort (mean of moderate and strong signal); up and to the left is better.

**1. Focused BH gives a shorter pathway list, not better genes.** On real labels it reports 262 pathways where TreeBH reports 690 from 314 groups. For genes it only moves along the same curve: lower FDR and lower power in all 15 cohorts, and equal power at a counted FDR of 0.05 (0.31 for both).

**2. On real data the stricter level costs many genes.** In C, power falls from 0.56 to 0.36. Of the replicated genes that TreeBH finds and Focused BH misses, 86% are in a kept pathway but fail its stricter level. Only 11% are lost because a similar pathway replaced theirs.

**3. SAL does not pay off.** It lowers power in all 15 cohorts, with no lower gene FDR. As for species, it helps only with scattered genes. At a counted FDR of 0.05:

| Signal | TreeBH: gene power | TreeBH + SAL: gene power |
|---|---|---|
| One correlation cluster | 0.26 | 0.23 |
| Scattered genes | 0.27 | 0.28 |

**4. DAGGER breaks down when the signal is weak and widespread.** With planted signal it does well. With real labels its cutoff for a pathway is about 0.001, because one error budget covers all pathways and genes. It selects no pathway in ZellerG_2014 and one in YuJ_2015. Its rule that all pathways must be selected then removes more genes: in the other three cohorts, 35 to 59% of the replicated genes with a selected pathway are blocked.

**5. BH is safe for genes, not for pathways.** When whole pathways carry the signal, 35 to 43% of its pathways are false. This matches what E27 found for species.

![Leave one cohort out](../outputs/3_test/E28_pathway_comparison/figures/4_leave_one_cohort_out.png)

The lines nearly coincide because all methods rank genes by the same p-values. Methods differ mainly in where their list ends.

## What this does not show
- **A selected pathway is a weak statement.** One associated gene is enough to make a pathway associated. On real labels TreeBH selects 690 of about 880 pathways, which does not point to a mechanism. This is the main limit for finding pathways related to a disease.
- **There is no proof for the gene list.** Theory covers the pathways kept by Focused BH, under positive dependence. A copied gene has several chances to be reported: with scattered genes TreeBH reaches a gene FDR of 0.10, and TreeBH + SAL 0.11.
- **The results hold for genes with a known pathway,** 7 to 10% of those tested.
- **C is small:** five cohorts, one disease. "Unconfirmed" does not mean false.
- **The planted signals are not equally strong.** Planted clusters hold rarer genes, which weakens their effect.

## Where to find the rest
Figures: `outputs/3_test/E28_pathway_comparison/figures/`; all values with standard errors: `tables/full.csv.gz`. Definitions: `docs/stages/3_test.md`. Checks and predictions: the E28 entries in `docs/research_log.md`.
