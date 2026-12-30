# Is there a better method that controls the error at every level?

*Report on goal 2 (experiment E26), 2026-12-23. Plan: `docs/goal_signal_level_error.md`. Definitions: `docs/problem_definition.md`. All numbers and deviations: `docs/research_log.md`, E26.*

## The question
Genes of one bacterial species rise and fall together, so a list with 10% false genes can name mostly false species. With BH up to 81% of the reported species are false here. Two simple repairs were known:
- **the tree** (TreeBH species → gene): first select species, then genes inside them;
- **the filter**: BH, keeping only species in which it finds at least 10% of the genes.

Is there a method that keeps the false discovery rate (FDR) at 10% at five levels (gene; groups of genes correlated at r = 0.9, 0.7, 0.5; species) **and** finds more true genes than both?

## The answer
**No new method beats both.** Three were designed and scored on five development cohorts. All three controlled the error, but none passed the rule fixed beforehand, so none went on to new cohorts.

**The two repairs do not hold either.** In ten new cohorts both exceed the limit when whole gene modules carry a strong signal: the FDR is 0.21 for the tree and 0.15 for the filter. This corrects our earlier conclusion that existing methods had solved the error problem.

**Between the two, the tree is recommended,** by an order fixed before the confirmation data. It finds 21% more planted genes than the filter (higher in 10 of 10 cohorts, p = 0.002). The filter is better when a whole species is associated (by 7 to 10%) and with real signal in development (47 against 37 of 100 true genes). It also has the smaller error with strong modules.

## How it was measured
The truth is known in two designs. **A, real signal:** species with genes that replicate across cohorts keep their labels, all others are shuffled. **B, planted signal:** all labels are shuffled and a signal is planted in 20 species, as a whole species, one module or scattered genes, each at two strengths. A third case has nothing planted. Every method ran at a nominal 10%, on 200 data sets per cohort and case. *Recall* is the share of true genes found.

## Evidence 1: the new methods, five development cohorts
The FDR is the largest over the five levels (B: also over its six cases). To pass, a new method needed an FDR of at most 0.10, 1.10 times the recall of both repairs in B, and 0.90 times in every single case.

| Method | FDR, A | FDR, B | Recall, A | Recall, B | Passes |
|---|---|---|---|---|---|
| **Two trees, shuffle level** | 0.02 | 0.08 | 0.405 | **0.222** | no: A |
| Two-question tree | 0.03 | 0.09 | 0.366 | 0.202 | no |
| Filter + narrow question | 0.03 | 0.06 | 0.342 | 0.187 | no |
| The tree | 0.03 | 0.15 | 0.371 | 0.196 | |
| The filter | 0.07 | 0.098 | **0.474** | 0.164 | |
| BH | 0.65 | 0.81 | 0.484 | 0.193 | |
| TreeBH, SAL (our clusters) | 0.03 | 0.06 | 0.157 | 0.148 | |

**How much better is the best one?** "Two trees, shuffle level" asks two questions per species (is it associated at all, and does a gene stand out from its species?) and sets its threshold from shuffled labels. In B it finds 1.13 times the genes of the tree and 1.36 times those of the filter, with half the tree's error. In absolute terms that is 22 of 100 planted genes, against 20 and 16.
In A it reaches only 0.86 times the filter, where 0.90 was required. One cohort causes this (YuJ_2015: 0.19 against 0.60): sharing the 10% between two questions leaves too little for its borderline species.

## Evidence 2: the repairs in new cohorts
Eleven cohorts with planted signal, scored once (two come from one study and are averaged: ten values). A method *holds* if its FDR is at most 0.10 plus two standard errors in every case.

| Method | Largest FDR | Limit there | Holds | Largest FDR without strong modules | Recall, B |
|---|---|---|---|---|---|
| The tree | 0.206 | 0.150 | **no** | 0.130 | 0.243 |
| The filter | 0.149 | 0.143 | **no**, narrowly | 0.095 | 0.202 |
| TreeBH, SAL | 0.118 | 0.134 | yes | 0.085 | 0.202 |
| BH | 0.782 | 0.124 | **no** | 0.782 | 0.241 |

The failures are at r = 0.7 and 0.5. There a whole module counts as one discovery and a list holds only about six true ones, so a single false one weighs 14%. About half of the tree's error comes from species that enter by chance, half from false genes inside truly associated species.

Figures (in `outputs/3_test/E26_level_methods/figures/`): `error_by_level_development.png` and `error_by_level_confirmation.png` show the error at the five levels; `recall_by_cell_development.png` and `recall_by_cell_confirmation.png` the recall per case.

## What was not shown
- **That "Two trees" works in new cohorts.** It was designed on the five development cohorts, so its gain there is probably optimistic. It was not run on the others, because the plan allowed only a method that had passed.
- **Anything about real signal in new cohorts.** The two cohorts reserved for it were uninformative: every method found less than 1% of the true genes. Design A also sees false species only, so its errors below the species level are lower bounds.
- **That the failure of the repairs is independent of how genes are grouped.** The modules were planted in the same groups in which the error is counted (from JieZ_2017). Counted in groups from another cohort, both repairs are at about 0.10.
- **A guarantee.** The control of the new methods is an observation, and so is that of the tree between gene and species level.
- **Other kinds of signal.** Twenty species, three shapes and two strengths were planted. The weights of the cases, and so the ranking of the two repairs, are a convention.

## Recommended next step
**Test "Two trees, shuffle level", unchanged, on these confirmation cohorts, as a new experiment with its rule fixed first.** The main question should be whether its FDR stays at or below 0.10 where both repairs fail, at no less recall than the tree. They are unseen for this method, and their data sets are already built.
The outcome is open: from development to the new cohorts the errors of the other methods grew 1.4 to 1.9 times. The same growth would take this one from 0.08 to between 0.11 and 0.15, and it would fail.
