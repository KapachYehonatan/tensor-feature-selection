---
name: derivation
description: Derive, explain or justify a mathematical statement in the tensor_feature_selection thesis
  (an expectation under the null, a closed form, an identity, an algorithm's objective or cost,
  a bound, or a geometric or linear-algebra reading of a quantity), checked on numbers. Use this
  whenever the user asks "why", "how did you get", "derive", "where does this term come from",
  "what does this mean in terms of ...", "is this a bound", or asks for a proof, even if they
  don't say "derive". Do not use it to define a term in general (explain-term) or to design a
  metric (evaluation-design).
---

# Derivation

Give the argument a colleague would accept: every object defined, every step checkable, no
padding. An intuitive argument is enough unless the user asks for a full proof.

## Format
1. **Statement:** the claim in one line, in LaTeX, in the notation of
   `docs/stages/notation.md`.
2. **Assumptions:** what must hold (null model, independence, ties, sizes), one line each.
3. **Argument:** the key steps, as short as possible, naming the standard result each one
   uses. A full proof only if the user asked for one.
4. **Meaning:** one or two sentences on what the result says and why it matters here.
5. **Check:** a small numeric confirmation (simulation or exact computation in the
   scratchpad), observed vs predicted. If the check fails, say so first.
6. **Status:** *known* (with a citation), *derived here*, or *conjecture*. Add a new
   citation to `docs/references.md`.

If the result will be used in the thesis, offer to add it to the relevant stage doc.

## Rules
- Prefer one clean identity over a page of algebra.
- If an assumption fails in our data (ties, dependence, sparsity), say what changes.
- Display equations `$$...$$` go on their own lines with blank lines around them, outside
  lists. Use only simple commands (`\frac`, `\sum`, `\hat`, `\left( \right)`, `\mathrm`).
