---
name: evaluation-design
description: Define, revise or justify a metric or an evaluation protocol in the tensor_feature_selection
  thesis, for any stage or claim type (clustering quality, redundancy, selection quality,
  prediction, FDR and power in simulation, runtime), and check that it behaves as intended
  before it is adopted. Use this whenever the user asks to define, choose, normalize, simplify,
  compare or replace a metric or score ("which metrics should we keep", "is this comparable
  across cohorts", "the scales don't match", "can we drop the threshold", "what is a good
  value"), or to design how a method should be evaluated, even if they don't say "metric". Do
  not use it to run the evaluation on real data (that is experiment-step).
---

# Evaluation design

A metric must be easy to read and hard to fool. It measures one property, its value has a
clear meaning, it compares fairly across methods and cohorts, and it ranks cases correctly
where the right answer is known. Write the design, then STOP for approval.

## Workflow
Read `docs/stages/notation.md`, the current metrics in the stage doc, and the log entries
that motivate the change. List the published metrics for this property and who uses them; propose
a new one only if none fits, and say why. Then reply with the template, one or two lines per item.

## Template
**Metric: <name>**

1. **Property:** what it measures, in words, and its estimand. Say what it cannot show.
2. **Definition:** the formula in our notation. Prefer no free parameters (thresholds,
   sample sizes); if one remains, justify its value.
3. **Reading:** the range, and the values in the trivial case, under the null (chance) and in
   the ideal case. A reader should tell good from bad from the number alone.
4. **Behaviour:** invariances (sign, scale), behaviour as n, d or m grow, and how it could be
   gamed (e.g. all singletons, or everything merged). Name the companion metric that guards
   against that.
5. **Comparability:** across methods, levels and cohorts. If it isn't comparable, give the
   normalization that makes it so.
6. **Reference:** the known quantity it equals or resembles, with a citation, or "new".
   Check `docs/references.md` first.
7. **Cost:** time and memory at d ≈ 10^5–10^6, never a full d × d matrix. If it samples,
   state the error the sampling adds.
8. **Behaviour test:** small synthetic scenarios, each with the expected ordering or value
   stated in advance. Include a null scenario and the gaming case from item 4.

For a whole protocol, give the template briefly per metric, then one line on why the set is
complete and not redundant. Keep it to about 5 key metrics; raw counts are fine as extra
columns.

End with: "Approve this metric, or what should change?"

## After approval
- Run the behaviour test in the scratchpad. Report each scenario as expected vs observed,
  pass or fail. A failure leads to a revision or a written caveat, never to silently
  dropping the scenario.
- Passing the behaviour test shows that a metric behaves as intended, not that it is valid. A new
  metric stays exploratory, next to an established one.
- Implement in `evaluation/<stage>.py` with a brute-force unit test on a tiny example,
  update the stage doc, and add a log entry.

Formulas in LaTeX. Display equations `$$...$$` go on their own lines with blank lines around
them, outside lists.
