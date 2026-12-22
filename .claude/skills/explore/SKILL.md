---
name: explore
description: Brainstorm and explore directions in the tensor_feature_selection thesis, breadth first with a
  light process. Use this whenever the user asks for ideas or options ("brainstorm", "what else
  could we try", "other options", "think outside the box"), wants quick looks or tries ("try",
  "quick look", "add more methods", "let's see what happens if"), or says the work is still
  exploratory, even if they don't say "explore". Do not use it when a result should become a
  claim or drive a final decision (that is experiment-step).
---

# Explore

Breadth over rigour. Try many directions cheaply and return simple, readable results that
help decide the next step. No formal tests, no claims.

## 1. Directions (only when ideas are needed)
Give 3–6 truly different directions, not variants of one idea. One line each:

| # | Direction | Core idea | What it would fix | Main risk | Cost |
|---|---|---|---|---|---|

Rank them by promise, say which you would try first, and stop. No code until the user picks.

## 2. Quick looks
- One cheap look per chosen direction, all on the same small data (1–2 cohorts or one
  bacterium) and the same few metrics, so they compare side by side.
- Minutes each, code in the scratchpad, tables and figures in `outputs/<stage>/looks/<date>_<topic>/`. Ask before
  anything that takes about 30 minutes or more.
- No pre-specified decision rules, significance tests or pilots per hypothesis. A direction
  that fails or crashes is reported as such, not debugged at length.

## 3. Summary
- **One table:** directions as rows, about 3–5 metrics as columns, the baseline included.
- **At most one figure,** if it shows something the table cannot.
- **One line per direction:** a plain reading, then *keep*, *drop* or *needs an experiment*.
- **One recommendation** for the next step.

## 4. Log
Add one line per direction kept or dropped to `docs/research_log.md`, under a dated
`[exploratory]` entry: what was tried, on what, the reading, the verdict.

## Rules
- Don't propose testing every hypothesis, and don't list caveats per result. One line on the
  biggest caveat is enough.
- Don't call `assumption-check` unless the user asks.
- At most one follow-up suggestion.
- A look never changes an agreed design. Its result is one line in the log. If it suggests a
  change, propose that one change and stop.
- If a look starts to answer a question that a claim or a final decision will rest on, say
  so and suggest moving it to `experiment-step`.
