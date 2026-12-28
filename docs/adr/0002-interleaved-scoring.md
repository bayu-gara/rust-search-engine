# 0002 — Interleaved exact scoring

**Selected on 2026-12-29 under the approved Stage 5 decision rule.**
The developer approved the Stage 5 results and the interleaved default.

## Context

The [scalar baseline](../stage-4.md) spent 78% of vector time collecting
scores. Changing Top-K selection would address the smaller cost. Splitting
a single dot product across partial sums could change rounding and close ties.

## Decision

Default to four independent document accumulators. Keep each sum in the
original dimension order and share the scalar tail and full sort. Keep the
reference selectable for correctness checks. This changes no persisted data.

## Consequences

All four [paired trials](../stage-5.md) lowered vector and warm text P95
with no measured score differences. Vector allocation was unchanged.
Peak process RSS increased slightly. The result is hardware-specific.
Recheck both scorers when changing compiler, CPU or data layout.
