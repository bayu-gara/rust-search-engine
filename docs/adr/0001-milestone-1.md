# 0001 — Milestone 1 offline exact search

**Accepted with conditions on 2026-12-28** by the developer during architecture
review. The [implementation plan](../roadmap.md) was subsequently approved
on 2026-12-28, with review required after Stage 1.

## Context

The portfolio checkpoint needs a reproducible semantic search demonstration
and credible optimization evidence within 4–7 focused working days. The
local CPU runtime and model export had not been tested together at decision time.

## Decision

Adopt the [Milestone 1 design](../architecture.md). Verify offline ONNX parity
before full ingestion. Keep the exhaustive full-sort reference unchanged when
testing one profile-guided exact-search optimization. Measure process CPU
separately from wall latency. Publish a validated, versioned v1 snapshot
atomically. Keep the package synchronous and avoid speculative abstractions.

## Alternatives and consequences

Starting ingestion first risks rework if tensor or tokenization assumptions
fail. Starting with a heap would complicate cutoff ties before a reference
exists. A single snapshot requires a complete rewrite but simplifies atomic
replacement compared with coordinating multiple files. Revisit these choices
only with measured evidence or a material change in scope.
