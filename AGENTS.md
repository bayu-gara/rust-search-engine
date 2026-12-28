# Engineering guide for Codex and contributors

## Required reading order

1. Read this file for working agreements.
2. Read [README.md](README.md) for purpose, current capabilities and setup.
3. Read [SPEC.md](SPEC.md) for requirements, exclusions and approval scope.
4. Read [architecture](docs/architecture.md) and the relevant
   [decision records](docs/adr/README.md) for design status and rationale.
5. Read [benchmarks](docs/benchmarks.md) for evidence and measurement rules.
6. Read [roadmap](docs/roadmap.md) for the active milestone and open questions.

Inspect the working tree, applicable instructions and relevant source before
editing. Preserve existing user work. Use the documents above as the maintained
sources of truth. Update the relevant document when scope, decisions, evidence
or working commands change. Link between them instead of maintaining copies.

## Spec-driven development

- Begin with the user's problem and clarify decisions that materially affect
  scope, ownership or acceptance. Challenge assumptions, compare alternatives
  against the same criteria and explain the trade-offs.
- **Wait for explicit user approval of both the applicable specification and
  technical design before implementing code, adding dependencies or running
  implementation spikes.** Record scope and remaining blockers in the spec and
  architecture. A draft or an agreed direction alone grants no approval.
- Agree on acceptance tests for each milestone. Discuss material scope or
  design changes and obtain renewed approval for the affected work. Record
  durable technical decisions in numbered ADRs with rationale and alternatives.
- Confirm who writes the component. If the developer wants practice, guide and
  review their work. Otherwise implement the approved work in small slices.
  Explain the relevant Rust concepts, run checks, review the result together,
  then update the roadmap and evidence before advancing.

## Learning and coding conventions

The developer has 11+ years in Go and Java backend engineering, including
high-traffic services, distributed systems, database tuning, production debugging
and technical leadership at ByteDance and Tokopedia. Build on that experience
when explaining Rust and information retrieval.

- Prefer readable safe Rust, explicit module boundaries and actionable errors.
  Explain ownership, borrowing, lifetimes, traits and collection choices where
  they affect the design. Relate binary I/O and memory layout to persistence
  and allocation costs.
- Implement indexing, scoring, vector search, fusion, persistence and evaluation
  here. Use libraries for supporting work such as tokenization, local inference,
  general computation, HTTP, serialization, logging and testing. Keep external
  database comparisons isolated from the server.
- Explain how preprocessing, embeddings, normalization, BM25, Top-K selection
  and clustering affect rankings. Show examples where retrieval modes disagree.
  Keep runtime offline and artifact acquisition explicit. Verify official
  documentation, versions, checksums and licenses before using new artifacts.
- Establish a correct baseline first. Profile allocations, concurrency,
  saturation and CPU costs before optimizing. Require a safety rationale,
  tests and demonstrated benefit for unsafe Rust. Introduce SIMD only with
  evidence that it addresses a bottleneck.
- Once authorized, run relevant checks including `cargo fmt --check`,
  `cargo clippy` and `cargo test`. Cover invalid input, ranking ties,
  restart, corruption and offline operation as applicable. Use release builds
  for benchmarks and keep held-out judgments out of tuning.
- Report measured results, limitations, missed targets and production scaling
  constraints. Label estimates, illustrative charts and proposed goals clearly.
  Keep large datasets, models, embeddings and snapshots out of Git.
