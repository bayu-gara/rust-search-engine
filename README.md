# Offline Hybrid Search Engine

A Rust project for finding evidence in a local document collection. A research
agent asking how to reduce database connection contention in busy microservices
should find documents about pooling and concurrency, even when the wording
differs. The planned local API returns ranked documents with their original text.
Answer generation belongs to the caller.

**Current state** — The [Stage 1 ONNX experiment](stage1/README.md) passed on
macOS ARM64. The [five-stage plan](docs/roadmap.md) is approved. Ingestion
and search await review of the Stage 1 results. Numerical performance targets
remain provisional.

## Why build it?

The project grew out of interest in a [backend role at Exa](https://jobs.ashbyhq.com/exa/8ba94280-c4f0-4a15-b3eb-8acf4e2d6dba)
and its public writing on [search architecture](https://exa.ai/blog/how-to-build-nextgen-search),
[vector systems](https://exa.ai/blog/building-web-scale-vector-db) and the
[Search API](https://exa.ai/docs/search/quickstart). This independent learning
and portfolio project applies backend performance experience to Rust and
information retrieval. Exa's internal design, production scale and hiring
criteria are outside the project's claims.

Build the retrieval primitives from scratch to answer three questions.

- Which queries benefit from keywords, semantic similarity or a combination?
- How much latency and CPU time can approximate search save at a given recall?
- Can another engineer reproduce the rankings, reload the index and explain
  the memory, disk and throughput costs of each optimization?

The intended deliverable is one repository with source, setup, tests,
benchmarks and engineering conclusions. It runs on one CPU-capable machine
offline after setup. The first proposed demonstration uses a small corpus and
exact semantic search from the command line.

## Set up the current checkout

Follow the [Stage 1 setup](stage1/README.md) to prepare assets, generate
independent reference fixtures and run the offline Rust integration test.
The application binary still prints `Hello, world!`. No corpus is needed yet.

## Documentation

| Document | What it covers |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Required reading order, learning goals and development workflow |
| [SPEC.md](SPEC.md) | Product behavior, acceptance criteria and exclusions |
| [Architecture](docs/architecture.md) | Data flow, proposed designs and trade-offs |
| [Benchmarks](docs/benchmarks.md) | Datasets, experiments and unmeasured targets |
| [Roadmap](docs/roadmap.md) | Milestones, current work and pending decisions |
| [Decision records](docs/adr/README.md) | History of reviewed architectural choices |
