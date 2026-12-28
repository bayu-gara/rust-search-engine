# Offline Hybrid Search Engine

A Rust project for finding evidence in a local document collection. A research
agent asking how to reduce database connection contention in busy microservices
should find documents about pooling and concurrency, even when the wording
differs. The planned local API returns ranked documents with their original text.
Answer generation belongs to the caller.

**Current state** — [Local ONNX inference](stage1/README.md),
[exact retrieval](docs/stage-2.md) and the [offline CLI](docs/stage-3.md)
are approved. The [Stage 4 baseline](docs/stage-4.md) is ready for review.
Numerical targets remain provisional. Hybrid retrieval and HTTP serving are future work.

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
offline after setup. The first demonstration uses SciFact and exact semantic
search from the command line.

## Set up the current checkout

Run `cargo test --locked` for the model-free checks and to cache dependencies.
On macOS ARM64 follow the [asset setup](stage1/README.md#reproduce-on-macos-arm64)
and [SciFact download and checksum steps](docs/stage-2.md#reproduction).
The Python reference fixture and the in-memory corpus test are for verification
only. From the repository root, after setup, run the following offline.

```sh
cargo build --release --locked --offline
target/release/rust-search-engine build --format beir --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json --index .stage1/scifact.rse
target/release/rust-search-engine search --index .stage1/scifact.rse --bundle stage1/bundle.json --query "How does aspirin affect platelets?" --top-k 10
```

For your own [JSONL documents](SPEC.md#functional-requirements-and-acceptance)
use `--format native`. Choose a dedicated index path in an existing directory.
A successful build replaces that file atomically. Search needs the snapshot
and local model assets only. It returns JSON on stdout with ranked documents,
similarities and truncation status. K defaults to 10 and accepts 1–100.
See [Stage 3](docs/stage-3.md) for failure handling and restart verification.

## SciFact development baseline

On 809 training queries, exact retrieval scored **0.747 NDCG@10**,
**0.965 Recall@100** and **0.714 MRR@10**. The official test split remains
held out. At K = 10 on an Apple M5, warm P95 was 1.01 ms for precomputed
vectors and 5.61 ms for local text queries including ONNX inference.
See [measurements, raw results and commands](docs/stage-4.md) for conditions
and separate process startup costs.

## Limitations

Milestone 1 uses BEIR SciFact, a collection of 5,183 scientific abstracts
focused primarily on biomedical research. The engine returns the closest
matches in the index even when no document answers the query. A question
about database connection pooling, for example, can return unrelated papers.

SciFact provides a reproducible benchmark for retrieval correctness and
relevance. Its size and narrow subject coverage limit what the results tell
us about general-purpose web search or large-scale retrieval infrastructure.
The [roadmap](docs/roadmap.md#portfolio-handoff) defers evaluation on more
diverse collections and larger workloads until after Milestone 1.

## Documentation

| Document | What it covers |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Required reading order, learning goals and development workflow |
| [SPEC.md](SPEC.md) | Product behavior, acceptance criteria and exclusions |
| [Architecture](docs/architecture.md) | Data flow, approved design and trade-offs |
| [Benchmarks](docs/benchmarks.md) | Datasets, measurement protocol and provisional targets |
| [Roadmap](docs/roadmap.md) | Milestones, current work and pending decisions |
| [Decision records](docs/adr/README.md) | History of reviewed architectural choices |
