# Milestone 1 portfolio checkpoint

**Five-stage plan approved on 2026-12-28.** All five stages are approved.
Milestone 1 functionality is complete. Release preparation covers
[Docker portability](portability.md), the interactive CLI and the
[public README](../README.md).
[Functional requirements](../SPEC.md), [benchmark methodology](benchmarks.md)
and [technical architecture](architecture.md) are approved. Numerical targets
remain provisional for larger workloads.

**Goal in 4–7 focused working days** — Demonstrate offline SciFact search,
explain retrieval quality and show one reproducible optimization experiment.
The estimates include tests and documentation.
Four days assumes straightforward model setup. If compatibility takes longer,
revisit the estimate before cutting correctness checks.

## Required stages

### 1. ONNX compatibility experiment · 0.5–1 day

**Completed and approved on macOS ARM64.** [Results and reproduction steps](../stage1/README.md).

- **Needs** — Plan approval, target CPU host, pinned local assets and independent reference fixtures.
- **Deliver** — Minimal Rust inference experiment, locked versions and a compatibility record with hashes, tensor signatures and observed errors.
- **Pass** — Offline query and document inference yields finite 384-dimensional unit vectors within the [agreed tolerances](architecture.md#correctness-and-failure-tests). Resolve failures before building the ingestion pipeline.
- **Test** — Compare token IDs, masks and vectors for single and padded batches, Unicode and truncation boundaries. Verify missing or mismatched assets fail locally.

### 2. Document ingestion and exact retrieval · 1–1.5 days

**Completed and approved.** See the [test results and findings](stage-2.md).

- **Needs** — Stage 1 passes, local SciFact corpus and small hand-scored fixtures.
- **Deliver** — Fail-fast JSONL reader, batched encoder, contiguous vector store and exhaustive scalar full-sort reference.
- **Pass** — Validate the whole corpus before inference. Produce one valid row per document, report truncation and return deterministic ranked IDs and scores.
- **Test** — Bad final record and duplicates cause zero inference calls. Cover missing fields, invalid vectors, encoder failure, score fixtures, cutoff ties and K boundaries.

### 3. Snapshot persistence and end-to-end CLI · 1–1.5 days

**Completed and approved.** See the [offline build, reload and failure tests](stage-3.md).

- **Needs** — Stage 2, local filesystem supporting atomic replacement.
- **Deliver** — Versioned v1 snapshot, validated atomic publication and offline `build` and `search` commands with JSON output and actionable errors.
- **Pass** — Build SciFact, exit, reload and search offline with equivalent results and no document re-embedding. Failed pre-commit builds leave the previous snapshot usable.
- **Test** — Fresh-process round trip, corrupt bytes, unknown version, encoding drift, interrupted writes, replacement failure, post-commit warning and invalid CLI inputs.

### 4. Relevance and performance baseline · 1–1.5 days

**Completed and approved.** See the [SciFact development baseline and raw evidence](stage-4.md).

- **Needs** — Stage 3 snapshot, SciFact train judgments, development queries and verified host measurement tools.
- **Deliver** — `evaluate` and `bench`, raw samples and a reproducible release baseline. Profile scoring and selection separately to identify a bottleneck.
- **Pass** — Record development NDCG@10, Recall@100 and MRR@10. Report vector and local text timings separately, including percentiles, throughput, CPU/query, memory, build and disk costs. Keep official test data held out.
- **Test** — Check metrics against a tiny judged fixture and verify timing boundaries. Run one warm-up and three measured passes with fixed query order, K = 10 and caching disabled. Record hardware, threads and variation.

### 5. One measured exact-search optimization · 0.5–1.5 days

**Completed and approved.** [Four matched pairs](stage-5.md) supported selecting
the four-row scorer by default. The scalar reference remains available.

- **Needs** — Stage 4 profile, saved reference results and a fixed workload.
- **Deliver** — One targeted change and a before/after table. Consider bounded-heap Top-K if selection time or scratch space is material. Otherwise address the measured bottleneck.
- **Pass** — Preserve exact rankings and score tolerance. Report the effect on the chosen cost, P95, CPU/query and memory across matched trials. Keep the reference as default if the gain is inconclusive or a material regression appears. Publish the finding either way.
- **Test** — Compare ordered IDs and scores against the unchanged reference on fixtures, tied cutoffs and all development queries. Repeat Stage 4 with the same snapshot, queries, build settings and hardware.

## Portfolio handoff

**Required** — Run formatting, Clippy and tests. Verify the README from a clean
setup with pinned assets, license notices, a real query and ranked output,
benchmark commands, measured results, trade-offs and limitations. Include the
workload and commit behind each result. Keep large artifacts out of Git.

**Optional if time remains** — A short demo recording or a chart from the saved
measurements. Skip these first if the schedule tightens.

**Deferred until after the checkpoint** — BM25, hybrid retrieval and fusion,
ANN, HTTP serving and load tests, and external comparisons. Evaluate retrieval
quality across domains using more diverse document collections. Use larger
workloads to assess scalability and resource efficiency.
Each later milestone requires its own design and plan review.

## Decisions for later milestones

Retain these earlier proposals for future review. IVF-Flat trades coverage for
fewer vectors scanned by probing selected clusters. RRF combines ranks across
different score scales but loses score magnitude. The local REST candidates
are Axum, Tokio and Serde with `POST /api/v1/search`, `GET /health` and
`GET /metrics`. None is a Milestone 1 dependency.

| When | Questions to resolve |
| --- | --- |
| Retrieval | Which lexical tokenizer, case and stemming rules, field weights, statistics and BM25 parameters? Which RRF constant, candidate depths and tie rules? |
| Optimization | Which clustering algorithm, sample, seed, `nlist` and `nprobe` fit real embeddings and build costs? Which performance targets are defensible after baseline measurement? |
| Service | Which HTTP stack, request limits, error schema, metrics, concurrency and overload policy? Which load generator isolates client costs from inference and retrieval? |
| Publication | Which name, repository and Git workflow, project license, model and dataset attribution, release schedule and benchmark artifacts? Is a comparison needed at launch, and should it use LanceDB or sqlite-vec? |

Review each milestone's requirements, design and acceptance evidence before
moving on. Record measured results and any justified target revisions in the
benchmark documentation.
