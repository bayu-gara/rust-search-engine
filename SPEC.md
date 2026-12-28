# Product specification

**Functional scope approved on 2026-12-26.** The user approved the functional
requirements, including fail-fast ingestion and atomic index publication.
Discuss material changes with the user, document them here and obtain renewed
approval before implementing them.

**[Revised benchmark methodology](docs/benchmarks.md) approved on 2026-12-28.**
Numerical targets remain provisional. The approved SciFact baseline covers
local exact retrieval. The larger workload and service targets remain untested.

**[Milestone 1 architecture](docs/architecture.md) approved with conditions
on 2026-12-28.** The [five-stage plan](docs/roadmap.md) was approved on
2026-12-28. All five stages and the [paired results](docs/stage-5.md) are
approved. Milestone 1 functionality is complete. [Linux packaging](docs/portability.md)
retains the same encoding contract, v1 snapshot and offline search behavior.
The requested interactive CLI reuses the loaded index and ONNX session across
queries. It presents ranked excerpts, recovers from invalid queries and exits
on `exit`, `quit` or EOF. Single-query `search` retains its JSON contract.

## Confirmed scope

Build a single-node engine in Rust for local research agents and AI applications.
Given a natural-language query, return ranked evidence from an indexed corpus.
Use a pretrained model through local CPU ONNX Runtime. Implement the inverted
index, BM25, vector store and retrieval, rank fusion, persistence and evaluation
in this repository. Ready-made search engines and vector databases cannot supply
these primitives. Use public benchmarks and reproducible synthetic experiments.

## Functional requirements and acceptance

The following checks describe the intended engine across milestones.
The [architecture](docs/architecture.md) covers Milestone 1. Later retrieval
and service designs remain open.

| Area | Observable behavior and acceptance check |
| --- | --- |
| Import | Map JSONL fields to required `id`, `title`, `content` and optional `url`, `metadata`. Accept absent optional fields. Validate the entire dataset before generating embeddings. Report progress and fail construction on the first malformed record, missing required field or duplicate document ID. The MVP never skips invalid records. |
| Embeddings | Batch preprocessing and local inference. Generate exactly one vector per document. Fail index construction on any embedding failure or invalid document vector. Report throughput, failures and input truncation. Validate dimensions, finite values and normalization for document and query vectors. |
| Compatibility | Persist model identity and version, tokenizer configuration, dimensions, normalization and query/document encoding settings in the manifest. Check compatibility on load. Incompatible changes require rebuilding the vector index. |
| Keyword | Build postings and term, document and corpus statistics. Score with BM25. Check scores and Top-K ordering on a small independently calculated corpus, including after reload. |
| Semantic | Establish exhaustive search as the correctness and performance reference. Return IDs and scores with deterministic ties. Reject malformed vectors. Add configurable approximate nearest-neighbor (ANN) search and measure overlap against exact neighbors under matched conditions. |
| Hybrid | Offer keyword-only, semantic-only and hybrid modes. Fuse ranked candidates and return each ID once. Verify overlaps, ties and single-list matches. Retain component ranks or scores for diagnosis. Scores do not represent probabilities. |
| Snapshots | Build separately from serving in a temporary snapshot. Persist documents, IDs, vectors and, as introduced, lexical and ANN indexes. Include dataset and format versions and index parameters in the manifest. Publish only after successful construction and validation. A failed build must never expose a partial index or overwrite a valid snapshot. Reject incomplete or incompatible snapshots with actionable errors. |
| Local service | Load a completed snapshot. Accept query, mode and Top-K from 1 to 100. Reject empty or oversized queries, unknown modes and invalid counts without crashing. Return ranked IDs, titles, source content, available URLs, scores and timing. Never fabricate content or links. Expose health and metrics. |

Example of a single normalized record with optional fields present

```json
{"id":"doc-001","title":"Connection pooling","content":"Reuse connections across requests.","url":"https://example.com/article","metadata":{}}
```

## Non-functional requirements

- After explicit setup, verify indexing, loading persisted indexes and executing
  queries without external network access. No hosted inference, cloud account,
  silent downloads or GPU requirement.
- Version dependencies and model artifacts. Document commands, checksums,
  configuration and benchmark conditions. Seed randomized experiments and
  record the seeds. Include tests, attribution and applicable license notices.
- Break ranking ties deterministically. Compare floating-point results within
  agreed numerical tolerances. Bit-for-bit equality across hardware
  architectures is unnecessary.
- Demonstrate a correct baseline and a measured optimized path. Report
  relevance, ANN accuracy, latency, throughput, errors, CPU, memory, storage
  and build costs under the [benchmark protocol](docs/benchmarks.md).
  All targets, including reliability and dataset scale, remain provisional
  until each workload and its acceptance criteria have been reviewed.

## Proposed first milestone acceptance

1. After documented setup, disable external network access. Index SciFact,
   reload the snapshot without re-embedding documents and verify equivalent
   rankings. Use the CLI for natural-language semantic search using local
   ONNX inference and exhaustive vector similarity search. Reject invalid
   queries and K with useful diagnostics.
2. Verify field preservation with and without optional fields. Place an invalid
   record last and confirm no embedding generation starts. Force an embedding
   failure and a snapshot validation failure. In each case, verify no partial
   index is visible and any previous valid snapshot remains usable.
3. Pin model, tokenizer and corpus identities and checksums. Compare query and
   document embeddings with a trusted local reference within agreed tolerances.
   Check truncation reporting and reject invalid vectors, damaged snapshots
   and incompatible embedding settings.
4. Establish exact vector search correctness against hand-computed scores,
   descending similarity and stable document ID tie-breaking. Separately
   record initial semantic retrieval quality on SciFact.
5. Publish repeatable release-mode timings for search alone and the complete
   local query, plus build and resource observations. Document the commands,
   limitations and Rust design choices.

Milestone 2 adds BM25, hybrid retrieval and full comparative relevance
evaluation. ANN, HTTP serving and load evaluation follow in later milestones.

## MVP exclusions

- Web crawling, internet-scale search, distributed indexing or serving.
- Model training or fine-tuning, answer generation, chatbot, agent orchestration,
  a complete retrieval-augmented generation application or frontend.
- Kubernetes, cloud infrastructure, authentication, authorization, multi-tenancy
  and production hardening.
- Live index mutation, document chunking, metadata-filtered ANN, HNSW and
  quantization.

External database comparisons and million-vector experiments are optional.
