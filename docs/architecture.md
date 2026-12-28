# Milestone 1 technical design

**Architecture approved with conditions on 2026-12-28.** See
[ADR 0001](adr/0001-milestone-1.md) for the decision. The [functional requirements](../SPEC.md)
and [benchmark methodology](benchmarks.md) are approved. Performance targets
remain provisional for larger workloads. The [implementation
plan](roadmap.md) was approved on 2026-12-28. The [Stage 1 experiment](../stage1/README.md)
and [Stage 2 exact retrieval](stage-2.md) are approved. [Stage 3](stage-3.md)
adds persistence and offline CLI commands. [Stage 4](stage-4.md) records the
approved development baseline. [Stage 5](stage-5.md) compares both exact scorers.

## Goal and boundaries

Given local SciFact files and pinned model assets, build a reusable snapshot,
search it from a CLI using natural-language queries and measure exact semantic
retrieval. The [first milestone checks](../SPEC.md#proposed-first-milestone-acceptance)
define the proposed acceptance evidence.

```text
build    corpus → validate all records → embed batches → validate rows
         → write temporary snapshot → reopen and verify → publish
search   load snapshot + check encoding → embed query → score every row
         → select Top-K → resolve documents → JSON
evaluate judged development queries → same search path → relevance report
bench    same loaded snapshot → vector-only timings and separate CLI timings
```

Keep the full source text and stable IDs so a later lexical index can use them.
Return ranked rows before fetching documents so a later fusion stage can consume
the same results. BM25, fusion, ANN, HTTP and their load tests stay outside
Milestone 1. The [roadmap](roadmap.md) retains the later proposals.

## Package and component contracts

Keep the existing Rust 2024 Cargo package. Use one library and one synchronous
binary. A workspace would add package boundaries before any component has an
independent release cycle. A single process and one mutable model session make
ownership, timing and failures easy to follow. No async runtime or worker pool.

Keep interfaces small and concrete. Fallible operations return a typed `Result`.

| Location | Responsibility and interface |
| --- | --- |
| `src/main.rs` | Parse CLI arguments, load local configuration, call the library, serialize output and map errors to exit codes. |
| `src/interactive.rs` | Prompt for queries and display ranked excerpts using the same loaded index and encoder. |
| `src/lib.rs` | Coordinate `build(input, encoder, destination)` and `search(&Index, &mut encoder, query, k)`. Resolve hits to borrowed documents only at the output boundary. |
| `src/document.rs` | `read_corpus(reader, format) → ValidatedCorpus` owns validated records, source digest and row order. Keep construction private so a partially read corpus cannot enter inference. |
| `src/embedding.rs` | `OnnxEncoder::from_bundle(path)` checks the local descriptor, then `open(root)` verifies assets and loads the tokenizer and CPU session. The `Encoder` trait exposes the contract, `encode_documents(&[Document])` and `encode_query(&str)`. |
| `src/vector.rs` | Construct validated `UnitVector` and `VectorStore` values. `exact_top_k(&Index, &UnitVector, k) → Vec<Hit>` borrows rows and uses IDs for ties. |
| `src/snapshot.rs` | `publish(path, &Index)` and `load(path) → Index`. Own the versioned format, integrity checks and publication boundary. The loader checks the pinned encoding without opening an ONNX session. |
| `src/evaluation.rs` | Read development queries and judgments, score runs, time retrieval and produce machine-readable reports. Keep evaluation outside the serving path. |
| `src/error.rs` | Define shared error categories with source causes and operation context. |
| `tests/` | Exercise public contracts, CLI behavior, offline model parity and snapshot failure cases. |

Use a trait only at the model boundary where tests need a substitute. Concrete
types suffice for the single storage format and two scorers. Encoders borrow input
text and own their outputs. The index owns its data independently of the ONNX
session, so vector retrieval and reload checks need no inference.

## Input and validation

1. Select the schema explicitly. Native JSONL uses `id`, `title`, `content`.
   [BEIR](https://huggingface.co/datasets/BeIR/scifact-qrels) maps `_id` to
   `id` and `text` to `content`. Require a string title in both formats.
   BEIR allows absent titles in general. Our approved schema requires the field,
   so a missing title fails even in BEIR input. Never synthesize one.
2. Read UTF-8 JSONL with buffered I/O, hashing original bytes. Require one
   object per line. Reject an empty corpus, blank lines, malformed JSON, wrong
   field types and missing required fields. Require nonblank IDs and content,
   allow a present empty title, and preserve the original strings. Accept
   absent `url` and `metadata`, otherwise require a string and JSON object
   respectively. Ignore unrelated source fields. Compare IDs by exact UTF-8
   bytes without trimming or numeric conversion.
3. Check IDs in a temporary map to first line number. Stop at the first error
   with file, line, field and, for duplicates, both line numbers. Report
   progress on stderr. Only after successful EOF may document inference start.
   Drop the map once validation completes.
4. Embed in source order. Require one valid row per document and a matching
   batch count. Abort the entire build on any inference or validation error.
   Report records processed, failures, elapsed time, throughput and truncation.

Holding SciFact in memory lets inference use exactly the validated bytes without
rereading a mutable input file. Streaming inference risks expensive wasted work
on a bad final record. A validated disk spool can be reconsidered for larger data.

## Local embedding contract

### Compatibility check before ingestion

Before building the full ingestion pipeline, exercise the tokenizer and Rust
CPU session on a few fixed query and document strings. Verify artifact hashes,
actual tensor signatures, offline inference, single and batched output, and
the [model parity checks](#correctness-and-failure-tests). Record the host,
versions, observed shapes and maximum errors. Proceed only when they pass.
On failure, isolate the mismatch and rerun the experiment. Discuss any material
contract change before adopting it. Keep the passing fixtures as regression tests.

### Candidate artifacts

Use the publisher's [BGE-small-en-v1.5 revision](https://huggingface.co/BAAI/bge-small-en-v1.5/commit/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` for both the ONNX export and
`tokenizer.json`. The [model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
and [configuration](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/main/config.json)
inform the candidate contract. The artifact metadata below has been checked
against the publishers. Stage 1 verified local loading, tensor signatures and
reference parity on the observed macOS ARM64 host. The [Linux package](portability.md)
uses the same pinned encoding and format. Rust selects the CPU runtime library
at compile time for the target OS and architecture. Asset preparation verifies
the archive and extracted library, and the CLI rechecks the library before use.

| Artifact | Published SHA-256 to verify during explicit setup |
| --- | --- |
| [onnx/model.onnx](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/main/onnx/model.onnx) | `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` |
| [Microsoft onnxruntime-osx-arm64-1.24.4.tgz](https://github.com/microsoft/onnxruntime/releases/expanded_assets/v1.24.4) for the observed Mac | `93787795f47e1eee369182e43ed51b9e5da0878ab0346aecf4258979b8bba989` |

Explicit setup must record source, revision, license and SHA-256 for the
tokenizer, extracted runtime library, corpus, queries, judgments and reference
fixtures as well. Use a local bundle descriptor with relative paths, expected
hashes and encoding settings. Verify artifacts before use. Keep model files,
dataset and generated snapshots outside Git. Never fall back to remote loading.

### Initialization and inference

- Load the specified CPU library before other binding calls. Create one session
  per command, initially with one intra-op thread and sequential execution.
  Reuse it across batches and queries. Start with eight documents per batch
  and one query at a time. Record settings with every run.
- Expect signed 64-bit `input_ids` and `attention_mask` of shape
  `[batch, sequence]`. Supply zero `token_type_ids` if declared for these
  single sequences. Require a Float32 final hidden state of shape
  `[batch, sequence, 384]`. Verify actual input and output names, types and
  dynamic axes against the pinned export before locking the adapter. Reject
  unsupported signatures instead of guessing an output or pooling twice.
- Encode a document as title, one newline and content, omitting the separator
  for an empty title. For queries prepend the model's English instruction
  `Represent this sentence for searching relevant passages: ` including the
  trailing space. Keep the document unprefixed. This asymmetry targets short
  queries against longer passages. Record it to prevent silent encoding drift.
- Use the pinned tokenizer's normalization and special tokens. Right-truncate
  to 512 tokens including instruction and special tokens, then right-pad to
  the longest sequence in the batch with attention masking. Report truncated
  document IDs and counts and flag truncated queries. Preserve full source text.
- Take token zero (CLS) from the final hidden state for each row. Compute the
  L2 norm in `f64`, reject zero or non-finite norms, normalize and store as
  `f32`. Reject wrong shapes, non-finite values or stored norms differing
  from 1 by more than `1e-5`. Apply identical checks on reload.
  Never silently repair damaged persisted vectors.

Direct ONNX integration makes preprocessing and pooling inspectable. A
higher-level wrapper would reduce setup work but complicate pinning and parity
diagnostics. The proposed binding is a release candidate, so isolate it in
`embedding` and verify compatibility before accepting measurements.

## Memory and exact retrieval

`Index` owns a validated corpus, `VectorStore`, encoding identity and build
statistics. Documents own strings and optional URL and metadata. The shared
source position indexes both collections. Source IDs remain stable across builds. Never expose row
numbers as public IDs. Require document count = vector row count.

Use one flat row-major `Vec<f32>` and a checked dimension. Row `i` borrows
the slice starting at `i × dimension`. Check offset and byte-count arithmetic
before allocation. At 5,183 rows and 384 components the vector payload is about
7.59 MiB. This avoids one allocation per row. Owned reload costs a read and
allocation but avoids memory mapping lifetimes, alignment and unsafe access.

### Correctness reference

Keep this path available as the ranking oracle and unoptimized timing baseline.

1. Validate K in 1–100, default 10. Return `min(K, document_count)` hits.
   Validate the query once. For each row, multiply components after widening
   to `f64` and sum in a fixed scalar order. The dot product of unit vectors
   implements cosine similarity. Reject non-finite scores.
2. Collect `Hit { row, score }` without copying documents. Sort descending
   by score and then ascending by external ID bytes. Treat signed zeros as
   equal and use exact numeric equality for ties. Approximate equality could
   violate transitive ordering. Use tolerances only for numerical comparisons
   in tests. Fetch documents only for the selected hits.
3. Use a full sort for the initial reference. For N documents of dimension D
   the work is O(ND + N log N) and temporary storage is O(N).

### Optimized exact search

The Stage 4 profile attributed 78% of vector time to scoring. Stage 5
interleaves four independent document sums, preserving the scalar component
order and using the reference loop for up to three remaining rows. Both
paths share validation, full sorting, tie handling and the snapshot format.
The [matched comparison](stage-5.md) supports the interleaved default.
Use `--scorer reference` or `--scorer interleaved` with `search`, `evaluate`
or `bench`. The library selects the same paths with `Index::with_scorer`.
See [ADR 0002](adr/0002-interleaved-scoring.md) for the decision and alternatives.

## Persistence and atomic publication

Use **one immutable snapshot file per destination** on a local filesystem
supporting atomic replacement, with one builder per destination. Multiple files
plus a current-generation pointer would let later indexes evolve independently,
but introduce a second publication boundary and stale-generation cleanup.
A single file requires rewriting the whole snapshot, acceptable at SciFact size.

### Snapshot format v1

Write version 1 explicitly. Reject unknown versions before decoding the payload
and give a rebuild instruction. Bump the format version for incompatible layout
changes. Keep model compatibility checks separate. No migration framework is
needed for this checkpoint.

| Section in order | Contract |
| --- | --- |
| Fixed header | Eight ASCII bytes `RSEINDEX`, little-endian `u32` format version, then three little-endian `u64` byte lengths for manifest, documents and vectors. |
| Manifest | UTF-8 JSON with format and dataset versions, source checksum and schema, count, dimension, scalar type, row order, similarity and encoding contract. Include model ID, revision, model/tokenizer hashes, tokenizer configuration, formatting, instruction, token limits, padding, pooling, normalization, truncation count and runtime provenance. |
| Documents | Canonical internal JSONL in row order, preserving IDs, source text and optional fields. Row position is the mapping. |
| Vectors | Exactly `count × dimension × 4` bytes of little-endian Float32 values in the same order. |
| Digest | 32 raw SHA-256 bytes over all preceding bytes, for accidental corruption detection. |

The exact source SHA-256 identifies the dataset version, including line endings.
The manifest also preserves truncated IDs and the original embedding duration.
The [bundle](../stage1/bundle.json) pins the encoding settings for v1. Resolve
its asset root relative to the descriptor. Require both the supplied encoding
and the snapshot encoding to match the contract compiled into the executable.

**Loader.** Open once and use the same file handle throughout. Check magic,
version, checked length sums against file size, exact EOF and digest before
trusting declared counts. Parse the manifest, verify expected shape and
encoding compatibility, validate document uniqueness, row counts, byte lengths
and every vector. Use bounded reads and checked conversions. Reject truncation,
trailing bytes, invalid values and incompatible formats. Model, tokenizer or
encoding incompatibility requires a vector rebuild. Record runtime and machine
details separately from the encoding contract so a host change alone does
not invalidate an index. Loading never invokes document inference.

**Commit protocol.**

1. Create a unique temporary file in the destination directory. Write all
   sections, flush buffers and sync the file. Reopen through the same loader
   and compare row identities and counts with the validated input.
2. Use [atomic replacement via tempfile](https://docs.rs/tempfile/latest/tempfile/struct.NamedTempFile.html#method.persist)
   on the same filesystem. This replacement is the commit point. Never unlink
   the old file first or fall back to copying. Readers opening the destination
   see a complete old or new file.
3. Before commit, any error aborts the build and removes only its own temporary
   file where possible. A crash can leave an unreferenced temporary file.
   Readers ignore temporary files. After replacement, sync the parent directory
   where supported. If that sync fails report **published, durability uncertain**
   and advise revalidation. The replacement already happened, so reporting an
   ordinary failed build would mislead the caller. Do not claim power-loss
   durability on unverified filesystems. Concurrent writers and automatic
   rollback history are outside the proposal.

## CLI and failure behavior

All CLI commands operate on one explicit snapshot
path. [Stage 4](stage-4.md#reproduction-and-evidence) includes the macOS
counter requirements and reproducible commands.

```text
rust-search-engine build --format beir --corpus corpus.jsonl --bundle bundle.json --index scifact.rse
rust-search-engine search --index scifact.rse --bundle bundle.json --query "How does aspirin affect platelets?" --top-k 10
rust-search-engine interactive --index scifact.rse --bundle bundle.json --top-k 3
rust-search-engine evaluate --index scifact.rse --bundle bundle.json --queries queries.jsonl --qrels qrels/train.tsv
rust-search-engine bench --index scifact.rse --bundle bundle.json --queries dev-queries.jsonl --top-k 10
```

- `build` accepts `beir` or `native` and reports snapshot path, dataset digest,
  counts, truncations, stage timings and throughput after publication.
- `search` rejects blank queries and enforces a 4,096-byte UTF-8 input cap
  before tokenization. Within the cap report token truncation. Return ordered
  results with ID, title, content, optional URL and metadata, similarity score,
  query truncation and elapsed time. Omit absent fields. Scores are similarities.
- `interactive` borrows the index and mutable ONNX session for the entire
  prompt loop. Each line calls the same `Index::search` as `search`. Report
  invalid queries and retry. Stop on EOF, `exit`, `quit` or operational failure.
  Display titles (ID if blank), similarities, available URLs and short excerpts.
- `evaluate` selects only query IDs with development judgments. `bench` takes
  the corresponding preselected development queries and fixes K at 10.
  Use [the preparation script](../stage4/prepare.py) for both commands.
  Both emit JSON reports with configuration and workload identity.
- Write JSON to stdout except for the human-readable interactive session.
  Send progress, warnings and diagnostics to stderr.
  Use a typed error enum for usage, invalid data, missing assets,
  inference, incompatible or corrupt snapshots, I/O and evaluation failures.
  Preserve underlying errors with the path, line, document ID, batch or
  expected versus observed shape as applicable. No panics on external input.
- Use exit 0 for success, 2 for invalid CLI arguments, 1 for operational
  failure and 3 for the post-commit durability warning. Make publication state
  explicit if output reporting fails after commit. Never retry a failed build
  automatically or emit partial results as a successful run.

## Dependencies and verification

Stage 3 uses Serde derive for the manifest and CLI results, `serde_json`
with `float_roundtrip` for numeric metadata, `clap` for arguments and `tempfile`
for publication. `Cargo.lock` records resolved versions. Use locked builds and
verify offline operation after explicit setup.

| Dependency | Why include it |
| --- | --- |
| [ort 2.0.0-rc.15](https://docs.rs/crate/ort/2.0.0-rc.15/features) | Rust session and tensor bindings avoid handwritten native FFI. Disable defaults and request `std`, `load-dynamic` and `api-24`. [Initialize from the local library path](https://docs.rs/ort/latest/ort/environment/fn.init_from.html) to avoid build-time binary downloads. |
| [ONNX Runtime CPU 1.24.4](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4) | Executes the pinned graph locally. Its [C header](https://github.com/microsoft/onnxruntime/blob/v1.24.4/include/onnxruntime/core/session/onnxruntime_c_api.h) specifies API 24. Validate library loading on the target OS. |
| [tokenizers 1.0.1](https://docs.rs/crate/tokenizers/1.0.1/features) | Load the publisher's tokenizer JSON locally including legacy conversion, normalization and WordPiece. Leave HTTP disabled. Avoid reimplementing model-specific tokenization. |
| [serde](https://serde.rs/) with derive and [serde_json](https://docs.rs/serde_json/) | Typed data contracts and JSON/JSONL parsing, manifests and CLI reports. Keep binary vector encoding explicit. |
| [clap](https://docs.rs/clap/) with derive | Subcommands, required paths, help and argument validation without a manual parser. |
| [thiserror](https://docs.rs/thiserror/) | Preserve typed library errors and their causes without repetitive formatting code. |
| [sha2](https://docs.rs/sha2/) | Stream SHA-256 checksums for artifacts and snapshot integrity. |
| [tempfile](https://docs.rs/tempfile/) | Unique sibling files, cleanup on ordinary abort and atomic replacement. Also isolates integration test directories. |

Use the standard library for buffered I/O, little-endian conversion, collections,
sorting and monotonic timing. No search library, database, tensor math crate
as a direct dependency, benchmark framework or HTTP stack is needed.
For independent fixtures only, use a separate versioned local CPU environment
with PyTorch and Transformers to run the publisher's original weights. Record
their versions and input hashes with the reference data. These tools are
unnecessary for normal Rust builds or runtime.

## Verification and measurements

### Correctness and failure tests

| Check | Evidence required |
| --- | --- |
| Ingestion | Cover both schemas, optional fields, malformed last record, missing fields and distant duplicates. A counting encoder must see zero calls on invalid input. |
| Model parity | Compare token IDs and masks exactly and normalized embeddings against independent CPU fixtures for queries, passages, mixed padding, Unicode and token-limit boundaries. Require maximum absolute component error ≤ 1e-4, including single versus batched inference. Reject bad shapes, zero norms, NaN and infinity. Investigate mismatches before revising tolerances. |
| Ranking | Hand-computed orthogonal, identical, opposite and tied vectors, ties across K, bytewise IDs, reordered rows, K = 0, 1, 100, 101 and K above corpus size. Check exact IDs and order, with absolute score tolerance 1e-6. |
| Persistence | Round-trip IDs, text, metadata and rankings. Test wrong version, model drift, truncation, overflowed lengths, invalid rows and corrupt digests. Recompute checksums in structural fixtures to exercise deeper checks. |
| Publication | Inject inference, write, validation and replacement errors with and without an old index. Check that the previous file stays byte-identical and loadable or the path remains absent. Test a reader across replacement, interrupted staging and the distinct post-commit warning. |
| Offline CLI | After explicit setup, deny external network access. Build SciFact, exit, reload and search in a fresh process without document inference. Check JSON, diagnostics and status codes. Missing assets must produce local errors. |
| Evaluation | Use a tiny judged fixture with known metric values, missing hits and malformed references. Keep model-free tests runnable without model files. Require a separate real-model run for milestone evidence. |

Use `cargo fmt --check`, `cargo clippy` and `cargo test` once implementation
is authorized. Numerical correctness tolerances are separate from provisional
performance goals.

### SciFact and baseline protocol

Follow the [approved methodology](benchmarks.md). The small-corpus baseline
uses the following settings.

- Use the full SciFact corpus. Derive development queries from unique IDs in
  [SciFact train judgments](https://huggingface.co/datasets/BeIR/scifact-qrels),
  joined to `queries.jsonl` and sorted by ID. Record selection and checksums.
  Reject missing query or document references and conflicting judgments.
  Reserve official test queries and judgments for later final reporting.
- For each judged query retrieve 100 hits once. Compute NDCG@10 with log-base-2
  discount and ideal ordering, Recall@100 and reciprocal rank through 10
  (zero for a miss). Use positive judgments as relevant for binary SciFact,
  unjudged documents as nonrelevant and average per query. Report query count
  and label scores as development results.
- Run locked release builds, one client sequentially, K = 10, no result cache.
  Start with one untimed warm-up pass and three measured passes in fixed order.
  Record per-query samples, errors, P50/P95/P99 by nearest rank, successful
  throughput and variation across passes. Report cold startup separately.
- **Vector profile** — Precompute queries outside timing. Use a monotonic
  clock from vector submission through ranked IDs and scores, including Top-K.
  Consume results outside the timing interval.
- **Local text diagnostic** — With a loaded session, time the same path used
  by the CLI from raw query through document lookup and JSON serialization.
  Report tokenization and ONNX separately. Also measure fresh CLI process
  launch through complete output and exit with an external timer. Neither
  timing satisfies the later hybrid or HTTP profiles.
- Record machine and software versions, resource limits, thread counts,
  corpus and model identity, build and inference time, CPU time, vector
  capacity, builder peak RSS and disk bytes per the [measurement definitions](benchmarks.md#memory-and-storage).
  Record peak CLI RSS separately from later server RSS.
  Retain raw results, commands and limitations. No numerical performance
  target gates Milestone 1.

### CPU time versus latency

Use a monotonic elapsed clock for per-query latency percentiles. For mean CPU
cost, read cumulative process user and system CPU time across all threads
immediately before and after each measured pass. Use an OS process counter
or profiler with the same boundaries. Report
`(Δuser_ms + Δsystem_ms) / completed_queries` for error-free passes.
Record failures separately and exclude failed runs from speedup claims.

Exclude loading, warm-up, query precomputation and report writing from the
vector pass. Include tokenizer and ONNX work in the separate warm text pass.
Keep unrelated work outside the measured process. Report whole-command CPU
separately if measured externally, since it includes startup. Document tool,
units, resolution, query count and thread settings. If the counter is coarse,
repeat the same workload within a longer pass. CPU time can exceed wall time
when several threads run concurrently.
