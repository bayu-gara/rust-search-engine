# Stage 2 — ingestion and exact retrieval

**Stage 2 approved.** This report covers the in-memory library.
[Stage 3](stage-3.md) rechecks the final implementation against a persisted index.

## Acceptance results

On macOS ARM64 with Rust 1.101.0, 11 tests passed under an explicit macOS
network denial. The independent SciFact run is described below. Formatting
and Clippy with warnings denied passed.

| Evidence | Result |
| --- | --- |
| Two unit tests | Rejected missing or mismatched assets, invalid dimensions, invalid norms, non-finite values and overflowing storage size. |
| [Eight model-free integration tests](../tests/retrieval.rs) | Native and BEIR parsing, byte-preserving digest, optional fields, invalid final record and duplicate IDs, batch count and failure handling, exact scoring, ties and invalid queries passed. Invalid corpus fixtures triggered zero encoder calls. |
| [ONNX integration test](../tests/onnx.rs) | All seven Stage 1 examples matched independent token IDs and masks individually and in a padded batch. Nine source documents exercised an eight-row batch and a final singleton. Stored rows matched the reference and only the over-limit document was flagged. A long query also reported truncation. |

| Maximum error | Observed | Limit |
| --- | ---: | ---: |
| Component vs PyTorch | 2.4959445e-7 | 1e-4 |
| Single vs padded batch | 1.1920929e-7 | 1e-4 |
| Unit norm | 1.6196545e-8 | 1e-5 |

All three maxima match the [Stage 1 run](../stage1/README.md#what-was-measured).
The model, tokenizer, CPU settings and tolerances are unchanged. The only new
direct dependency is `thiserror` 2.0.27, already in the lockfile.

### Full SciFact smoke test

A separate locked, offline release test passed on all 5,183 documents.
One vector per document gives 7,961,088 raw bytes (about 7.59 MiB).
The batch loop reported 316.68 seconds, 16.4 documents/s and 455 truncated
encoder inputs (8.8%). Original content remains intact. These are observations
from one build, with other work running on the host. Stage 4 will establish
controlled baseline measurements.

The manual query “How does aspirin affect platelets?” returned ten ordered
hits. The first three were as follows.

| ID | Similarity | Topic from title |
| --- | ---: | --- |
| 17897801 | 0.761201 | Abciximab and platelet-rich clots |
| 44387884 | 0.753015 | Platelet activation in type 2 diabetes |
| 5238341 | 0.745500 | Platelets, thrombosis, inflammation and cancer |

The titles match the broad topic but do not establish aspirin-specific
relevance. This was an unjudged exercise of the search path. No official
relevance scores were computed.

The corpus run began before the final Clippy cleanup changed the row view
from exact chunks to fixed-size array slices and added a row-count guard.
The network-denied 11-test suite exercised the final code, including a
real two-batch build and search. The full corpus was run once.

## Engineering findings

- [Validation](../src/document.rs) reads a buffered source once. Only a
  successfully validated corpus can enter [batching](../src/lib.rs). On an
  error Rust drops the partial buffers. A reader has no inherent filename,
  so diagnostics identify the line and field. Callers supply file context.
- [The encoder](../src/embedding.rs) retains the all-ones fallback when a
  mask is absent. A 512-token output alone cannot reveal truncation. Rows
  that fill the limit get a second tokenization without truncation to
  distinguish an exact fit from lost input. This adds work for long rows.
- [Exact search](../src/vector.rs) reads fixed-width rows from one flat
  Float32 buffer, widens operands before multiplying and accumulates in
  Float64. Full sorting uses descending score and ascending UTF-8 ID for
  exact ties. A near-tie test guards against using an epsilon for ranking.
- The design sketched an explicit row ID. The library instead pairs rows
  and documents by their shared source position and returns a borrowed
  document with each score. No document text is copied into the hit list.
  The type fixes the verified dimension at 384. Persistence metadata,
  generic model selection and a CLI remain outside this stage.

## Reproduction

Prepare the [local assets and Python fixture](../stage1/README.md#reproduce-on-macos-arm64).
From the repository root run the following checks.

```sh
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
sandbox-exec -p '(version 1)(allow default)(deny network*)' cargo test --offline --locked --lib --test retrieval --test onnx -- --include-ignored --skip synthetic_100k --nocapture
```

For the separate [full-corpus smoke test](../tests/scifact.rs), download the
[BEIR SciFact archive](https://github.com/beir-cellar/beir#beir-datasets)
during setup. Verify the published archive MD5 `5f7d1de60b170fc8027bb7898e2efca1`.
Only the corpus is needed. Keep official test queries and judgments held out.

```sh
curl -fLsS -o .stage1/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
md5 -q .stage1/scifact.zip
unzip -n .stage1/scifact.zip scifact/corpus.jsonl -d .stage1
shasum -a 256 .stage1/scifact/corpus.jsonl
cargo test --release --offline --locked --test scifact -- --ignored --nocapture
```

Corpus SHA-256 `dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6`.
The smoke test rebuilds all embeddings in memory on every invocation.
