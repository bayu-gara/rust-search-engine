# Stage 3 — offline snapshots and CLI

**Completed and approved.** This run covers persistence and restart
correctness on macOS ARM64.

## Full SciFact run

The [in-memory reference](../tests/scifact.rs) ran the final Stage 2 library
at `061ab85` with extra output for all ten scores. It validated 5,183 records,
embedded them in 353.58 s and flagged 455 truncated inputs. The separate
release CLI built the [same corpus](stage-2.md#reproduction) with macOS
network access denied. After the builder exited, a fresh CLI process ran
“How does aspirin affect platelets?” against the persisted snapshot.

| Check | Observed |
| --- | --- |
| Documents and embeddings | 5,183 of each, 455 truncated inputs, full source text retained |
| CLI build | 365.83 s overall, 365.27 s in the batch loop, 14.17 documents/s overall |
| Snapshot | 16,029,349 bytes including 7,961,088 bytes of raw Float32 vectors |
| Restart | 0 document embeddings generated, query untruncated |
| Retrieval | 10/10 IDs in identical order, maximum absolute score difference 0 |

[The CLI test](../tests/cli.rs) stores the ten reference pairs and checks
the corpus checksum, row count, truncations, exact order, score tolerance
of 1e-6 and encoder count. The query is unjudged. The two builds overlapped
for part of their execution. These timings are single-run observations.
No official judgments or performance targets were evaluated.

A separate Python standard-library check decoded the binary header, verified
the SHA-256 trailer, matched the manifest against the bundle and source digest,
and compared every stored document with the original BEIR fields. All 5,183
rows matched. Maximum absolute unit-norm error was 1.55e-8 (limit 1e-5).
The full CLI build began before the final source-schema equality check in
staging and the default K were added. The independent check confirmed BEIR
in the published manifest. The final release suite exercised both changes
on the small corpus and used default K for the full reload.

## Failure and regression evidence

- [Snapshot tests](../src/snapshot/tests.rs) rejected short files, trailing
  bytes, bad magic, unknown versions, overflowing lengths and checksum damage.
  Recomputing the digest after edits exercised deeper checks for incompatible
  model or tokenizer settings, normalization, layout, duplicate IDs, invalid
  truncation metadata and non-finite or non-unit rows.
- Injected inference, partial write, validation and rename failures left the
  destination absent or the old file byte-identical and loadable. An open
  reader retained its old file across replacement. Simulated parent sync
  failure left a readable new file and returned the distinct durability error.
- [CLI tests](../tests/cli.rs) checked usage errors, validation before model
  access, incompatible bundles, failed rebuilds, missing inputs and a real
  two-document restart with the source removed. Identical embeddings tied
  by ID. Optional fields and query truncation survived the CLI boundary.
- [ONNX parity](../tests/onnx.rs) retained the [Stage 2 errors](stage-2.md#acceptance-results)
  against the independent fixture. Formatting and Clippy with warnings denied passed.
  All 21 model-free tests passed. The network-denied release suite passed
  24 tests including those 21, ONNX parity, small CLI restart and SciFact
  reload. The full in-memory reference passed separately.

## Implementation notes

- The [v1 layout and commit protocol](architecture.md#snapshot-format-v1)
  use one sibling temporary file. Rust drops the temporary file on ordinary
  early returns via `?`. Successful `persist` consumes it and replaces the
  destination. Exit 1 reports operational errors, 2 usage errors and 3
  publication with uncertain durability. Revalidate after exit 3. If stdout
  fails after publication, the CLI reports that the snapshot already exists.
- The [loader](../src/snapshot.rs) takes only a path. The approved design
  sketched an encoding parameter. With one verified model, the binary checks
  both manifest and local bundle against the same compiled contract. Loading
  has no encoder dependency. The CLI counts document embeddings in the encoder.
  The source SHA-256 serves as the dataset version.
- Build verification briefly owns both the original and reloaded index.
  This fits SciFact. Assume one writer, immutable published files and a local
  filesystem supporting atomic replacement. SHA-256 detects accidental damage.
  Power-loss recovery and concurrent writers were outside this test.
- Rust 1.101.0, `clap` 4.6.10, `tempfile` 3.27.0, Serde 1.0.230 and
  `serde_json` 1.0.157 with float round trips. The [model stack](../stage1/README.md)
  and scalar Float64 full-sort reference are unchanged.

## Reproduce

Complete [native setup](../README.md#set-up-the-current-checkout),
[prepare SciFact](../README.md#prepare-scifact) and generate the
[independent reference fixture](../stage1/README.md#reproduce-on-macos-arm64).
Run from the repository root. The first
corpus test recomputes the in-memory reference. The CLI build replaces
`.stage1/scifact.rse`. The last test command skips only the expensive
in-memory rebuild and includes the fresh-process search.

```sh
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline
cargo test --locked --offline --release --test scifact -- --ignored --nocapture
cargo build --locked --offline --release
sandbox-exec -p '(version 1)(allow default)(deny network*)' target/release/rust-search-engine build --format beir --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json --index .stage1/scifact.rse
sandbox-exec -p '(version 1)(allow default)(deny network*)' cargo test --release --locked --offline --lib --bins --test retrieval --test onnx --test cli -- --include-ignored --skip synthetic_100k --nocapture
```
