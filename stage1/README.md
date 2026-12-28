# Stage 1 — local ONNX compatibility

**Passed on 2026-12-28.** Three tests passed with network access denied.
This checks compatibility on one host and seven examples. It provides no
retrieval quality, performance or cross-platform guarantees. The developer
accepted these results. [Stage 2](../docs/stage-2.md) retains this reference
check against the application library.

## Review summary

The pinned Rust and ONNX stack passed the [compatibility criteria](../docs/architecture.md#correctness-and-failure-tests).
The largest embedding difference was about 400 times smaller than the allowed
error. The main integration finding is that the tokenizer can omit an
unpadded row's mask. The ONNX graph always requires one. Preserve the
all-ones fallback when the encoder moves into the application.

Review the [measurements](#what-was-measured), [findings and fix](#rust-and-onnx-observations)
and [dependency versions](#run-provenance). The final network-denied test run
produced the following output excerpt.

```text
test reject_invalid_output ... ok
test fail_closed_on_asset_errors ... ok
last_hidden_state [7, 512, 384]
max errors: reference=2.4959445e-7 single_vs_batch=1.1920929e-7 norm=1.6196545216118352e-8
test offline_parity ... ok
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 6.36s
```

Formatting and Clippy with warnings denied also passed. The elapsed time
above covers the test suite and cannot be used as an inference latency.

## Reproduce on macOS ARM64

Run from the repository root. The tested host used macOS 27.2.1, Rust and
Cargo 1.101.0 and Python 3.14.7. Setup requires network access, curl and Python
with venv. All large files and the generated fixture stay in ignored `.stage1/`.

```sh
python3 -m venv .stage1/venv
.stage1/venv/bin/python -m pip install --only-binary=:all: -r stage1/requirements.txt
cargo fetch --locked --target aarch64-apple-darwin
python3 stage1/prepare.py
```

The [setup script](prepare.py) checks [SHA-256 pins](assets.json) for all
assets, including cached files. The [BGE-small-en-v1.5 model](https://huggingface.co/BAAI/bge-small-en-v1.5)
and tokenizer use BAAI revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
(MIT). [Microsoft ONNX Runtime 1.24.4](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4)
is MIT licensed. Keep the archive's license and third-party notices. The
ONNX graph and runtime archive hashes match the published values in the
[design](../docs/architecture.md#candidate-artifacts). Other hashes were
recorded from this pinned download. Investigate a mismatch before replacing
any pinned file.

Generate the reference locally, then run the full acceptance suite. Cargo's
`--offline` controls dependency resolution. The macOS sandbox separately
denies network access to the test process and its children.

```sh
.stage1/venv/bin/python stage1/reference.py
sandbox-exec -p '(version 1)(allow default)(deny network*)' cargo test --offline --locked --lib --test onnx -- --include-ignored --skip synthetic_100k --nocapture
cargo fmt --check
cargo clippy --all-targets --locked --offline -- -D warnings
```

Plain `cargo test` skips the large-asset test. With assets already prepared,
`cargo test --offline --locked --test onnx -- --include-ignored --nocapture`
also works under an existing network restriction. No Python process participates
in Rust inference.

## What was measured

The [reference generator](reference.py) uses original Safetensors weights,
the Python BERT tokenizer and individual PyTorch CPU forwards in evaluation
mode. It records raw cases, token IDs, masks and normalized CLS vectors.
The [Rust test](../tests/onnx.rs) independently constructs the query prefix
and title/body input, loads the tokenizer JSON and runs the ONNX graph on CPU
with one intra-op thread. It compares all seven single inputs and one mixed
batch to the same references.

| Check | Observed in final network-denied run | Acceptance |
| --- | --- | --- |
| Token IDs and attention masks | Exact matches for all 14 rows, including right padding | Exact |
| Output per input | 384 finite Float32 values after CLS pooling | 384 finite values |
| Maximum absolute component difference vs PyTorch | 2.4959445e-7 | ≤ 1e-4 |
| Maximum absolute single vs batch difference | 1.1920929e-7 | ≤ 1e-4 |
| Maximum absolute unit norm error | 1.6196545e-8 | ≤ 1e-5 |
| Invalid vectors | Rejected wrong dimension, zero, NaN and infinity | Reject |
| Asset verifier | Rejected missing file and incorrect checksum | Fail locally |

Cases cover two queries, a titled document, untitled Unicode content and
three boundary documents with distinct first and last tokens. Input lengths
including special tokens were 18, 10, 15, 12, 511, 512 and 513. Right truncation
reduced the last to 512. The batch output was `[7, 512, 384]`.

### Rust and ONNX observations

- The graph requires three Int64 tensors of shape `[batch, sequence]` named
  `input_ids`, `attention_mask` and `token_type_ids`. A single sequence uses
  zero type IDs. The tokenizer represents an unpadded mask as `None`. The
  first run failed on this case. Supply ones for that row and preserve zeros
  on padded positions. The independently checked masks catch either mistake.
- `last_hidden_state` contains a vector for **every token**. Rust borrows the
  output slice from the session result, selects the first 384 values of each
  sequence (CLS), and returns owned vectors. Those vectors survive after the
  session output is dropped. Accumulating the norm in `f64` reduces rounding
  error before storing the normalized components as `f32`.
- The experiment uses development dependencies, a checksum map and a generated
  fixture instead of building a production asset loader. The graph, runtime
  and tolerances follow the approved design. No ingestion code was added.

### Run provenance

- [Cargo.lock](../Cargo.lock) pins ort and ort-sys 2.0.0-rc.15 (API 24),
  tokenizers 1.0.1, serde 1.0.230, serde_json 1.0.157 and sha2 0.10.9.
- [Reference environment](requirements.txt) includes PyTorch 2.10.0,
  Transformers 4.57.6 and safetensors 0.8.0.
- Generator SHA-256 `14f9e07f5cc038b9e2aaacc60852e2d0a04d8088846bd6601133e44dd6700823`.
  Generated `.stage1/reference.json` SHA-256
  `1d5b8240104d78e4df79b4009dec0d2172406efb934ebb5a63c9b849cd27d7fd`.
  These identify this run. Compare regenerated vectors using the numerical
  tolerances above.
