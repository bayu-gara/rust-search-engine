# Linux container verification

Milestone 1 is complete. This packaging check exercises the same offline
CLI, BGE-small-en-v1.5 encoding, 384-dimensional Float32 rows, exact scorers
and snapshot v1 on three targets. See the [Docker quick start](../README.md#docker-quick-start).

## Runtime and storage

- [Dockerfile](../Dockerfile) uses a digest-pinned Rust 1.100.1 builder and
  `cargo build --release --locked`. The final Debian Bookworm image contains
  the CLI, bundle descriptor and runtime dependencies. It defaults to a
  non-root UID. Supply your own UID/GID to write host-owned snapshots.
- [Preparation](../stage1/prepare.py) selects the native platform by default.
  For Docker pass the container target explicitly. `--inference-only` skips
  Python reference weights. The runtime and model stay in the host's ignored
  `.stage1/` directory, mounted read-only. Use a writable index directory
  during publication and mount it read-only during search.
- [Microsoft's CPU archives](https://github.com/microsoft/onnxruntime/releases/expanded_assets/v1.24.4)
  are pinned to ONNX Runtime **1.24.4** (MIT). The [SHA-256 manifest](../stage1/assets.json)
  pins the published archives and extracted libraries. Setup verifies each
  archive before extraction. Repeated setup verifies the existing library
  without overwriting a file mapped by a running process. Rust verifies the
  selected library, model and tokenizer at startup. Keep the extracted
  license and third-party notices.
- The [encoding descriptor](../stage1/bundle.json) is unchanged. Runtime
  selection depends on the compiled target and leaves the snapshot portable.
  The Linux images support indexing, search and development evaluation.
  `bench` and the Stage 5 profiling scripts depend on macOS process counters.

| Target | Runtime package | Execution tested |
| --- | --- | --- |
| macOS ARM64 | `onnxruntime-osx-arm64-1.24.4` | Native, Rust 1.101.0 |
| Linux ARM64 | `onnxruntime-linux-aarch64-1.24.4` | Docker Desktop Linux VM on Apple Silicon |
| Linux AMD64 | `onnxruntime-linux-x64-1.24.4` | Docker Desktop emulation on Apple Silicon |

## Measured compatibility

On 2026-12-29, Docker Engine 29.10.2 ran each CLI command with
`--network none` and no image pulls. Native macOS processes used
`sandbox-exec` with network denial. Image builds and artifact downloads
were separate setup steps.

Each target built the same [nine documents](../examples/documents.jsonl)
in two batches. After removing the test's temporary input, each target read
each writer's index in a fresh process per query. Two queries returned all
nine IDs in identical order across all nine writer/reader pairs. Every
search reported zero document embeddings generated.

Maximum absolute differences relative to the native macOS build and search
are shown below. Component differences compare document vectors. Score
differences cover both queries across all nine ranks.

| Snapshot writer | Vector component | Score on macOS | Score on Linux ARM64 | Score on Linux AMD64 |
| --- | ---: | ---: | ---: | ---: |
| macOS | 0 | 0 | 8.49e-8 | 6.51e-8 |
| Linux ARM64 | 2.38e-7 | 6.79e-8 | 8.18e-8 | 7.51e-8 |
| Linux AMD64 | 1.27e-7 | 7.10e-8 | 7.02e-8 | 7.82e-8 |

Both Linux containers also searched the existing macOS-built 5,183-document
SciFact snapshot for “How does aspirin affect platelets?”. All ten IDs
matched the [reference](../tests/cli.rs). Maximum absolute score differences
were 1.89e-8 on ARM64 and 5.47e-8 on AMD64. Both checks stayed within the
approved 1e-4 component and 1e-6 score tolerances. The native network-denied
release suite passed 34 tests, including ONNX fixture parity, restart and
interactive search. The interactive test removes the temporary snapshot and
bundle descriptor after the first prompt, then checks query recovery, score
agreement with JSON, URLs, Unicode excerpts and exit. A separate session
checks EOF without a trailing newline.

### Full SciFact rebuild and interactive checks

The native macOS and Docker Linux ARM64 builds each embedded 5,183 documents,
reported the same 455 truncated IDs and produced 15.29 MiB snapshots. Maximum
absolute difference across all vector components was 2.68e-7. The Linux build
took 22 min 37 s on this VM. The first attempt exited with a bus error while
setup re-extracted a loaded library. After the setup fix, repeating preparation
during the build left the verified library unchanged and the build completed.

Reading the Linux snapshot on macOS and Linux ARM64 returned the same first
three IDs for the aspirin query with zero document re-embeddings. Maximum
score differences from the native build and search were 7.04e-8 and 8.11e-8,
respectively. Both systems ran all three README example queries interactively.
Both Docker targets ran `interactive` with `-it --network none`. The
[README](../README.md#reproduce-the-benchmarks) evaluation and timing commands
also ran on macOS against a fresh native snapshot. Each scorer matched all
80,900 archived development IDs and scores exactly. These command checks ran
alongside Docker indexing and do not replace the paired performance results.

Linux ARM64 logged an ONNX Runtime warning about an unknown CPU vendor in
the VM. Inference succeeded. Native AMD64 hardware, a full AMD64 SciFact
rebuild and controlled Linux timings were outside this check. Near-ties on other
inputs may be sensitive to small numerical differences.

## Repeat on macOS ARM64

Use Python 3.12+, curl, Rust and Docker Desktop with AMD64 emulation.
The test uses local images and deletes only its temporary fixture directory.

```sh
cargo build --release --locked
python3 stage1/prepare.py --inference-only
for arch in arm64 amd64; do
  docker build --platform "linux/$arch" -t "rse-m1:$arch" .
  python3 stage1/prepare.py --target "linux/$arch" --inference-only
done
python3 tests/portability.py arm64 amd64
```

For the separate SciFact check, follow the [native setup and build](../README.md#set-up-the-current-checkout)
and run the following command for each prepared architecture.

```sh
arch=arm64
docker run --rm --network none --pull=never --platform "linux/$arch" \
  --user "$(id -u):$(id -g)" -v "$PWD/.stage1:/app/.stage1:ro" \
  "rse-m1:$arch" search --bundle stage1/bundle.json --index .stage1/indexes/native-scifact.rse \
  --query "How does aspirin affect platelets?" --top-k 10
```
