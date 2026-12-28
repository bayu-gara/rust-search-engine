# Offline semantic search in Rust

An independent search infrastructure project exploring exact vector retrieval,
reliable index publication and the cost of local inference. The Rust CLI
validates JSONL, embeds documents with ONNX Runtime and publishes a reusable
binary index. A new process can search it without the corpus or another
embedding pass. Results include original text, IDs, similarity scores and
available source links.

[Run with Docker](#docker-quick-start) · [Native macOS setup](#set-up-the-current-checkout) ·
[Interactive search](#interactive-search) · [Tests](#run-tests) ·
[Reproduce benchmarks](#reproduce-the-benchmarks)

**The experiment** — Can we make exhaustive search faster without changing
the ranking? On an Apple M5, interleaving four document scores reduced
SciFact vector P95 from **0.984 to 0.537 ms**. All 80,900 ranked IDs and
scores matched the scalar reference. Warm text P95 fell **4.0%**, a smaller
gain because query inference dominates that path.

## Results

Measured on macOS ARM64 with one sequential client, K = 10 and no result cache.
Each scorer processed
9,708 timed queries per profile over four paired trials in alternating order.
Both versions used the same 5,183-document SciFact snapshot and 809 development
queries. The [Stage 5 report](docs/stage-5.md) includes raw samples, commit
IDs, timing boundaries and variation across trials.

| SciFact measurement | Scalar reference | Four rows, default |
| --- | ---: | ---: |
| Mean scoring and hit collection | 0.737 ms | 0.308 ms |
| Vector retrieval P50 / P95 / P99 | 0.938 / 0.984 / 1.183 ms | 0.512 / 0.537 / 0.568 ms |
| Vector queries/s | 1,061 | 1,936 |
| Vector CPU/query | 0.941 ms | 0.518 ms |
| Warm text P95, including ONNX and JSON | 5.607 ms | 5.383 ms |
| Maximum process RSS across trials | 281.23 MiB | 281.70 MiB |

**Relevance** — NDCG@10 **0.747**, Recall@100 **0.965** and MRR@10
**0.714** on SciFact training judgments used for development. Each query
retrieved 100 candidates. The official test split remains held out.

**Scale check** — On 100,000 seeded synthetic vectors, vector P95 fell from
19.735 to 11.503 ms. This measures computation and memory behavior only.
It provides no evidence about semantic quality.

## Docker quick start

From the repository root, use Docker running Linux containers, Python 3.12+
and curl. Set `arch=arm64` for Apple Silicon or Linux ARM64, or `arch=amd64`
for x86-64. Keep the same shell for the following commands.

### Prepare the image and model

```sh
arch=arm64
docker build --platform "linux/$arch" -t "rse-m1:$arch" .
python3 stage1/prepare.py --target "linux/$arch" --inference-only
mkdir -p .stage1/indexes
```

The image contains the CLI. Setup downloads and verifies the pinned BGE model,
tokenizer and ONNX Runtime 1.24.4 for the selected CPU. These files stay in
`.stage1/` on the host. After setup, every container below runs offline.

### Build the small demo and get JSON

The [nine-document sample](examples/documents.jsonl) lets you try both modes
without waiting for SciFact indexing.

```sh
docker run --rm --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/examples:/input:ro" \
  -v "$PWD/.stage1/indexes:/indexes" "rse-m1:$arch" build \
  --bundle stage1/bundle.json --format native --corpus /input/documents.jsonl \
  --index /indexes/demo.rse

docker run --rm --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/.stage1/indexes:/indexes:ro" \
  "rse-m1:$arch" search --bundle stage1/bundle.json --index /indexes/demo.rse \
  --query "How can I reuse database connections?" --top-k 3
```

Expect `pool` first and `document_embeddings_generated: 0` during search.
Each container exits independently. The snapshot persists on the host at
`.stage1/indexes/demo.rse`. Only the build needs write access to the index.

### Interactive search

```sh
docker run --rm -it --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/.stage1/indexes:/indexes:ro" \
  "rse-m1:$arch" interactive --bundle stage1/bundle.json --index /indexes/demo.rse --top-k 3
```

At **What do you want to find?** try `How do I restore a backup?` and
`How can I reuse database connections?`. Docker's `-it` connects the terminal.
The CLI loads the snapshot and ONNX session once, then embeds each query.
It prints ranks, titles, similarity scores, source URLs when supplied and
excerpts of up to 200 characters. Invalid queries return you to the prompt.
Type `exit` or `quit`, or press Ctrl-D on an empty line to end the session.

For the research corpus, continue to [prepare SciFact](#prepare-scifact).
See [portability checks](docs/portability.md) for tested platforms and
numerical differences.

## Set up the current checkout

For **native macOS on Apple Silicon**, use Rust and Cargo (tested with
1.101.0), Python 3.12+ (tested with 3.14.7), curl and unzip. Run from the
repository root. Docker users can skip this step.

```sh
cargo fetch --locked --target aarch64-apple-darwin
python3 stage1/prepare.py --inference-only
mkdir -p .stage1/indexes
cargo build --release --locked --offline
```

## Prepare SciFact

After either setup, download the BEIR dataset on the host with curl and unzip.
The Python script verifies the archive and selects 809 development queries
using training judgments. The official test split remains held out.

```sh
curl -fLsS -o .stage1/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
python3 stage4/prepare.py
unzip -n .stage1/scifact.zip scifact/corpus.jsonl -d .stage1
```

Choose one platform below. Build **once**, then use either search command
offline. A successful build replaces its destination. The original
[macOS build](docs/stage-4.md#construction-storage-and-memory) took 322 seconds
for 5,183 papers and produced a 15.29 MiB snapshot. For your own collection
use `--format native`, the [JSONL schema](SPEC.md#functional-requirements-and-acceptance)
and a separate index path.

### Native macOS

```sh
target/release/rust-search-engine build --format beir \
  --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json \
  --index .stage1/indexes/native-scifact.rse

target/release/rust-search-engine search --index .stage1/indexes/native-scifact.rse \
  --bundle stage1/bundle.json --query "How does aspirin affect platelets?" --top-k 3

target/release/rust-search-engine interactive --index .stage1/indexes/native-scifact.rse \
  --bundle stage1/bundle.json --top-k 3
```

### Docker

Use the same `arch` as in the quick start. Allow time for indexing. The
[Linux ARM64 verification run](docs/portability.md#full-scifact-rebuild-and-interactive-checks)
took about 23 minutes in Docker Desktop. If you already built the native
snapshot, skip the Docker build below and use `/indexes/native-scifact.rse`
for both commands.

```sh
docker run --rm --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/.stage1/indexes:/indexes" \
  "rse-m1:$arch" build --format beir \
  --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json \
  --index /indexes/scifact.rse

docker run --rm --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/.stage1/indexes:/indexes:ro" \
  "rse-m1:$arch" search --bundle stage1/bundle.json --index /indexes/scifact.rse \
  --query "How does aspirin affect platelets?" --top-k 3

docker run --rm -it --network none --platform "linux/$arch" --user "$(id -u):$(id -g)" \
  -v "$PWD/.stage1:/app/.stage1:ro" -v "$PWD/.stage1/indexes:/indexes:ro" \
  "rse-m1:$arch" interactive --bundle stage1/bundle.json --index /indexes/scifact.rse --top-k 3
```

### Example SciFact queries

- How does aspirin affect platelets?
- What is the relationship between smoking and lung cancer?
- How does exercise affect insulin sensitivity?

The first query returned these hits on macOS, condensed from the JSON response.

| ID | Similarity | Topic |
| --- | ---: | --- |
| 17897801 | 0.761201 | Abciximab and platelet-rich clots |
| 44387884 | 0.753015 | Platelet activation in type 2 diabetes |
| 5238341 | 0.745500 | Platelets, thrombosis, inflammation and cancer |

These papers concern platelets. Their ranks alone cannot establish an effect
of aspirin. The engine retrieves evidence and leaves interpretation to the
caller. Each single-query process reloads the model and snapshot. The [fresh-process
measurement](docs/stage-4.md#query-performance) included startup and averaged
465 ms with the reference scorer.

## Run tests

After native setup, run the model-free suite and the CLI integration tests.
The latter build temporary indexes and exercise restart, failed publication,
interactive recovery and EOF. They skip the separate full-corpus restart fixture.

```sh
cargo test --locked --offline
cargo test --release --locked --offline --test cli -- --include-ignored --skip offline_scifact_reload
```

For additional checks see [independent ONNX parity](stage1/README.md),
[full-corpus restart](docs/stage-3.md) and [cross-platform snapshot tests](docs/portability.md#repeat-on-macos-arm64).

## Reproduce the benchmarks

On macOS, prepare SciFact and build the native index above. The timing
harness needs access to macOS `ps`. Run on an idle machine. This runs one
evaluation (K = 100) and one benchmark (K = 10) per scorer, writing raw
JSON reports under `.stage1/stage4/`.

```sh
export RAYON_NUM_THREADS=1
for scorer in reference interleaved; do
  target/release/rust-search-engine evaluate --scorer "$scorer" \
    --index .stage1/indexes/native-scifact.rse --bundle stage1/bundle.json \
    --queries .stage1/stage4/dev-queries.jsonl --qrels .stage1/stage4/train.tsv \
    > ".stage1/stage4/$scorer-eval.json"
  target/release/rust-search-engine bench --scorer "$scorer" \
    --index .stage1/indexes/native-scifact.rse --bundle stage1/bundle.json \
    --queries .stage1/stage4/dev-queries.jsonl --top-k 10 \
    > ".stage1/stage4/$scorer-bench.json"
done
```

Run `python3 stage5/summarize.py` to recompute the published tables from
archived samples without the model. For the full four-pair alternating
comparison, use the [pinned-revision instructions](docs/stage-5.md#reproduce).

## Design and trade-offs

- **Correctness first.** Validate the entire input before inference. Reject
  malformed records and duplicate IDs. Reopen and verify the temporary
  snapshot before atomic replacement. A failed pre-commit build leaves the
  previous snapshot usable. This costs extra build memory.
- **Exact retrieval.** Store one normalized 384-dimensional Float32 row per
  document. Four independent Float64 sums preserve each row's accumulation
  order. Both scorers use the same full sort and break ties by ID. The scan
  grows linearly with vector count and the sort costs O(N log N).
- **Local inference.** Reuse the persisted document vectors and encode only
  the query. The CLI accepts nonblank text up to 4,096 UTF-8 bytes and K
  from 1 to 100. The encoder reports truncation at its 512-token limit.
  Source text remains intact. Changing the encoding contract requires a rebuild.

## Limitations

BEIR SciFact focuses on scientific and biomedical research. A query about
database connection pooling may return unrelated papers because the index
lacks suitable evidence. There is no minimum similarity threshold. Scores
measure similarity.

The small corpus makes correctness and relevance checks reproducible.
It cannot represent general-purpose web search, concurrent service load or
large-scale infrastructure. [Future evaluation](docs/roadmap.md#portfolio-handoff)
will need more diverse collections and larger workloads.

## Project and sources

The retrieval code, snapshot format, metrics and experiments live in this
repository. For background on the larger design space, see this
[engineering overview of search architecture](https://exa.ai/blog/how-to-build-nextgen-search).

- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and
  [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4)
  are MIT licensed. See [asset pins and notices](stage1/README.md#reproduce-on-macos-arm64).
- [SciFact](https://github.com/allenai/scifact) is available through
  the [BEIR download](https://github.com/beir-cellar/beir#beir-datasets).
  Model files, source data and snapshots stay outside Git.
- [Specification](SPEC.md) · [Architecture](docs/architecture.md) ·
  [Decisions](docs/adr/README.md) · [Benchmark methodology](docs/benchmarks.md) ·
  [Roadmap](docs/roadmap.md) · [Contributor guide](AGENTS.md)
