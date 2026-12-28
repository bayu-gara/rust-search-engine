# Offline semantic search in Rust

Search a local collection with natural-language queries. This CLI validates
JSONL, generates embeddings with ONNX Runtime and publishes a reusable binary
index. A new process can rank every document without reading the corpus or
regenerating document embeddings. Results include the original text, IDs,
similarity scores and available source links.

**The experiment** — Can we make exhaustive search faster without changing
the ranking? On an Apple M5, interleaving four document scores reduced
SciFact vector P95 from **0.984 to 0.537 ms**. All 80,900 ranked IDs and
scores matched the scalar reference. Warm text P95 fell **4.0%**, a smaller
gain because query inference dominates that path.

## Results

One sequential client, K = 10, no result cache. Each scorer processed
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

## Set up the current checkout

Verified on **macOS ARM64** with Rust and Cargo 1.101.0 and Python 3.14.7.
The runtime bundle currently targets this platform. Run `cargo test --locked`
for model-free tests. For the demo, run these commands from the project root
with network access during setup.

```sh
cargo fetch --locked --target aarch64-apple-darwin
python3 stage1/prepare.py
curl -fLsS -o .stage1/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
python3 stage4/prepare.py
unzip -n .stage1/scifact.zip scifact/corpus.jsonl -d .stage1
```

The scripts verify pinned assets and the SciFact archive. Only training IDs
are selected for evaluation. Python is used for setup and verification.
The Rust executable runs offline. See the [independent ONNX parity test](stage1/README.md)
and [restart checks](docs/stage-3.md) for the full verification steps.

### Build once

```sh
cargo build --release --locked --offline
target/release/rust-search-engine build --format beir \
  --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json \
  --index .stage1/stage4/scifact.rse
```

The [measured build](docs/stage-4.md#construction-storage-and-memory) took
322 seconds and produced a 15.29 MiB snapshot. For your own collection use
`--format native`, the [JSONL schema](SPEC.md#functional-requirements-and-acceptance)
and a separate destination. A successful build replaces the named file.

### Search offline

```sh
target/release/rust-search-engine search --index .stage1/stage4/scifact.rse \
  --bundle stage1/bundle.json --query "How does aspirin affect platelets?" --top-k 3
```

Example output condensed from the JSON response, with scores rounded.

| ID | Similarity | Topic |
| --- | ---: | --- |
| 17897801 | 0.761201 | Abciximab and platelet-rich clots |
| 44387884 | 0.753015 | Platelet activation in type 2 diabetes |
| 5238341 | 0.745500 | Platelets, thrombosis, inflammation and cancer |

These papers concern platelets. Their ranks alone cannot establish an effect
of aspirin. The engine retrieves evidence and leaves interpretation to the
caller. Each CLI invocation reloads the model and snapshot. The [fresh-process
measurement](docs/stage-4.md#query-performance) included startup and averaged
465 ms with the reference scorer.

## Reproduce the benchmarks

After building the index, use the same snapshot and selected queries for both
scorers. The timing harness uses macOS `ps` and requires permission to run it.

```sh
export RAYON_NUM_THREADS=1
for scorer in reference interleaved; do
  target/release/rust-search-engine evaluate --scorer "$scorer" \
    --index .stage1/stage4/scifact.rse --bundle stage1/bundle.json \
    --queries .stage1/stage4/dev-queries.jsonl --qrels .stage1/stage4/train.tsv \
    > ".stage1/stage4/$scorer-eval.json"
  target/release/rust-search-engine bench --scorer "$scorer" \
    --index .stage1/stage4/scifact.rse --bundle stage1/bundle.json \
    --queries .stage1/stage4/dev-queries.jsonl --top-k 10 \
    > ".stage1/stage4/$scorer-bench.json"
done
```

Run `python3 stage5/summarize.py` to recompute the tables from archived
samples without the model. For the full alternating comparison, use the
[pinned-revision instructions](docs/stage-5.md#reproduce).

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

This independent learning project grew out of interest in [Exa's engineering
work](https://exa.ai/blog/how-to-build-nextgen-search). The retrieval code,
snapshot format, metrics and experiments live in this repository.

- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and
  [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.24.4)
  are MIT licensed. See [asset pins and notices](stage1/README.md#reproduce-on-macos-arm64).
- [SciFact](https://github.com/allenai/scifact) is available through
  the [BEIR download](https://github.com/beir-cellar/beir#beir-datasets).
  Model files, source data and snapshots stay outside Git.
- [Specification](SPEC.md) · [Architecture](docs/architecture.md) ·
  [Decisions](docs/adr/README.md) · [Benchmark methodology](docs/benchmarks.md) ·
  [Roadmap](docs/roadmap.md) · [Contributor guide](AGENTS.md)
