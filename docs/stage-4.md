# Stage 4 — SciFact development baseline

**Completed and approved at `5af1f55`.** The reference still widens both Float32 operands before
multiplication, accumulates each dot product in scalar Float64 order and fully
sorts all 5,183 hits by descending score then ascending ID. No candidate
optimization was implemented.

## Relevance

[Preparation](../stage4/prepare.py) verified the BEIR archive, read only
`qrels/train.tsv` and selected the matching records from the shared query file.
All 809 unique training IDs were sorted by UTF-8 bytes and used in both runs.
The 919 positive judgments reference documents in the full corpus. No query
was truncated. The official test judgments remained unopened and no test
queries were submitted.

The [evaluator](../src/evaluation.rs) retrieved 100 hits once per query,
treated unjudged results as nonrelevant and averaged each metric over queries.
NDCG uses binary gain, log₂(rank + 1) discounts and an ideal ranking at 10.
Reciprocal rank is zero if all first ten hits miss.

| Metric | Development | Provisional goal |
| --- | ---: | ---: |
| NDCG@10 | 0.746942 | 0.66 (stretch 0.70) |
| Recall@100 | 0.965183 | 0.90 |
| MRR@10 | 0.713569 | 0.60 |

100 queries had no judged hit at 10 and 26 still had none at 100. The
development scores exceed the provisional values. Official quality and
generalization to other domains remain unknown.

## Query performance

One local client issued sequential requests as soon as the previous request
completed. Both warm profiles used K = 10, no result cache, one untimed pass
and three measured passes in the same fixed order. Each completed 2,427
measured queries with zero failures. Percentiles use nearest rank on pooled
samples. QPS divides successful queries by combined pass wall time, including
loop bookkeeping. These are single-client results on SciFact. The 100K
hybrid and HTTP acceptance targets remain untested.

| Profile | Mean ms | P50 ms | P95 ms | P99 ms | QPS | CPU ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector only | 0.958 | 0.942 | 1.007 | 1.265 | 1,043.81 | 0.956 |
| Warm local text | 4.222 | 3.871 | 5.608 | 6.000 | 236.83 | 4.219 |
| Fresh CLI process, 20 launches | 465.199 | 457.869 | 501.041 | 520.567 | — | 459.841 |

| Pass | Vector QPS | Vector P95 ms | Text QPS | Text P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,048.94 | 1.002 | 237.51 | 5.607 |
| 2 | 1,030.77 | 1.047 | 235.47 | 5.617 |
| 3 | 1,051.99 | 0.996 | 237.53 | 5.598 |

- **Vector** — Precompute each query outside timing. Time submission through
  ranked borrowed hits with scores. Consume the returned vector afterward.
- **Warm text** — Start from raw text with the session and index loaded.
  Include fresh tokenization, tensors, ONNX, normalization, retrieval, document
  lookup and CLI JSON serialization. Exclude stdout and startup.
- **Fresh CLI** — [External timer](../stage4/cold.py) from launch through
  complete JSON output to a temporary file and process exit. Select zero-based
  positions floor(i × 809 / 20) for i = 0…19. All 20 rankings matched the
  first ten evaluation hits. CPU includes startup via macOS `wait4`.
  File caches were uncontrolled. P99 here is the maximum of only 20 samples.

Rust `Instant` measures elapsed time. macOS `ps -o time=,rss=` samples process
user plus system CPU across threads immediately before and after each pass,
excluding child CPU. Divide each delta by 809. Resolution is 10 ms per
counter reading, about 0.012 ms/query per tick. Pass boundaries include
the parent's small cost of invoking the counter. CPU excludes precomputation,
warm-up, loading and report writing. The runner aborts on errors.

## Profile and Stage 5 proposal

| Timed component | Mean ms | P50 ms | P95 ms | P99 ms | Share of profile mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector scoring and hit collection | 0.749 | 0.734 | 0.788 | 1.058 | 78.2% |
| Vector full sort and truncate | 0.209 | 0.207 | 0.222 | 0.239 | 21.8% |
| Text tokenization | 0.005 | 0.005 | 0.007 | 0.009 | 0.13% |
| Text ONNX session run | 3.250 | 2.905 | 4.637 | 5.003 | 77.0% |
| Text result assembly and serialization | 0.014 | 0.014 | 0.018 | 0.019 | 0.34% |

The [vector timer](../src/vector.rs) marks the boundary immediately before
sorting. The text breakdown leaves tensor preparation, normalization, exact
retrieval and other overhead in the remainder. Percentiles are independent.

**Largest warm text cost** — ONNX inference. Fresh CLI execution also pays for
model verification, model initialization and snapshot loading on each launch.
Stage 5 concerns the exact engine, where scoring dominates selection.

**Approved Stage 5 experiment** — Interleave dot products for
four adjacent document rows in a separate safe Rust scorer. Four independent
Float64 accumulators could reduce stalls from dependent additions while
preserving each row's component order. Handle leftover rows with the reference
loop. Keep the same full sort and tie rule. More simultaneous input streams
could offset the gain. This is a hypothesis about CPU execution. The profile
identifies the expensive stage. Its microarchitectural cause remains unverified.

Compare ordered IDs and scores (absolute tolerance 1e-6) against the reference
on all development queries and tie fixtures. Repeat matched runs on this
snapshot and report scoring time, vector P95, CPU, memory and warm text
impact. Keep the reference default unless gains repeat without material
regressions.

## Construction, storage and memory

One fresh offline build used eight documents per batch. All 5,183 rows
succeeded, 455 inputs were truncated and the vector section matched the
Stage 3 snapshot byte for byte. Build and query measurements ran separately.
Other development work overlapped the build.

| Operation | Observation |
| --- | ---: |
| Validation / model load | 39.87 / 412.21 ms |
| Embedding loop including tokenization and inference | 321.294 s |
| Publication including validation and sync | 104.35 ms |
| CLI build through publication | 321.851 s, 16.10 documents/s |
| Whole process wall / user / system | 322.25 / 318.67 / 1.48 s |

| Quantity | Bytes | MiB |
| --- | ---: | ---: |
| Raw vectors, 5,183 × 384 × 4 | 7,961,088 | 7.59 |
| Loaded vector allocation, measured capacity | 7,961,088 | 7.59 |
| Published snapshot, logical length | 16,029,349 | 15.29 |
| Builder peak RSS | 1,018,068,992 | 970.91 |
| Benchmark process peak RSS | 288,391,168 | 275.03 |
| Maximum sampled warm text RSS | 288,374,784 | 275.02 |
| Maximum fresh CLI peak RSS | 286,982,144 | 273.69 |

The single vector buffer uses implicit positional mapping. Documents, the
model and query scratch space are excluded from vector capacity. Snapshot
sections comprise 36 header bytes, 5,890 manifest bytes, 8,062,303 document
bytes including IDs, raw vectors and a 32-byte digest. There is no separate
mapping file. Original data and model files are excluded. The manifest stores
build time so a rebuild can change the digest.

macOS `/usr/bin/time -l` recorded high-water RSS for the builder and benchmark
processes. The latter includes the model, documents, vectors, precomputation
and reporting. Warm RSS uses six `ps` boundary samples converted from KiB and
can miss peaks. Fresh CLI peak RSS uses `wait4`. Server RSS remains unmeasured.

## Reproduction and evidence

- [Provenance](baseline/provenance.json) records Git base
  `32e4abcb3f1a4c1dd523756b82290a3666419f30`, binary and source checksums,
  artifact identities, section sizes, compiler and resolved dependencies.
  The builder ran at that clean commit. Evaluation and timing used the
  uncommitted Stage 4 sources identified by those checksums.
- Apple M5, four performance and six efficiency cores, 24 GiB RAM,
  macOS 27.2.1 ARM64. No explicit CPU affinity or RAM cap. Shell CPU time,
  data and address space limits were unlimited. Rust and Cargo 1.101.0,
  default locked release profile, no custom compiler flags. No randomization.
- [Pinned BGE configuration](../stage1/bundle.json), [asset hashes](../stage1/assets.json),
  ONNX Runtime CPU 1.24.4, sequential execution, one intra-op thread.
  Rayon used its default during construction and one thread for query runs.
- [Build report](baseline/build.json), [builder resource log](baseline/build.log),
  [Top-100 scores and per-query metrics](baseline/evaluate.json.gz),
  [all warm samples and counters](baseline/bench.json.gz),
  [benchmark resource log](baseline/bench.log) and [fresh processes](baseline/cold.json).
  Samples within each pass follow the shared `query_ids` array.
- Formatting and Clippy with warnings denied passed. All 28 model-free tests
  and 31 network-denied release tests (including those 28) passed.
  [Independent Python checks](../stage4/check.py) reproduced the relevance
  means within 1e-12, verified ordered rankings and recomputed the timings.

Follow [native setup](../README.md#set-up-the-current-checkout) and
[prepare SciFact](../README.md#prepare-scifact) first. From the
repository root run the following commands. The check reads archived reports.
New output goes into the ignored working directory. The build command
replaces only the separate Stage 4 snapshot. Run the commands at `5af1f55`
for the Stage 4 default. On the current checkout add `--scorer reference`
to `evaluate` and `bench`. To reproduce the measured builder exactly,
build it at the base commit before applying Stage 4.

```sh
python3 stage4/prepare.py
python3 stage4/check.py
cargo build --release --locked --offline
sandbox-exec -p '(version 1)(allow default)(deny network*)' /usr/bin/time -l target/release/rust-search-engine build --format beir --corpus .stage1/scifact/corpus.jsonl --bundle stage1/bundle.json --index .stage1/stage4/scifact.rse > .stage1/stage4/build.json 2> .stage1/stage4/build.log
sandbox-exec -p '(version 1)(allow default)(deny network*)' env RAYON_NUM_THREADS=1 target/release/rust-search-engine evaluate --index .stage1/stage4/scifact.rse --bundle stage1/bundle.json --queries .stage1/stage4/dev-queries.jsonl --qrels .stage1/stage4/train.tsv > .stage1/stage4/evaluate.json
env RAYON_NUM_THREADS=1 /usr/bin/time -l target/release/rust-search-engine bench --index .stage1/stage4/scifact.rse --bundle stage1/bundle.json --queries .stage1/stage4/dev-queries.jsonl --top-k 10 > .stage1/stage4/bench.json 2> .stage1/stage4/bench.log
sandbox-exec -p '(version 1)(allow default)(deny network*)' env RAYON_NUM_THREADS=1 python3 stage4/cold.py > .stage1/stage4/cold.json
```

Build, evaluation and fresh CLI ran with network access denied. macOS blocked
the setuid `ps` executable inside that sandbox, so warm timing ran outside it
using local files only. No new Rust dependencies are required.
