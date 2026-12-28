# Stage 5 — four interleaved dot products

**Decision** — Use the interleaved scorer by default. All four SciFact
pairs showed lower mean scoring time, vector P95, vector CPU per query and
warm text P95. The 100K scale check showed the same direction for vector
retrieval. Keep `--scorer reference` available for search, evaluation and
benchmarking. Existing snapshots need no conversion.

## SciFact results

Both executables and the reference path in the new executable matched all
**80,900 ordered IDs and scores** from the [Stage 4 archive](baseline/evaluate.json.gz).
The maximum absolute score difference was **zero**. After selection, the
default also matched the archived query reports. Development metrics stayed
at 0.746942 NDCG@10, 0.965183 Recall@100 and 0.713569 MRR@10.

The table uses fresh paired runs of both revisions. The original Stage 4
timings come from a different session and are excluded from these ratios.

| K = 10, SciFact | Reference | Interleaved | Observed change |
| --- | ---: | ---: | ---: |
| Scoring and hit collection mean | 0.7371 ms | 0.3084 ms | −58.2% |
| Scoring P95 | 0.7702 ms | 0.3232 ms | −58.0% |
| Full sort and truncate mean | 0.2049 ms | 0.2080 ms | +1.5% |
| Vector retrieval mean | 0.9420 ms | 0.5165 ms | −45.2% |
| Vector P50 / P95 / P99 | 0.9384 / 0.9835 / 1.1833 ms | 0.5125 / 0.5365 / 0.5677 ms | P95 −45.4% |
| Vector CPU/query | 0.9415 ms | 0.5181 ms | −45.0% |
| Vector throughput | 1,061.39 QPS | 1,935.82 QPS | +82.4% |
| Warm text mean | 4.2290 ms | 4.0375 ms | −4.5% |
| Warm text P50 / P95 / P99 | 3.8848 / 5.6075 / 5.9606 ms | 3.6655 / 5.3832 / 5.8393 ms | P95 −4.0% |
| Warm text CPU/query | 4.2264 ms | 4.0297 ms | −4.7% |
| Warm text throughput | 236.45 QPS | 247.67 QPS | +4.7% |
| ONNX session mean | 3.2613 ms | 3.4915 ms | +7.1% |

Inference remained the largest warm text cost. The candidate runs spent
0.230 ms more per query in the unchanged ONNX call. That difference offsets
part of the vector gain. Its cause is unresolved, so the measured text effect
is specific to these trials. Full sorting accounted for about 40% of the
candidate's mean vector time. No selection or inference optimization was made.

### Paired results

Each cell shows **reference → interleaved**, in milliseconds. A is the
reference and B is the candidate. All measured passes completed without errors.

| Pair | Run order | Scoring mean | Vector P95 | Vector CPU/query | Text P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | A B | 0.725 → 0.307 | 0.981 → 0.536 | 0.927 → 0.515 | 5.644 → 5.399 |
| 2 | B A | 0.740 → 0.311 | 0.987 → 0.547 | 0.944 → 0.523 | 5.601 → 5.422 |
| 3 | A B | 0.740 → 0.308 | 0.980 → 0.533 | 0.948 → 0.515 | 5.607 → 5.349 |
| 4 | B A | 0.744 → 0.308 | 0.985 → 0.533 | 0.948 → 0.519 | 5.596 → 5.330 |

### Memory

| Maximum observed across four runs | Reference bytes (MiB) | Interleaved bytes (MiB) |
| --- | ---: | ---: |
| Vector buffer capacity | 7,961,088 (7.59) | 7,961,088 (7.59) |
| Vector pass boundary RSS | 287,752,192 (274.42) | 287,948,800 (274.61) |
| Warm text pass boundary RSS | 289,325,056 (275.92) | 289,865,728 (276.44) |
| Whole benchmark process peak RSS | 294,895,616 (281.23) | 295,387,136 (281.70) |

Individual process peaks ranged from 274.66–281.23 MiB for A and
281.00–281.70 MiB for B. Peak RSS includes model, documents, runtime,
temporary buffers and reports. Pass boundaries can miss transient peaks.
The candidate's highest peak was 0.47 MiB above the reference maximum.
No memory saving is claimed.

## Synthetic scale check

The [release test](../src/evaluation/benchmark/synthetic.rs) generated
100,000 384-dimensional rows and then 64 queries with xorshift64,
seed `0x5c1fac7`, mapping the upper 24 bits to [−1, 1) and normalizing each
vector. It used numeric string IDs, empty payloads and K = 10. All 640
returned pairs matched exactly before timing. Both paths used the same
candidate test binary and shared allocation. The same AB, BA, AB, BA schedule
and pass counts produced 768 measured samples per scorer.

| 100K vectors | Reference | Interleaved |
| --- | ---: | ---: |
| Scoring mean / P95 | 14.146 / 14.263 ms | 5.966 / 6.015 ms |
| Selection mean | 5.460 ms | 5.466 ms |
| Retrieval P50 / P95 / P99 | 19.599 / 19.735 / 19.894 ms | 11.412 / 11.503 / 11.577 ms |
| CPU/query | 19.596 ms | 11.432 ms |
| Throughput | 51.01 QPS | 87.47 QPS |
| Vector capacity | 153,600,000 bytes (146.48 MiB) | 153,600,000 bytes (146.48 MiB) |
| Maximum sampled RSS | 179,290,112 bytes (170.98 MiB) | 179,109,888 bytes (170.81 MiB) |

Vector P95 fell 41.7%. The shared process retained previous result samples.
These numbers describe vector search alone. Synthetic inputs have no human
judgments, ONNX inference or text workload. This experiment cannot establish
relevance or service capacity.

## How the comparison works

The [scalar reference](../src/vector.rs) widens each input to Float64, multiplies
and adds in dimension order. The candidate borrows four adjacent 384-element
rows with Rust's `as_chunks::<4>()`. Each query component feeds four independent
accumulators, one per document. Each accumulator still visits dimensions
0 through 383 in order. This gives the processor independent work between
dependent additions. The timings alone cannot establish the precise CPU effect.

Both paths use the original scalar loop for any unprocessed rows, reject
non-finite scores, and share the stable full sort by descending score and
ascending ID. SciFact leaves three rows after the last complete group.
The runtime choice adds no persisted fields or index copies. Both paths
still scan every row, use O(N) scratch space and perform O(ND + N log N)
work. No explicit SIMD, parallel execution or unsafe Rust was introduced.

## Protocol

- **Revisions** — Scalar executable `5af1f55e00ae57e82f4cf907fd2ccbbf0dd6ec68`
  and interleaved executable `1d0e9aee814338aef731123583158963c845bd61`.
  The latter also exposes the reference via `--scorer reference`.
  The comparison used explicit scorer selection on the candidate.
- **Hardware** — Same Apple M5, 4 performance and 6 efficiency cores, 24 GiB
  RAM, macOS 27.2.1 ARM64. No core pinning or explicit memory cap. Rust
  and Cargo 1.101.0, default `--release --locked --offline`, no custom flags.
  Same [dependency versions and model](baseline/provenance.json), single
  client, sequential ONNX Runtime CPU with one intra-op thread, Rayon set to 1.
- **Inputs** — [Stage 4 snapshot](stage-4.md) with 5,183 documents. Same
  pinned BGE model, 809 development queries ordered by UTF-8 ID, and train
  judgments. The official test split remained held out. The archived comparison
  includes SHA-256 hashes for both binaries, the snapshot and input files.
- **Correctness before timing** — Compare all 100 IDs and scores per query
  against the archived Stage 4 rankings for both executables and the scalar
  path inside the candidate. Require identical order, absolute score difference
  ≤ 1e-6 and identical relevance means. Fixtures cover ties at the cutoff,
  all tail lengths, signed contributions and K larger than the collection.
- **Timing** — Four adjacent pairs in the order AB, BA, AB, BA with A the
  scalar reference. Each CLI benchmark starts a fresh process. For each
  profile, warm up for one full pass then record three passes at K = 10,
  without a result cache. This gives 9,708 measured queries per scorer per
  profile. Vector timing includes scoring and Top-K, with precomputed inputs.
  Warm text includes fresh query encoding through result JSON serialization.
  Startup and output writes are outside both intervals. Use the
  [Stage 4 clocks and counters](stage-4.md#query-performance), including
  `ps` at pass boundaries and `/usr/bin/time -l` for peak process RSS.
  The benchmark requires permission to run macOS `ps` and uses only local data.
- **Aggregation** — Pool samples for nearest-rank percentiles. Divide total
  successful queries by combined measured wall time for QPS and aggregate
  process CPU deltas by completed queries for mean CPU cost. A 10 ms CPU
  counter tick is about 0.012 ms/query per SciFact pass. Timings reflect one
  host and session. Paired repetitions reduce ordering bias but cannot
  eliminate thermal drift, background activity or compiler layout effects.

## Reproduce

[Raw SciFact timings and correctness summary](comparison/scifact.json.gz) ·
[Raw synthetic timings](comparison/synthetic.json.gz) ·
[Hardware and software versions](baseline/provenance.json)

Use a clone containing both commits. Follow the [README setup and build](../README.md#set-up-the-current-checkout).
The original run used the existing Stage 4 snapshot with SHA-256
`c5034e50629eda046bf89ffc561d24fcca011d02f0e1293e37852cdfd455c92f`.
A rebuild can have a different checksum because its manifest records timing.
The comparison verifies that inputs stay unchanged across trials.

```sh
# Read the archived results without rebuilding.
python3 stage5/summarize.py

# Rebuild both commits from Git archives, then compare rankings and time four pairs.
# The comparison reads the Stage 4 path. Preserve any existing benchmark snapshot.
cp -n .stage1/indexes/native-scifact.rse .stage1/stage4/scifact.rse
python3 -B stage5/build.py
python3 stage5/compare.py
python3 stage5/summarize.py .stage1/stage5/scifact.json.gz

# Optional vector-only scale check in the current release test build.
python3 stage5/scale.py
python3 stage5/summarize.py .stage1/stage5/synthetic.json.gz
```

Rebuilding the pinned revisions reproduced the measured executable SHA-256
hashes on this host. The selected default differs from the candidate commit
only in which scorer is selected when the flag is omitted. These results
were measured with explicit selection. The final default passed 29 model-free
tests, 32 network-denied release tests including those 29, formatting and
Clippy with warnings denied. The synthetic test ran separately because it
needs macOS process counters.
