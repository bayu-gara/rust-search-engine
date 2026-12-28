# Evaluation and benchmarks

**Revised benchmark methodology approved on 2026-12-28.** Approval covers
the three measurement profiles, comparison methods and acceptance rules.
The [Stage 4 development baseline](stage-4.md) covers exact SciFact retrieval
and local text search. Hybrid and HTTP measurements remain outstanding.
All numerical targets remain provisional until the actual development hardware,
resource limits and exact baseline results are established and reviewed.
Report misses and explain any revisions alongside the original goals.

## Data and split discipline

Use the official [BEIR repository and datasets](https://github.com/beir-cellar/beir)
for corpus, query and query–document relevance judgment (qrels) formats and splits.

| Data | Intended use |
| --- | --- |
| BEIR SciFact, about 5,183 documents and 300 test queries | Small development corpus and primary human-judged relevance evaluation |
| BEIR TREC-COVID, about 171K documents | Realistic performance experiments on 100K or more documents |
| Seeded synthetic clustered vectors, optionally 1M or more | Controlled ANN overlap and scale experiments only |

Choose and record a non-test split for development, load tuning and parameter
sweeps. Freeze the configuration before using official test queries and
judgments, which are reserved for final reporting. Use the full official
corpus and split for benchmark claims. Label deterministic performance subsets
with their selection rule and size. Synthetic vectors have no human relevance
judgments. Cache expensive document embeddings and record their build costs.

## Independent benchmark profiles

Run and report each profile separately. Precompute query embeddings outside
the timed interval for the first two profiles using the same encoding contract
as live queries. Disable response caching in all three.

| Profile | Timed interval | Purpose |
| --- | --- | --- |
| Vector-engine retrieval | From submitting a query vector to the loaded vector index through exact or ANN candidate search, scoring and Top-K IDs and scores. Exclude lexical processing, fusion, inference, document fetching and HTTP. | Isolate vector latency, ANN recall and speedup. |
| Optimized hybrid retrieval | From scheduled arrival of query text and its precomputed vector through queueing, lexical tokenization, BM25, vector retrieval, fusion, deduplication and final Top-K IDs and scores. Exclude ONNX inference, document fetching and HTTP. | Measure normal-load retrieval throughput, latency and errors. |
| End-to-end search | From the local client's scheduled text request through receipt of the full HTTP response. Include transport, queueing, tokenization, fresh ONNX inference, hybrid retrieval, document fetching and serialization. | Measure user-visible latency at a separate offered load. |

Report the vector backend, candidate depths and fusion settings for each
hybrid run. Label Milestone 1 CLI text timings separately until HTTP exists.

## Quality and speed comparisons

In Milestone 1, verify exact vector rankings against independent fixtures.
Separately record initial semantic quality using judged SciFact development
queries. Document the query selection and keep the official test split held out.

1. In Milestone 2, compare BM25, exact semantic and hybrid retrieval on
   the same judged queries. Add approximate semantic retrieval when ANN is
   available. Report each mode, including cases where fusion hurts.
   The [BEIR paper](https://arxiv.org/abs/2104.08663) provides a
   published SciFact BM25 NDCG@10 reference of about 0.665.
2. Compare IVF-Flat and exact search in the vector-engine profile. Match
   document vectors, query vectors and order, similarity metric, K = 10,
   hardware, thread budget, offered load, concurrency and warm-up. Sweep
   cluster and probe counts on development data. For each configuration
   report recall, latency distribution, throughput, build time and memory.
3. Profile the baseline, identify a bottleneck and quantify each optimization
   against a matched run. Check correctness and quality after each change.
4. Optionally compare [LanceDB Embedded](https://docs.lancedb.com/) or
   [sqlite-vec](https://github.com/asg017/sqlite-vec) under the same conditions
   at comparable recall. Disclose index and build differences. Isolate the
   comparator in a benchmark component or optional feature.

**ANN speedup** = `P95(exact vector retrieval) / P95(ANN vector retrieval)`.
Compute each percentile over its matched run. A speedup qualifies only when
the timed ANN configuration achieves mean ANN Recall@10 ≥ 95% on those same
queries. Report lower-recall runs as trade-offs. Never pair one configuration's
latency with another's recall.

| Metric | Initial goal | Stretch | Interpretation |
| --- | ---: | ---: | --- |
| SciFact NDCG@10 | ≥ 0.66 | ≥ 0.70 | Discounted gain relative to ideal ranking |
| SciFact Recall@100 | ≥ 0.90 | — | Fraction of judged relevant documents retrieved |
| SciFact MRR@10 | ≥ 0.60 | — | Mean reciprocal first relevant rank, zero on a miss |
| ANN Recall@10 | ≥ 95% | ≥ 99% | Mean fraction of exact Top-10 IDs returned by ANN |
| ANN speedup | ≥ 3× | ≥ 10× | Matched vector P95 ratio at ANN Recall@10 ≥ 95% |

## Provisional local performance targets

Assume four allocated CPU cores, 8 GB available RAM, 100K 384-dimensional
Float32 vectors and K = 10. These allocations still need confirmation.

| Profile and measurement | Initial goal |
| --- | ---: |
| Optimized hybrid P50 / P95 / P99 at 50 QPS | ≤ 20 / 50 / 100 ms respectively |
| Optimized hybrid sustained successful throughput | ≥ 50 queries per second (QPS) |
| Optimized hybrid error rate over 10 controlled minutes | 0% |
| Optimized hybrid CPU utilization at 50 QPS | ≤ 70% of allocated capacity |
| Optimized hybrid CPU time per query | ≤ 20 ms |
| End-to-end P95 including ONNX query inference at 5 QPS | ≤ 500 ms |

### Normal-load acceptance

After warm-up, offer 50 queries per second independently of completion rate
for 10 minutes to **optimized hybrid retrieval**. Use one fixed configuration
and one measurement window. The run passes only if successful throughput is
at least 50 QPS, all three latency percentiles meet their targets (including
P95 ≤ 50 ms) and the error rate is 0% **simultaneously**.

- Maintain the same load across warm-up and measurement. Divide successful
  completions during the 600-second window by 600, counting each logical
  request once. Report in-flight counts at both boundaries. Completions
  during drain earn no throughput credit.
- Follow all 30,000 requests scheduled in the window through completion or
  a predeclared timeout, including outcomes after the window closes.
  Use these requests for latency and error rate. Report drain time and
  any queue growth alongside throughput.
- Compute latency percentiles from scheduled arrival to successful completion.
  Divide failures by all scheduled requests. Count timeouts, rejections,
  dropped requests and other errors as failures even if a retry succeeds.
  A fast rejection cannot improve the latency sample or count as a success.
- Report CPU time and utilization from the same run.

Run the **5 QPS end-to-end** test separately against its own P95 ≤ 500 ms
target. Report failures alongside latency using the same accounting rules.

### Memory and storage

Report bytes and binary units for the same corpus and index configuration.
Record the measurement tool, process scope, sampling interval and workload.

| Quantity | Measurement | Provisional goal at 100K |
| --- | --- | ---: |
| Raw vector size | Calculate `N × dimensions × bytes per element`. At 384 Float32 values per row this is about 146.5 MiB at 100K and 1.43 GiB at 1M, before overhead. | Reference only |
| Vector-index memory footprint | Sum live allocated capacities after loading the index, including vector buffers, row mappings, centroids, posting lists and other ANN structures. Count shared storage once and include any duplicate copies. Exclude the lexical index, documents, model and query scratch space. | ≤ 300 MiB |
| Total process RSS | Sample the serving process's OS-reported resident set size under warmed end-to-end load with ONNX, documents and all indexes loaded. Report the maximum observed RSS, excluding the load client. | ≤ 2 GiB |
| Peak indexing memory | Record the index builder's peak RSS from process start through snapshot publication, including inference and temporary build buffers. Use the OS high-water mark or label a sampled maximum as an estimate. | Report only |
| On-disk index size | Sum logical file lengths in one published snapshot, broken down by documents, ID mappings, vectors, lexical and ANN indexes and manifest. Exclude source data, model files, caches, temporary builds and older snapshots. | Report only |

### Traffic scenarios

| Scenario | Size | Offered load | Purpose |
| --- | ---: | ---: | --- |
| Development | ~5K documents | 1–5 QPS | Local iteration |
| Normal | 100K documents | 50 QPS | Optimized hybrid acceptance run |
| End-to-end | 100K documents | 5 QPS | Complete HTTP search with ONNX inference |
| Peak | 100K documents | 100 QPS | Saturation and queueing |
| Burst | 100K documents | 200 QPS briefly | Errors and recovery |
| Stretch | 1M vectors | Sweep load | Find sustainable throughput |

## Reproducibility checklist

- Record commit, commands, compiler and release flags, OS, CPU, cores, RAM,
  resource caps, thread counts and client placement. Identify model, tokenizer,
  runtime, data revisions, checksums, encoding, index parameters and seeds.
- Measure build time, memory and storage as defined above, embedding throughput,
  inference time and failures. Distinguish cached artifacts from fresh builds.
- Use representative queries at a controlled arrival rate. Report cache
  behavior, offered and achieved QPS, errors, queueing, saturation and
  recovery. Report CPU time independently of elapsed time.
- Separate cold and warm runs. Record query selection, K, mode, warm-up,
  duration, repetitions, variability and latency percentiles. Retain raw
  measurements and reproducible summaries with the experiment configuration.
