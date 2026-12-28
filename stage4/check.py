"""Verify archived Stage 4 samples and print a compact summary using only stdlib."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

data = Path(".stage1/stage4")
reports = Path("docs/baseline")


def digest(name):
    return hashlib.sha256((data / name).read_bytes()).hexdigest()


def read(name):
    with gzip.open(reports / name, "rt") as f:
        return json.load(f)


def describe(samples, key):
    values = sorted(s[key] for s in samples)
    percentiles = [values[math.ceil(len(values) * p / 100) - 1] for p in (50, 95, 99)]
    print(key, "mean, p50, p95, p99 ms", *(round(x / 1e6, 6) for x in [mean(values), *percentiles]))
    return percentiles


evaluation = read("evaluate.json.gz")
bench = read("bench.json.gz")
cold = json.loads((reports / "cold.json").read_text())
assert evaluation["qrels_sha256"] == digest("train.tsv")
for report, k in [(evaluation, 100), (bench, 10)]:
    assert report["workload"]["queries_sha256"] == digest("dev-queries.jsonl")
    assert report["workload"]["k"] == k
    assert report["workload"]["query_count"] == 809

truth = {}
with (data / "train.tsv").open() as f:
    for qid, doc, score in csv.reader(list(f)[1:], delimiter="\t"):
        if int(score) > 0:
            truth.setdefault(qid, set()).add(doc)

assert sorted(truth) == bench["query_ids"] == [q["id"] for q in evaluation["queries"]]
top = {}
scores = []
for query in evaluation["queries"]:
    qid = query["id"]
    ranking = query["ranked"]
    assert sorted(ranking, key=lambda hit: (-hit[1], hit[0])) == ranking
    ids = [hit[0] for hit in ranking]
    assert len(set(ids)) == len(ids) == 100
    top[qid] = ids[:10]
    relevant = truth[qid]
    ranks = [ids.index(doc) + 1 for doc in relevant if doc in ids]
    dcg = sum(1 / math.log2(r + 1) for r in ranks if r <= 10)
    ideal = sum(1 / math.log2(r + 2) for r in range(min(10, len(relevant))))
    scores.append((dcg / ideal, len(ranks) / len(relevant),
                   1 / min(ranks) if ranks and min(ranks) <= 10 else 0))
for name, values in zip(["ndcg_at_10", "recall_at_100", "mrr_at_10"], zip(*scores)):
    assert abs(mean(values) - evaluation["mean"][name]) < 1e-12
    print(name, mean(values))

for name in ("vector", "text"):
    profile = bench[name]
    passes = profile["passes"]
    assert len(passes) == 3 and profile["errors"] == 0
    assert all(len(p["samples"]) == len(truth) for p in passes)
    samples = [s for p in passes for s in p["samples"]]
    cpu = sum(p["after"]["cpu_ms"] - p["before"]["cpu_ms"] for p in passes)
    qps = len(samples) * 1e9 / sum(p["wall_ns"] for p in passes)
    assert abs(cpu / len(samples) - profile["cpu_ms_per_query"]) < 1e-9
    assert abs(qps - profile["qps"]) < 1e-9
    print(name, "QPS", qps, "CPU ms/query", cpu / len(samples))
    for key in samples[0]:
        quantiles = describe(samples, key)
        if key == "elapsed_ns":
            assert quantiles == [profile["latency"][f"p{p}_ns"] for p in (50, 95, 99)]
    if name == "vector":
        assert all(s["scoring_ns"] + s["selection_ns"] == s["elapsed_ns"] for s in samples)

assert len(cold) == 20 and all(s["ids"] == top[s["id"]] for s in cold)
print("fresh CLI", len(cold), "matched rankings")
describe(cold, "elapsed_ns")
