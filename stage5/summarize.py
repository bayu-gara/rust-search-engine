"""Recompute paired and pooled statistics from Stage 5 raw timings."""
from pathlib import Path
import gzip
import json
import math
from statistics import mean
import sys

A, B = "reference", "interleaved"


def describe(samples, key):
    ns = sorted(sample[key] for sample in samples)
    return dict(mean=mean(ns)/1e6, **{
        f"p{p}": ns[math.ceil(p * len(ns) / 100) - 1] / 1e6 for p in (50, 95, 99)
    })


def aggregate(runs, profile, n):
    passes = [p for r in runs for p in r[profile]["passes"]]
    samples = [s for p in passes for s in p["samples"]]
    if len(passes) != 3 * len(runs) or any(len(p["samples"]) != n for p in passes):
        raise ValueError("incomplete run")
    if any(r[profile]["errors"] for r in runs):
        raise ValueError("failed queries")
    elapsed = sum(p["wall_ns"] for p in passes)
    cpu = sum(p["after"]["cpu_ms"] - p["before"]["cpu_ms"] for p in passes)
    rss = max(p[key]["rss_bytes"] for p in passes for key in ("before", "after"))
    return dict(queries=len(samples), qps=len(samples)*1e9/elapsed, cpu_ms=cpu/len(samples),
                sampled_rss_bytes=rss, **{key[:-3]+"_ms": describe(samples, key) for key in samples[0]})


def summarize(data):
    runs = data["runs"]
    if [r["scorer"] for r in runs] != [A, B, B, A] * 2:
        raise ValueError("unexpected trial order")
    profiles = ["vector"]
    if "parity" in data:
        profiles.append("text")
        n = len(data["parity"]["queries"])
        if n != 809 or max(data["parity"]["max_score_errors"].values()) > 1e-6:
            raise ValueError("unexpected parity report")
        for r in runs:
            if (r["query_ids"] != data["parity"]["queries"] or r["workload"]["k"] != 10
                    or r["vector_capacity_bytes"] != 5183 * 384 * 4):
                raise ValueError("inconsistent trial inputs")
    else:
        n = data["queries"]
    summary = {}
    for profile in profiles:
        totals = {s: aggregate([r for r in runs if r["scorer"] == s], profile, n) for s in (A, B)}
        paired = []
        for first, second in zip(runs[::2], runs[1::2]):
            pair = {}
            for r in (first, second):
                m = aggregate([r], profile, n)
                pair[r["scorer"]] = dict(p95=m["elapsed_ms"]["p95"], cpu=m["cpu_ms"],
                                          mean=m["elapsed_ms"]["mean"], qps=m["qps"])
                if profile == "vector":
                    pair[r["scorer"]]["scoring"] = m["scoring_ms"]["mean"]
            paired.append(pair)
        summary[profile] = dict(pooled=totals, pairs=paired)
    if "parity" in data:
        summary["peak_rss_bytes"] = {
            s: [r["peak_rss_bytes"] for r in runs if r["scorer"] == s] for s in (A, B)
        }
    return summary


if __name__ == "__main__":
    for filename in sys.argv[1:] or sorted(Path("docs/comparison").glob("*.json.gz")):
        with gzip.open(filename, "rt") as f:
            print(filename, json.dumps(summarize(json.load(f)), indent=2))
