"""Run from the project root on macOS with the two release builds in .stage1/stage5."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

DATA = Path(".stage1/stage4")
OUT = Path(".stage1/stage5")
INDEX = DATA / "scifact.rse"
QUERIES = DATA / "dev-queries.jsonl"
TRAIN = DATA / "train.tsv"
ENV = dict(os.environ, RAYON_NUM_THREADS="1", LC_ALL="C")
A, B = "reference", "interleaved"
ORDER = [A, B, B, A] * 2
BUILDS = {
    A: "5af1f55e00ae57e82f4cf907fd2ccbbf0dd6ec68",
    B: "1d0e9aee814338aef731123583158963c845bd61",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(name, action):
    args = [OUT / name, action, "--index", INDEX, "--bundle", "stage1/bundle.json",
            "--queries", QUERIES]
    if name == B:
        args.extend(["--scorer", B])
    return args


def check_rankings():
    # Also check the reference path in the candidate against the frozen Stage 4 rankings.
    with gzip.open("docs/baseline/evaluate.json.gz", "rt") as f:
        baseline = json.load(f)
    errors = {}
    for name in [A, "embedded_reference", B]:
        args = command(A if name == A else B, "evaluate")
        if name == "embedded_reference":
            args[-1] = A
        report = json.loads(subprocess.check_output(args + ["--qrels", TRAIN], env=ENV))
        if report["mean"] != baseline["mean"] or report["workload"]["k"] != 100:
            raise ValueError(f"{name}: development metrics or cutoff changed")
        maximum = 0
        for old, new in zip(baseline["queries"], report["queries"], strict=True):
            if old["id"] != new["id"] or len(new["ranked"]) != 100:
                raise ValueError("query order or result count changed")
            for (a, x), (b, y) in zip(old["ranked"], new["ranked"], strict=True):
                if a != b or abs(x - y) > 1e-6:
                    raise ValueError(f"{name}: ranking mismatch for {old['id']}")
                maximum = max(maximum, abs(x - y))
        errors[name] = maximum
        print(name, len(report["queries"]), "queries, max score error", maximum, flush=True)
    return dict(max_score_errors=errors, means=baseline["mean"],
                queries=[q["id"] for q in baseline["queries"]], k=100)


def run(name, ids):
    result = subprocess.run(["/usr/bin/time", "-l", *command(name, "bench"), "--top-k", "10"],
                            env=ENV, capture_output=True, check=True)
    report = json.loads(result.stdout)
    workload = report["workload"]
    if (report["query_ids"] != ids or workload["k"] != 10 or workload.get("scorer", A) != name
            or report["warmup_passes"] != 1 or report["measured_passes"] != 3
            or report["response_cache"] or report["clients"] != 1):
        raise ValueError(f"{name}: unexpected workload")
    for profile in ("vector", "text"):
        p = report[profile]
        if p["errors"] or len(p["passes"]) != 3 or any(len(r["samples"]) != len(ids) for r in p["passes"]):
            raise ValueError("failed or incomplete pass")
    log = result.stderr.decode()
    peak = int(re.search(r"(\d+)\s+maximum resident set size", log)[1])
    return dict(scorer=name, peak_rss_bytes=peak, time_log=log, **report)


def main():
    baseline = json.loads(Path("docs/baseline/provenance.json").read_text())
    for path in (TRAIN, QUERIES):
        if digest(path) != baseline["artifact_sha256"][str(path)]:
            raise ValueError(f"unexpected split: {path}")
    inputs = [INDEX, QUERIES, TRAIN, Path("stage1/bundle.json"), OUT / A, OUT / B]
    hashes = {str(p): digest(p) for p in inputs}
    parity = check_rankings()
    runs = []
    for name in ORDER:
        trial = run(name, parity["queries"])
        runs.append(trial)
        print(len(runs), name, "vector P95 ns", trial["vector"]["latency"]["p95_ns"], flush=True)
    if hashes != {str(p): digest(p) for p in inputs}:
        raise ValueError("inputs changed during the experiment")
    payload = dict(commits=BUILDS, sha256=hashes, parity=parity, runs=runs)
    (OUT / "scifact.json.gz").write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))


if __name__ == "__main__":
    main()
