"""Time 20 fresh CLI processes on evenly spaced development queries, macOS."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

data = Path(".stage1/stage4")
queries = [json.loads(row) for row in (data / "dev-queries.jsonl").read_text().splitlines()]
samples = []
for i in range(20):
    query = queries[i * len(queries) // 20]
    command = [
        "target/release/rust-search-engine", "search", "--index", str(data / "scifact.rse"),
        "--bundle", "stage1/bundle.json", "--top-k", "10", "--query", query["text"],
    ]
    # Avoid pipe backpressure. The child flushes the full JSON before exit.
    with tempfile.TemporaryFile() as output:
        start = time.perf_counter_ns()
        with subprocess.Popen(command, stdout=output) as child:
            _, status, usage = os.wait4(child.pid, 0)
            elapsed = time.perf_counter_ns() - start
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode != 0:
                raise RuntimeError(f"search failed: {query['_id']}")
        output.seek(0)
        result = json.load(output)
    if result["document_embeddings_generated"] or len(result["results"]) != 10:
        raise ValueError("unexpected CLI result")
    samples.append(dict(id=query["_id"], elapsed_ns=elapsed, user_s=usage.ru_utime,
                        system_s=usage.ru_stime, peak_rss_bytes=usage.ru_maxrss,
                        ids=[hit["id"] for hit in result["results"]]))
print(json.dumps(samples, indent=2))
