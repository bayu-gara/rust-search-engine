"""Capture the ignored 100K synthetic vector experiment in release mode."""
import gzip
import json
from pathlib import Path
import subprocess

out = Path(".stage1/stage5")
out.mkdir(parents=True, exist_ok=True)
result = subprocess.check_output([
    "cargo", "test", "--release", "--offline", "--locked", "--lib", "synthetic_100k",
    "--", "--ignored", "--nocapture",
])
[row] = [line for line in result.splitlines() if line.startswith(b"{")]
data = json.loads(row)
if data["documents"] != 100_000 or len(data["runs"]) != 8:
    raise ValueError("incomplete scale run")
(out / "synthetic.json.gz").write_bytes(gzip.compress(row, mtime=0))
print("100K vectors, 64 queries, 8 runs. Ranking and score parity passed.")
