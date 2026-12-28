"""Select only BEIR SciFact training IDs from the verified local archive."""
import hashlib
import json
from pathlib import Path
import zipfile

root = Path(".stage1")
archive = root / "scifact.zip"
out = root / "stage4"
out.mkdir(exist_ok=True)
if hashlib.md5(archive.read_bytes()).hexdigest() != "5f7d1de60b170fc8027bb7898e2efca1":
    raise ValueError("unexpected SciFact archive")

with zipfile.ZipFile(archive) as z:
    train = z.read("scifact/qrels/train.tsv")
    ids = {line.split("\t")[0] for line in train.decode().splitlines()[1:]}
    selected = {}
    with z.open("scifact/queries.jsonl") as queries:
        for line in queries:
            qid = json.loads(line)["_id"]
            if qid in ids:
                if qid in selected:
                    raise ValueError(f"duplicate query {qid}")
                selected[qid] = line.rstrip(b"\r\n") + b"\n"
    if not ids or ids != selected.keys():
        raise ValueError("missing training queries")

(out / "train.tsv").write_bytes(train)
(out / "dev-queries.jsonl").write_bytes(b"".join(selected[k] for k in sorted(ids)))
print(f"Selected {len(ids)} SciFact training queries in ascending string ID order")
