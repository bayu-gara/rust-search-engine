"""Compare native macOS ARM64 and local Linux Docker images without network access."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ASSETS = Path(".stage1").resolve()
QUERIES = ("How can I reuse database connections?", "How do I restore a backup?")
PLATFORMS = ["mac", *sys.argv[1:]]
if len(PLATFORMS) == 1 or not set(PLATFORMS[1:]) <= {"arm64", "amd64"}:
    sys.exit("usage: python3 tests/portability.py arm64 [amd64]")


def run(target, folder, action, *args):
    if target == "mac":
        cmd = ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)",
               str(Path("target/release/rust-search-engine").resolve())]
        bundle = Path("stage1/bundle.json").resolve()
    else:
        mode = "rw" if action == "build" else "ro"
        cmd = ["docker", "run", "--rm", "--pull=never", "--network=none",
               "--platform", f"linux/{target}", "--user", f"{os.getuid()}:{os.getgid()}",
               "-v", f"{ASSETS}:/app/.stage1:ro", "-v", f"{folder}:/data:{mode}",
               "-w", "/data", f"rse-m1:{target}"]
        bundle = "/app/stage1/bundle.json"
    return json.loads(subprocess.check_output([*cmd, action, "--bundle", bundle, *args], cwd=folder))


def vectors(path):
    data = path.read_bytes()
    magic, version, manifest, docs, size = struct.unpack_from("<8sIQQQ", data)
    assert (magic, version, size) == (b"RSEINDEX", 1, 9 * 384 * 4)
    return struct.unpack_from("<3456f", data, 36 + manifest + docs)


with tempfile.TemporaryDirectory(dir=Path("target").resolve()) as tmp:
    folder = Path(tmp)
    source = folder / "docs.jsonl"
    source.write_bytes(Path("examples/documents.jsonl").read_bytes())
    rows = {}
    for writer in PLATFORMS:
        name = f"{writer}.rse"
        result = run(writer, folder, "build", "--format", "native", "--corpus", source.name,
                     "--index", name)
        assert result["document_count"] == result["document_embeddings_generated"] == 9
        rows[writer] = vectors(folder / name)
        error = max(abs(a - b) for a, b in zip(rows["mac"], rows[writer], strict=True))
        print(f"{writer} max component difference {error:.9g}", flush=True)
        assert error <= 1e-4

    source.unlink()
    reference = {}
    for writer in PLATFORMS:
        for reader in PLATFORMS:
            maximum = 0.0
            for query in QUERIES:
                report = run(reader, folder, "search", "--index", f"{writer}.rse",
                             "--query", query, "--top-k", "9")
                assert report["document_embeddings_generated"] == 0
                hits = [(h["id"], h["score"]) for h in report["results"]]
                assert len(hits) == 9
                if writer == reader == "mac":
                    print(query, hits[0])
                expected = reference.setdefault(query, hits)
                for (a, x), (b, y) in zip(expected, hits, strict=True):
                    assert a == b, (writer, reader, a, b)
                    maximum = max(maximum, abs(x - y))
            print(f"{writer} -> {reader} max score difference {maximum:.9g}", flush=True)
            assert maximum <= 1e-6
