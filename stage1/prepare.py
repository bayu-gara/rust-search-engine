"""Explicit network setup for the macOS ARM64 compatibility experiment."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

root = Path(".stage1")
root.mkdir(exist_ok=True)
revision = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
base = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{revision}"
archive = "onnxruntime-osx-arm64-1.24.4"


hashes = json.loads(Path("stage1/assets.json").read_text())


def verify(path, name):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != hashes[name]:
        raise ValueError(f"checksum mismatch for {path}")
    print(digest, name, flush=True)


def download(url, name):
    path = root / name
    if not path.exists():
        print(f"Fetching {name}", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "300",
                        "--proto", "=https", "-o", tmp, url], check=True)
        verify(tmp, name)
        tmp.replace(path)
    else:
        verify(path, name)
    return path


runtime = download(
    f"https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/{archive}.tgz",
    archive + ".tgz",
)
with tarfile.open(runtime) as tar:
    tar.extractall(root, filter="data")
library = f"{archive}/lib/libonnxruntime.dylib"
verify(root / library, library)
download(f"{base}/onnx/model.onnx", "model.onnx")
for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.txt", "config.json", "model.safetensors"):
    download(f"{base}/{name}", name)
