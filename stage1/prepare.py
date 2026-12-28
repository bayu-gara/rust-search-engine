"""Explicit setup for native inference or a Linux Docker target."""
import argparse
import hashlib
import json
import platform
import subprocess
import tarfile
from pathlib import Path

targets = {
    "darwin/arm64": ("osx-arm64", "libonnxruntime.dylib"),
    "linux/arm64": ("linux-aarch64", "libonnxruntime.so.1.24.4"),
    "linux/amd64": ("linux-x64", "libonnxruntime.so.1.24.4"),
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--target", choices=targets, help="defaults to the current OS and CPU")
parser.add_argument("--inference-only", action="store_true", help="skip Python reference assets")
args = parser.parse_args()
machine = platform.machine().lower()
arch = {"aarch64": "arm64", "x86_64": "amd64"}.get(machine, machine)
target = args.target or f"{platform.system().lower()}/{arch}"
if target not in targets:
    parser.error(f"unsupported native target {target}. Select a Linux Docker target with --target")
package, filename = targets[target]
root = Path(".stage1")
root.mkdir(exist_ok=True)
revision = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
base = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{revision}"
archive = f"onnxruntime-{package}-1.24.4"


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
library = f"{archive}/lib/{filename}"
# Re-extracting in place can truncate a library mapped by a running search.
if not (root / library).exists():
    with tarfile.open(runtime) as tar:
        tar.extractall(root, filter="data")
verify(root / library, library)
download(f"{base}/onnx/model.onnx", "model.onnx")
download(f"{base}/tokenizer.json", "tokenizer.json")
if not args.inference_only:
    for name in ("tokenizer_config.json", "special_tokens_map.json",
                 "vocab.txt", "config.json", "model.safetensors"):
        download(f"{base}/{name}", name)
