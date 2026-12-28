"""Rebuild both comparison binaries from Git without switching the user's checkout."""
import io
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from compare import BUILDS, OUT


OUT.mkdir(parents=True, exist_ok=True)
for name, commit in BUILDS.items():
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        source = subprocess.check_output(["git", "archive", commit])
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            archive.extractall(work, filter="data")
        subprocess.run(["cargo", "build", "--release", "--offline", "--locked"], cwd=work, check=True)
        shutil.copy2(Path(work) / "target/release/rust-search-engine", OUT / name)
        print(name, commit)
