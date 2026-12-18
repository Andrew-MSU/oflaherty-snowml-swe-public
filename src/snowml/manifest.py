"""SHA-256 checks for the vendored station-level files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> pd.DataFrame:
    manifest = pd.read_csv(root / "config" / "data_manifest.csv")
    problems = []
    for row in manifest.itertuples(index=False):
        path = root / row.path
        if not path.is_file():
            problems.append(f"missing {row.path}")
            continue
        digest = file_sha256(path)
        if digest != row.sha256:
            problems.append(f"checksum mismatch for {row.path}")
        if path.stat().st_size != int(row.bytes):
            problems.append(f"size mismatch for {row.path}")
    if problems:
        raise SystemExit("Raw-data manifest failed:\n" + "\n".join(problems))
    return manifest
