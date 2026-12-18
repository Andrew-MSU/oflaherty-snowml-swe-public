"""Vendored raw files match the checked-in manifest."""

from pathlib import Path

from snowml.manifest import verify_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_raw_manifest_matches_bytes_on_disk():
    manifest = verify_manifest(ROOT)
    assert len(manifest) >= 9
    assert any(path.endswith("box_canyon_hourly_midnight_2003_2024.csv") for path in manifest["path"])
