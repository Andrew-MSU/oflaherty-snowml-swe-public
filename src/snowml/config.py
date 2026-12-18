"""Repository paths, YAML config, and the station table."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from snowml.splits import SCHEME_META


def find_root() -> Path:
    env = os.environ.get("SNOWML_ROOT")
    if env:
        return Path(env).resolve()
    candidates = [Path.cwd(), *Path(__file__).resolve().parents]
    for cand in candidates:
        if (cand / "config" / "config.yml").is_file() and (cand / "src" / "snowml").is_dir():
            return cand
    raise FileNotFoundError("Cannot find the snowml repository root (config/config.yml).")


def load_config(root: Path | None = None) -> tuple[Path, dict]:
    root = root or find_root()
    with (root / "config" / "config.yml").open() as handle:
        cfg = yaml.safe_load(handle)
    return root, cfg


def set_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_stations(root: Path) -> pd.DataFrame:
    stations = pd.read_csv(root / "config" / "stations.csv")
    if stations["station_id"].duplicated().any():
        raise ValueError("station_id values are not unique")
    required = ["station_id", "name", "triplet", "lat", "lon", "elev_m", "slope_deg", "aspect_deg", "in_eight"]
    missing = [col for col in required if col not in stations.columns]
    if missing:
        raise ValueError(f"stations.csv missing columns: {missing}")
    # The nine pillows sit inside the manuscript AOI. Twin Lakes does not.
    if not stations["lat"].between(44.5, 46.0).all():
        raise ValueError("A station latitude is outside 44.5–46.0")
    if not stations["lon"].between(-112.0, -108.5).all():
        raise ValueError("A station longitude is outside -112.0–-108.5")
    if stations["triplet"].isna().any() or (stations["triplet"].astype(str).str.strip() == "").any():
        raise ValueError("Every station needs an AWDB triplet")
    return stations


def feature_columns(feature_set: str, cfg: dict) -> list[str]:
    """Column order is part of the seeded fit. Do not sort or append ad hoc."""
    if feature_set not in {"with_hrrr_snow", "without_hrrr_snow"}:
        raise KeyError(feature_set)
    block = cfg["features"]
    cols: list[str] = []
    cols.extend(block["meteorology"])
    cols.extend(block["terrain"])
    cols.extend(block["seasonality"])
    cols.extend(block["location"])
    if feature_set == "with_hrrr_snow":
        cols.extend(block["hrrr_snow"])
    excluded = {item["name"] for item in block.get("excluded", [])}
    banned = set(block["hrrr_snow"])
    if feature_set == "without_hrrr_snow" and banned & set(cols):
        raise RuntimeError(f"HRRR snow columns leaked into {feature_set}: {banned & set(cols)}")
    if excluded & set(cols):
        raise RuntimeError(f"Excluded columns are in the feature list: {excluded & set(cols)}")
    if len(cols) != len(set(cols)):
        raise RuntimeError(f"Duplicate feature columns: {cols}")
    return cols


def station_ids_for(stations: pd.DataFrame, station_set: dict) -> list[str]:
    exclude = set(station_set.get("exclude") or [])
    ids = [sid for sid in stations["station_id"].tolist() if sid not in exclude]
    if len(ids) < 3:
        raise ValueError(f"Station set {station_set['id']} has too few stations")
    return ids


def scheme_names(cfg: dict) -> list[str]:
    names = list(cfg["validation"]["schemes"])
    unknown = [name for name in names if name not in SCHEME_META]
    if unknown:
        raise KeyError(unknown)
    return names
