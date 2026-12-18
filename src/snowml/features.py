"""Build the station-day modeling table from the vendored extracts.

SNOTEL WTEQ (inches) becomes SWE in millimetres. SNOTEL SNWD (inches) becomes
depth in metres. HRRR WEASD and SNOD are already mm and metres.

The join key is the calendar date. SNOTEL rows are the AWDB observation stamped
00:00, which UpdatedSNOTEL.R treated as UTC. HRRR rows are the 07:00 UTC
analysis, midnight Mountain Standard Time. The two clocks differ by seven hours.
Daily SWE changes little over that gap, and the archived extracts do not carry
an hour, so the manuscript table keeps the calendar-date join.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from snowml.config import load_stations
from snowml.geo import haversine_km
from snowml.units import (
    assert_archived_snotel_is_inches,
    assert_hrrr_snow_units,
    depth_inches_to_m,
    flag_implausible_hrrr_snod,
    swe_inches_to_mm,
)


def snotel_path(root: Path, station_id: str) -> Path:
    return root / "data" / "raw" / "snotel" / f"{station_id}_hourly_midnight_2003_2024.csv"


def load_snotel(root: Path, stations: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    frames = []
    limits = cfg["units"]
    for station_id in stations["station_id"]:
        path = snotel_path(root, station_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = pd.read_csv(path)
        assert_archived_snotel_is_inches(
            raw["WTEQ"],
            raw["SNWD"],
            station=station_id,
            max_swe_inches=float(limits["max_plausible_swe_inches"]),
            max_depth_inches=float(limits["max_plausible_depth_inches"]),
        )
        frame = pd.DataFrame(
            {
                "station": station_id,
                "date": pd.to_datetime(raw["DateTime"], errors="coerce").dt.normalize(),
                "swe_in": pd.to_numeric(raw["WTEQ"], errors="coerce"),
                "depth_in": pd.to_numeric(raw["SNWD"], errors="coerce"),
            }
        )
        frame["swe_mm"] = swe_inches_to_mm(frame["swe_in"])
        frame["depth_m"] = depth_inches_to_m(frame["depth_in"])
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["date"]).drop_duplicates(["station", "date"], keep="first")
    return out.sort_values(["station", "date"]).reset_index(drop=True)


def load_hrrr(root: Path, cfg: dict) -> pd.DataFrame:
    path = root / "data" / "raw" / "hrrr" / "hrrr_at_snotel_alldays.csv"
    hrrr = pd.read_csv(path)
    hrrr["date"] = pd.to_datetime(hrrr["date"], errors="coerce").dt.normalize()
    for col in ["TMP2m", "TAVG", "RH2m", "WEASD", "SNOD", "WSPD10", "DSWRF_inst", "lat", "lon"]:
        hrrr[col] = pd.to_numeric(hrrr[col], errors="coerce")
    limits = cfg["units"]
    assert_hrrr_snow_units(
        hrrr["WEASD"],
        hrrr["SNOD"],
        min_weasd=float(limits["min_plausible_hrrr_weasd_mm"]),
        max_weasd=float(limits["max_plausible_hrrr_weasd_mm"]),
        min_snod=float(limits["min_plausible_hrrr_snod_m"]),
        max_snod=float(limits["max_plausible_hrrr_snod_m"]),
    )
    hrrr = hrrr.rename(columns={"lat": "hrrr_lat", "lon": "hrrr_lon"})
    return hrrr.sort_values(["station", "date"]).reset_index(drop=True)


def water_year(dates: pd.Series) -> pd.Series:
    return dates.dt.year + (dates.dt.month >= 10).astype(int)


def assemble_feature_table(
    snotel: pd.DataFrame,
    hrrr: pd.DataFrame,
    stations: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the modeling table and the HRRR rows removed by the SNOD glitch rule."""
    site = stations.rename(columns={"station_id": "station"})[
        ["station", "lat", "lon", "elev_m", "slope_deg", "aspect_deg"]
    ]
    keep_hrrr = [
        "station",
        "date",
        "hrrr_lat",
        "hrrr_lon",
        "TMP2m",
        "TAVG",
        "RH2m",
        "WEASD",
        "SNOD",
        "WSPD10",
        "DSWRF_inst",
    ]
    merged = hrrr[keep_hrrr].merge(
        snotel[["station", "date", "swe_in", "depth_in", "swe_mm", "depth_m"]],
        on=["station", "date"],
        how="inner",
    )
    merged = merged.merge(site, on="station", how="left")
    if merged["elev_m"].isna().any():
        missing = sorted(merged.loc[merged["elev_m"].isna(), "station"].unique())
        raise ValueError(f"HRRR stations with no station-table row: {missing}")

    qc_cfg = cfg["hrrr_qc"]
    glitch = flag_implausible_hrrr_snod(
        merged["SNOD"],
        merged["WEASD"],
        min_depth_m=float(qc_cfg["implausible_snod_min_depth_m"]),
        max_swe_mm=float(qc_cfg["implausible_snod_max_swe_mm"]),
    )
    excluded = merged.loc[glitch].copy()
    table = merged.loc[~glitch].copy()

    doy = table["date"].dt.dayofyear.to_numpy()
    table["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    table["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    aspect = np.deg2rad(table["aspect_deg"].to_numpy(dtype=float))
    table["aspect_sin"] = np.sin(aspect)
    table["aspect_cos"] = np.cos(aspect)
    table["water_year"] = water_year(table["date"])
    table["hrrr_offset_km"] = haversine_km(table["lat"], table["lon"], table["hrrr_lat"], table["hrrr_lon"])

    years = set(int(y) for y in cfg["water_years"])
    table = table.loc[table["water_year"].isin(years)].copy()
    table = table.sort_values(["station", "date"]).reset_index(drop=True)
    if table.duplicated(["station", "date"]).any():
        raise ValueError("Duplicate station-date rows after the HRRR–SNOTEL join")
    excluded = excluded.sort_values(["station", "date"]).reset_index(drop=True)
    return table, excluded


def build_feature_table(root: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    stations = load_stations(root)
    snotel = load_snotel(root, stations, cfg)
    hrrr = load_hrrr(root, cfg)
    return assemble_feature_table(snotel, hrrr, stations, cfg)


def write_feature_table(root: Path, table: pd.DataFrame, excluded: pd.DataFrame) -> Path:
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "station_day.csv"
    table.to_csv(path, index=False)
    qc_path = root / "outputs" / "tables" / "hrrr_qc_excluded.csv"
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ["station", "date", "WEASD", "SNOD", "swe_mm", "depth_m"] if c in excluded.columns]
    excluded[cols].to_csv(qc_path, index=False)
    return path
