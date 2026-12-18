"""AWDB download of midnight SNOTEL rows.

This is the Python replacement for ``UpdatedSNOTEL.R``. The R file in this
directory is the archival copy and is not valid R as saved: the date and path
placeholders are comments. The archived CSVs were produced by keeping the AWDB
timestamp whose clock reads 00:00 after that script parsed timestamps as UTC.

``make reproduce`` does not call this module. It reads ``data/raw/snotel/``.
A fresh download writes new CSVs only with ``--force``.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from snowml.features import snotel_path

AWDB_DATA = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data"
USER_AGENT = "snowml-manuscript/1.0 (Absaroka-Beartooth SWE; research)"


def parse_awdb_values(payload) -> pd.DataFrame:
    """Normalize an AWDB /data response to columns date, value."""
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    rows: list[tuple] = []
    for block in payload.get("data", []) or []:
        values = block.get("values") or []
        if isinstance(values, dict):
            for date, value in zip(values.get("date", []), values.get("value", [])):
                rows.append((date, value))
        else:
            for item in values:
                rows.append((item.get("date"), item.get("value")))
    frame = pd.DataFrame(rows, columns=["date", "value"])
    if frame.empty:
        return frame
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame


def filter_midnight(frame: pd.DataFrame, mode: str = "utc") -> pd.DataFrame:
    """Keep hour 0.

    ``utc`` reproduces UpdatedSNOTEL.R: parse the API timestamp as UTC and keep
    hour 0. The archived CSVs match those rows, and the calendar date written
    to the CSV is that UTC date.

    ``america-denver`` converts the same UTC timestamps to America/Denver and
    keeps local midnight. Use it only for a sensitivity test. The manuscript
    table is built from the archived UTC-midnight files.
    """
    if frame.empty:
        return frame.copy()
    if mode not in {"utc", "america-denver"}:
        raise ValueError(mode)
    stamps = pd.to_datetime(frame["date"], errors="coerce")
    stamps = stamps.dt.tz_localize("UTC")
    if mode == "utc":
        keep = (stamps.dt.hour == 0) & (stamps.dt.minute == 0)
        labels = stamps.dt.strftime("%Y-%m-%d")
    else:
        local = stamps.dt.tz_convert("America/Denver")
        keep = (local.dt.hour == 0) & (local.dt.minute == 0)
        labels = local.dt.strftime("%Y-%m-%d")
    out = frame.loc[keep].copy()
    out["date"] = labels.loc[keep].to_numpy()
    return out.reset_index(drop=True)


def fetch_element(triplet: str, element: str, begin: str, end: str, timeout: int = 120) -> pd.DataFrame:
    query = urllib.parse.urlencode(
        {
            "stationTriplets": triplet,
            "elements": element,
            "duration": "HOURLY",
            "beginDate": begin,
            "endDate": end,
            "periodRef": "END",
            "centralTendencyType": "NONE",
            "returnFlags": "false",
            "returnOriginalValues": "false",
            "returnSuspectData": "false",
        }
    )
    request = urllib.request.Request(f"{AWDB_DATA}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode())
    return parse_awdb_values(payload)


def download_station(
    triplet: str,
    elements: list[str],
    begin: str,
    end: str,
    *,
    midnight: str = "utc",
) -> pd.DataFrame:
    merged = None
    for element in elements:
        values = filter_midnight(fetch_element(triplet, element, begin, end), midnight)
        values = values.rename(columns={"value": element, "date": "DateTime"})
        values = values.drop_duplicates("DateTime", keep="first")
        merged = values if merged is None else merged.merge(values, on="DateTime", how="outer")
    if merged is None:
        return pd.DataFrame(columns=["DateTime", *elements])
    return merged.sort_values("DateTime").reset_index(drop=True)


def download_all(root: Path, stations: pd.DataFrame, cfg: dict, *, force: bool = False) -> list[Path]:
    spec = cfg["snotel_download"]
    written = []
    for row in stations.itertuples(index=False):
        path = snotel_path(root, row.station_id)
        if path.exists() and not force:
            raise FileExistsError(
                f"{path} already exists. The manuscript run uses this archived file. "
                "Pass --force to replace it with a new AWDB download."
            )
        frame = download_station(
            row.triplet,
            list(spec["elements"]),
            spec["begin"],
            spec["end"],
            midnight=spec["midnight"],
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        written.append(path)
    return written
