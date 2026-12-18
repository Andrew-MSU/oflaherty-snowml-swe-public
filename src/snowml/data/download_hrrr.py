"""Plan for rebuilding the HRRR station extract.

The manuscript metrics use ``data/raw/hrrr/hrrr_at_snotel_alldays.csv``, which
samples the nearest HRRR grid point to each SNOTEL station from the daily
midnight tables already built for WY2020–2024. Those full tables are about
2 GB and are not in this repository. ``data/raw/manifests/daily_file_manifest.txt``
lists the source file names.

The analysis hour is 07:00 UTC, midnight Mountain Standard Time. The bounding
box is longitude -112 to -108.5 and latitude 44.5 to 46.0. Fields are 2 m
temperature, the derived daily temperature stored as TAVG, 2 m relative
humidity, 10 m wind speed, surface downward shortwave, snow-water equivalent
(WEASD, kg m-2), and snow depth (SNOD, m).

``make reproduce`` does not download GRIB. ``download_hrrr_day`` is the Herbie
entry point for a later rebuild and raises if Herbie is not installed.
"""

from __future__ import annotations

import pandas as pd


def plan_hrrr_days(cfg: dict) -> pd.DatetimeIndex:
    years = [int(y) for y in cfg["water_years"]]
    start = pd.Timestamp(year=min(years) - 1, month=10, day=1)
    end = pd.Timestamp(year=max(years), month=9, day=30)
    hour = int(cfg["hrrr_download"]["cycle_hour_utc"])
    days = pd.date_range(start, end, freq="D")
    return days + pd.Timedelta(hours=hour)


def download_hrrr_day(when: pd.Timestamp, cfg: dict):
    """Fetch one HRRR analysis. Not used by the manuscript run."""
    try:
        from herbie import Herbie
    except ImportError as exc:
        raise SystemExit(
            "herbie-data is not installed. Install the optional 'download' extra "
            "to rebuild HRRR from NOAA. The vendored station extract is what "
            "`make reproduce` trains on."
        ) from exc
    aoi = cfg["aoi"]
    stamp = pd.Timestamp(when).strftime("%Y-%m-%d %H:%M")
    handle = Herbie(stamp, model="hrrr", product="sfc", fxx=0)
    dataset = handle.xarray(
        "(?:TMP:2 m above ground|RH:2 m above ground|WEASD:surface|SNOD:surface|"
        "WIND:10 m above ground|DSWRF:surface)",
        remove_grib=True,
    )
    return dataset.sel(
        longitude=slice(aoi["lon_min"], aoi["lon_max"]),
        latitude=slice(aoi["lat_max"], aoi["lat_min"]),
    )
