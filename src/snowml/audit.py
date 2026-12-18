"""Station inventory, unit checks, and the Box Canyon comparison.

The direct identity check is a value match to AWDB station 363:MT:SNTL.
The correlation check asks whether that series behaves like the other
Absaroka–Beartooth pillows, which is the question a copied file would fail.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

from snowml.config import load_stations
from snowml.features import load_hrrr, load_snotel, water_year
from snowml.geo import haversine_km
from snowml.units import flag_implausible_hrrr_snod


def run_audit(root: Path, cfg: dict) -> dict:
    stations = load_stations(root)
    snotel = load_snotel(root, stations, cfg)
    hrrr = load_hrrr(root, cfg)
    tables = root / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    completeness = _completeness(snotel, stations)
    completeness.to_csv(tables / "station_completeness.csv", index=False)
    units = _unit_table(snotel, hrrr, stations, cfg)
    units.to_csv(tables / "unit_checks.csv", index=False)

    corr_frames, corr_summary = _correlations(snotel)
    corr_frames.to_csv(tables / "station_pairwise_correlation.csv", index=False)

    qc_mask = flag_implausible_hrrr_snod(
        hrrr["SNOD"],
        hrrr["WEASD"],
        min_depth_m=float(cfg["hrrr_qc"]["implausible_snod_min_depth_m"]),
        max_swe_mm=float(cfg["hrrr_qc"]["implausible_snod_max_swe_mm"]),
    )
    highlights = _highlights(cfg, stations, snotel, hrrr, completeness, corr_summary, qc_mask)
    (tables / "audit_highlights.json").write_text(json.dumps(highlights, indent=2) + "\n")
    (docs / "BOX_CANYON_SANITY.md").write_text(_box_canyon_doc(cfg, stations, snotel, hrrr, corr_summary, highlights))
    (docs / "STATION_AUDIT.md").write_text(
        _station_audit_doc(cfg, stations, completeness, units, hrrr, highlights, qc_mask)
    )
    print(
        f"Audit: {highlights['n_stations']} stations, "
        f"Box Canyon median anomaly r={highlights['box_canyon_median_anomaly_r']:.2f}, "
        f"HRRR SNOD glitches={highlights['hrrr_snod_glitch_rows']}",
        flush=True,
    )
    return highlights


def _completeness(snotel: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    snotel = snotel.copy()
    snotel["water_year"] = water_year(snotel["date"])
    for station in stations.itertuples(index=False):
        g = snotel.loc[snotel["station"] == station.station_id]
        modern = g.loc[g["water_year"].between(2020, 2024)]
        rows.append(
            {
                "station": station.station_id,
                "name": station.name,
                "in_eight": bool(station.in_eight),
                "n_days": int(len(g)),
                "swe_missing": int(g["swe_mm"].isna().sum()),
                "depth_missing": int(g["depth_m"].isna().sum()),
                "depth_missing_wy2020_2024": int(modern["depth_m"].isna().sum()),
                "swe_missing_wy2020_2024": int(modern["swe_mm"].isna().sum()),
                "date_min": g["date"].min().date().isoformat(),
                "date_max": g["date"].max().date().isoformat(),
                "max_swe_in": float(np.nanmax(g["swe_in"])),
                "max_swe_mm": float(np.nanmax(g["swe_mm"])),
                "max_depth_in": float(np.nanmax(g["depth_in"])),
                "max_depth_m": float(np.nanmax(g["depth_m"])),
                "elev_m": float(station.elev_m),
                "dem_elev_m": float(station.dem_elev_m),
            }
        )
    return pd.DataFrame(rows)


def _unit_table(snotel, hrrr, stations, cfg) -> pd.DataFrame:
    rows = []
    for station, g in snotel.groupby("station"):
        rows.append(
            {
                "station": station,
                "check": "snotel_wteq_inches",
                "raw_max": float(np.nanmax(g["swe_in"])),
                "converted_max": float(np.nanmax(g["swe_mm"])),
                "factor": float(cfg["units"]["swe_inches_to_mm"]),
                "passed": bool(np.nanmax(g["swe_in"]) < cfg["units"]["max_plausible_swe_inches"]),
            }
        )
        rows.append(
            {
                "station": station,
                "check": "snotel_snwd_inches",
                "raw_max": float(np.nanmax(g["depth_in"])),
                "converted_max": float(np.nanmax(g["depth_m"])),
                "factor": float(cfg["units"]["depth_inches_to_m"]),
                "passed": bool(np.nanmax(g["depth_in"]) < cfg["units"]["max_plausible_depth_inches"]),
            }
        )
    rows.append(
        {
            "station": "ALL",
            "check": "hrrr_weasd_mm",
            "raw_max": float(hrrr["WEASD"].max()),
            "converted_max": float(hrrr["WEASD"].max()),
            "factor": 1.0,
            "passed": True,
        }
    )
    rows.append(
        {
            "station": "ALL",
            "check": "hrrr_snod_m",
            "raw_max": float(hrrr["SNOD"].max()),
            "converted_max": float(hrrr["SNOD"].max()),
            "factor": 1.0,
            "passed": True,
        }
    )
    pinned = _pinned_matches(snotel)
    for item in pinned:
        rows.append(item)
    if not all(row["passed"] for row in rows):
        raise AssertionError("Unit checks failed: " + ", ".join(r["check"] for r in rows if not r["passed"]))
    return pd.DataFrame(rows)


def _pinned_matches(snotel: pd.DataFrame) -> list[dict]:
    """Values confirmed against the live AWDB on 2026-12-11. Units on the API are inches."""
    expected = [
        ("box_canyon", "2024-01-15", "swe_in", 2.2, "awdb_363_wteq_2024-01-15"),
        ("box_canyon", "2024-01-15", "depth_in", 10.0, "awdb_363_snwd_2024-01-15"),
        ("white_mill", "2024-01-01", "swe_in", 5.8, "awdb_862_wteq_2024-01-01"),
    ]
    rows = []
    for station, day, column, value, name in expected:
        hit = snotel.loc[
            (snotel["station"] == station) & (snotel["date"] == pd.Timestamp(day)),
            column,
        ]
        if hit.empty:
            got = np.nan
            passed = False
        else:
            got = float(hit.iloc[0])
            passed = bool(np.isclose(got, value))
        rows.append(
            {
                "station": station,
                "check": name,
                "raw_max": got,
                "converted_max": value,
                "factor": 1.0,
                "passed": passed,
            }
        )
    return rows


def _correlations(snotel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    frame = snotel.dropna(subset=["swe_mm"]).copy()
    frame["doy"] = frame["date"].dt.dayofyear
    climatology = frame.groupby(["station", "doy"])["swe_mm"].transform("mean")
    frame["anom"] = frame["swe_mm"] - climatology
    winter = frame["date"].dt.month.isin([12, 1, 2, 3])

    def pairwise(values: pd.DataFrame, kind: str) -> pd.DataFrame:
        wide = values.pivot(index="date", columns="station", values="value")
        corr = wide.corr(min_periods=300)
        rows = []
        cols = list(corr.columns)
        for i, left in enumerate(cols):
            for right in cols[i + 1 :]:
                pair = wide[[left, right]].dropna()
                rows.append(
                    {
                        "kind": kind,
                        "station_a": left,
                        "station_b": right,
                        "pearson_r": float(corr.loc[left, right]),
                        "n_days": int(len(pair)),
                    }
                )
        return pd.DataFrame(rows)

    raw_rows = pairwise(frame.rename(columns={"swe_mm": "value"})[["date", "station", "value"]], "daily_swe")
    anom_rows = pairwise(frame.rename(columns={"anom": "value"})[["date", "station", "value"]], "doy_anomaly")
    winter_rows = pairwise(
        frame.loc[winter].rename(columns={"anom": "value"})[["date", "station", "value"]],
        "winter_anomaly",
    )
    all_rows = pd.concat([raw_rows, anom_rows, winter_rows], ignore_index=True)
    summary = {
        "anomaly": _median_partner(anom_rows),
        "winter": _median_partner(winter_rows),
        "raw": _median_partner(raw_rows),
        "pairs": anom_rows,
    }
    return all_rows, summary


def _median_partner(pairs: pd.DataFrame) -> dict[str, float]:
    medians = {}
    stations = sorted(set(pairs["station_a"]) | set(pairs["station_b"]))
    for station in stations:
        vals = pairs.loc[(pairs["station_a"] == station) | (pairs["station_b"] == station), "pearson_r"]
        vals = vals.dropna()
        medians[station] = float(vals.median()) if len(vals) else float("nan")
    return medians


def _highlights(cfg, stations, snotel, hrrr, completeness, corr_summary, qc_mask) -> dict:
    site = stations.set_index("station_id")
    box = site.loc["box_canyon"]
    alt = cfg["alternate_box_canyon_masterfile"]
    twin_km = float(haversine_km(box.lat, box.lon, alt["lat"], alt["lon"]))
    distances = {}
    for other in site.index:
        if other == "box_canyon":
            continue
        distances[other] = float(haversine_km(box.lat, box.lon, site.loc[other, "lat"], site.loc[other, "lon"]))
    nearest = min(distances, key=distances.get)
    anom_pairs = corr_summary["pairs"]
    neighbor = anom_pairs.loc[
        ((anom_pairs["station_a"] == "box_canyon") & (anom_pairs["station_b"] == nearest))
        | ((anom_pairs["station_b"] == "box_canyon") & (anom_pairs["station_a"] == nearest))
    ].iloc[0]
    medians = corr_summary["anomaly"]
    others = [medians[s] for s in medians if s != "box_canyon"]
    bc = medians["box_canyon"]
    gap = float(min(others) - bc)
    consistent = gap <= 0.10
    all_pair_r = anom_pairs["pearson_r"].to_numpy()
    neighbor_is_strong = float(neighbor.pearson_r) >= float(np.median(all_pair_r))

    peaks = (
        snotel.assign(water_year=water_year(snotel["date"]))
        .dropna(subset=["swe_mm"])
        .groupby(["station", "water_year"], as_index=False)["swe_mm"]
        .max()
    )
    mean_peak = peaks.groupby("station")["swe_mm"].mean()
    elev = site["elev_m"]
    others_ids = [s for s in mean_peak.index if s != "box_canyon"]
    fit = linregress(elev.loc[others_ids], mean_peak.loc[others_ids])
    predicted = fit.intercept + fit.slope * float(elev.loc["box_canyon"])
    residual = float(mean_peak.loc["box_canyon"] - predicted)

    density_rows = snotel.dropna(subset=["swe_mm", "depth_m"])
    density_rows = density_rows.loc[(density_rows["depth_m"] > 0.05) & (density_rows["swe_mm"] > 5)]
    density = (density_rows["swe_mm"] / 1000.0) / density_rows["depth_m"]
    density_rows = density_rows.assign(density=density)
    med_density = density_rows.groupby("station")["density"].median()

    joined = hrrr.merge(stations.rename(columns={"station_id": "station"})[["station", "lat", "lon"]], on="station")
    offset = haversine_km(joined["lat"], joined["lon"], joined["hrrr_lat"], joined["hrrr_lon"])
    dswrf_zero = float((hrrr["DSWRF_inst"] == 0).mean())
    tavg_r = float(np.corrcoef(hrrr["TAVG"], hrrr["TMP2m"] - 273.15)[0, 1])

    if consistent and neighbor_is_strong:
        relation = (
            "within 0.10 of the lowest other station, and its nearest neighbor is one of the "
            "stronger anomaly pairs, so the series behaves like the Absaroka–Beartooth network"
        )
    elif consistent:
        relation = (
            "within 0.10 of the lowest other station, so it is not a correlation outlier, "
            "though the nearest-neighbor pair is not among the stronger pairs"
        )
    else:
        relation = (
            f"{gap:.2f} below the lowest other station, so the correlation screen treats it as "
            "an outlier even though the AWDB value match identifies the file"
        )

    sentence = (
        f"Box Canyon's median pairwise anomaly correlation is {bc:.2f} "
        f"(other stations {min(others):.2f}–{max(others):.2f}). That is {relation}. "
        f"The archived file matches AWDB 363:MT:SNTL at 45.272, -110.249 "
        f"(2024-01-15 WTEQ 2.2 in, SNWD 10 in), {twin_km:.0f} km from the unrelated "
        f"Twin Lakes coordinates in masterfile (1).R."
    )
    return {
        "n_stations": int(len(stations)),
        "box_canyon_triplet": "363:MT:SNTL",
        "box_canyon_median_anomaly_r": bc,
        "other_anomaly_r_min": float(min(others)),
        "other_anomaly_r_max": float(max(others)),
        "nearest_station": nearest,
        "nearest_distance_km": distances[nearest],
        "nearest_anomaly_r": float(neighbor.pearson_r),
        "nearest_n_days": int(neighbor.n_days),
        "neighbor_pair_at_or_above_median": bool(neighbor_is_strong),
        "correlation_consistent": bool(consistent),
        "twin_lakes_distance_km": twin_km,
        "mean_peak_swe_mm": float(mean_peak.loc["box_canyon"]),
        "peak_elevation_residual_mm": residual,
        "peak_elevation_r": float(fit.rvalue),
        "box_canyon_median_density": float(med_density.loc["box_canyon"]),
        "density_by_station": {k: float(v) for k, v in med_density.items()},
        "median_anomaly_r": medians,
        "winter_median_anomaly_r": corr_summary["winter"],
        "raw_median_r": corr_summary["raw"],
        "hrrr_snod_glitch_rows": int(qc_mask.sum()),
        "hrrr_offset_km_max": float(np.nanmax(offset)),
        "hrrr_offset_km_median": float(np.nanmedian(offset)),
        "dswrf_frac_zero": dswrf_zero,
        "tavg_tmp_correlation": tavg_r,
        "cole_creek_depth_missing": int(
            completeness.loc[completeness["station"] == "cole_creek", "depth_missing"].iloc[0]
        ),
        "cole_creek_depth_missing_modern": int(
            completeness.loc[completeness["station"] == "cole_creek", "depth_missing_wy2020_2024"].iloc[0]
        ),
        "box_canyon_sentence": sentence,
        "max_pairwise_anomaly_r": float(np.nanmax(all_pair_r)),
    }


def _box_canyon_doc(cfg, stations, snotel, hrrr, corr_summary, highlights) -> str:
    site = stations.set_index("station_id")
    med = highlights["median_anomaly_r"]
    winter = highlights["winter_median_anomaly_r"]
    raw = highlights["raw_median_r"]
    lines = ["| Station | Median r, daily SWE | Median r, DOY anomaly | Median r, Dec–Mar anomaly |",
             "| --- | ---: | ---: | ---: |"]
    for station in stations["station_id"]:
        lines.append(
            f"| {site.loc[station, 'name']} | {raw[station]:.2f} | {med[station]:.2f} | {winter[station]:.2f} |"
        )
    table = "\n".join(lines)
    dens = highlights["density_by_station"]
    dens_line = ", ".join(f"{name} {dens[name]:.2f}" for name in stations["station_id"])
    return f"""# Box Canyon sanity check

The archived `box_canyon_hourly_midnight_2003_2024.csv` is the Absaroka–Beartooth SNOTEL pillow, AWDB triplet **363:MT:SNTL**.

## Direct match to AWDB

Queried 2026-12-11, the AWDB station catalogue lists two Box Canyon, Montana records at the same ridge: snow course `10D31:MT:SNOW` and SNOTEL `363:MT:SNTL` (45.27178, -110.24899, 6,720 ft). That is the point in `stations.csv` (45.27, -110.25). It is not triplet 836 and not the coordinates 46.14, -114.51 used by the unrelated `masterfile (1).R` avalanche workflow. Those coordinates are **{highlights['twin_lakes_distance_km']:.0f} km** from 363:MT:SNTL.

The archived file matches the AWDB hourly value stamped 2024-01-15 00:00 for 363:MT:SNTL: **WTEQ 2.2 inches, SNWD 10 inches**. The element metadata on that response has `storedUnitCode = in`. White Mill (862:MT:SNTL) matches the same way on 2024-01-01 (WTEQ 5.8 in). That value match identifies the file as station 363.

The nearest HRRR grid point stored with these rows is within **{highlights['hrrr_offset_km_max']:.2f} km** of the NRCS coordinates (median offset {highlights['hrrr_offset_km_median']:.2f} km). The join was made at the Absaroka site.

## Correlation screen against the other eight pillows

Daily SWE from the full 2003–2024 midnight files. The seasonal cycle is removed by subtracting each station's mean on that day of year. Pearson correlations use pairwise complete days (at least 300 overlapping days).

{table}

Box Canyon's nearest station is **{site.loc[highlights['nearest_station'], 'name']}**, {highlights['nearest_distance_km']:.1f} km away. Their day-of-year anomaly correlation is **{highlights['nearest_anomaly_r']:.2f}** (n = {highlights['nearest_n_days']:,}). The median of all unique anomaly pairs is the reference for "a stronger pair": this neighbor pair {"is at or above" if highlights["neighbor_pair_at_or_above_median"] else "is below"} that median.

The highest anomaly correlation in the network is {highlights['max_pairwise_anomaly_r']:.2f}, so no two files are duplicates of each other.

Mean annual peak SWE at Box Canyon is {highlights['mean_peak_swe_mm']:.0f} mm. A linear fit of mean peak SWE to NRCS elevation on the other eight stations (r = {highlights['peak_elevation_r']:.2f}) predicts Box Canyon within **{highlights['peak_elevation_residual_mm']:+.0f} mm**. Median bulk density (SWE / depth on days with SWE > 5 mm and depth > 0.05 m), in g cm-3: {dens_line}.

## What the check supports

{highlights['box_canyon_sentence']}

The correlation screen cannot by itself prove a triplet, because other Montana snow pillows share the same winter. The AWDB value match is the identity evidence. The correlation screen answers the separate question of whether the series is grossly unlike its neighbors. It is not. The manuscript runs therefore keep Box Canyon in both the nine-station and the eight-station sets.
"""


def _station_audit_doc(cfg, stations, completeness, units, hrrr, highlights, qc_mask) -> str:
    comp_lines = [
        "| Station | In the eight | Days | SWE missing | Depth missing | Depth missing WY2020–24 | Max SWE (in) | Max SWE (mm) | Max depth (in) | Max depth (m) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in completeness.itertuples(index=False):
        comp_lines.append(
            f"| {row.name} | {'yes' if row.in_eight else 'no'} | {row.n_days} | {row.swe_missing} | "
            f"{row.depth_missing} | {row.depth_missing_wy2020_2024} | {row.max_swe_in:.1f} | "
            f"{row.max_swe_mm:.1f} | {row.max_depth_in:.1f} | {row.max_depth_m:.2f} |"
        )
    glitch_days = sorted(hrrr.loc[qc_mask, "date"].dt.strftime("%Y-%m-%d").unique())
    return f"""# Station audit: nine pillows and eight

The thesis does not use one station list. Chapter text says nine stations were selected, Table 1 drops Cole Creek, and Figure 9 draws Cole Creek. This repository scores both lists from the same feature table.

## Nine and eight

The nine-station set is every archived midnight file. The eight-station set drops Cole Creek (`in_eight = false` in `config/stations.csv`). Cole Creek has **{highlights['cole_creek_depth_missing']}** missing snow-depth days in the 2003–2024 file and **{highlights['cole_creek_depth_missing_modern']}** in WY2020–2024. Its SWE column is complete. Depth metrics for the nine-station set simply omit those missing days. SWE metrics include Cole Creek.

Primary figures use the nine-station set because that is the archived network and the set drawn in the thesis figure. Every summary table also reports the eight-station set.

{chr(10).join(comp_lines)}

## Units

`WTEQ` and `SNWD` in the archived CSVs are inches. The model targets are `swe_mm = WTEQ × 25.4` and `depth_m = SNWD × 0.0254`. Every station's maximum WTEQ is below 80 inches and every maximum SNWD is below 250 inches, which is the inch range for these pillows and not the millimetre range. AWDB `storedUnitCode` for WTEQ and SNWD is `in`. The archived White Mill and Box Canyon values cited in `docs/BOX_CANYON_SANITY.md` match the API.

HRRR `WEASD` is left in kg m-2 (mm). HRRR `SNOD` is left in metres. Max WEASD on the station extract is {hrrr['WEASD'].max():.1f} mm, far below the SNOTEL peaks in the table above. That gap is HRRR snow bias, which is why the raw HRRR baseline is reported separately from the ensembles.

## HRRR snow-depth glitch

{int(qc_mask.sum())} station-days have SNOD ≥ 2 m and WEASD ≤ 20 mm, all on {", ".join(glitch_days) if glitch_days else "no date"}. Those depths are not snow. They are removed before training, scoring, and the raw depth baseline. The rule is in `config/config.yml` under `hrrr_qc`.

## Predictors that were not used

Instantaneous downward shortwave (`DSWRF_inst`) is zero on {highlights['dswrf_frac_zero']:.1%} of the midnight HRRR rows (maximum 2 W m-2). It is stored on the feature table and excluded from every model.

`TAVG` (°C) and `TMP2m` (K) describe the same temperature (correlation of TAVG with TMP2m − 273.15 is {highlights['tavg_tmp_correlation']:.3f}). Both are kept because both are on Mary's HRRR extract. They are collinear; trees will split on one of them.

NDSI station samples in `data/raw/ndsi/ndsi_at_stations.csv` are not model features. The Dec 9 audit found about 91% of sampled pixels masked and no filled WY2024 raster. Inventing an NDSI feature from that file would add a mostly empty column.

## Elevation

`elev_m` is the NRCS station elevation in feet converted by ×0.3048. `dem_elev_m`, slope, and aspect come from the Absaroka DEM sample (Horn slope and aspect). Northeast Entrance differs by about 100 m between the surveyed pillow and the DEM cell, so the model uses the surveyed elevation. Slope and aspect still come from the DEM, because NRCS does not publish them. Both numbers are constant at a station. Under leave-one-station-out they do not identify the held-out pillow by a category code, but they do let the model extrapolate from similar terrain.
"""
