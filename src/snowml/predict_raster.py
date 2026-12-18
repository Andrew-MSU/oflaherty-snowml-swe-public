"""Reconstructed 30 m SWE and snow-depth maps.

Mary O'Flaherty's map-generation code was not recovered. This module follows
the thesis text (Chapters 3–5) and records where the reconstruction improves
on that description. It does not rewrite station scores or the committed
tables under ``outputs/tables``.

Each water-year map is one day: the cloud-free five-day NDSI composite closest
to the eight-station peak-SWE date. The ensemble is the equal-weight mean of
XGBoost, LightGBM, and CatBoost. Pixel-wise uncertainty is the sample standard
deviation of those three predictions.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from snowml.config import load_stations
from snowml.features import load_hrrr, load_snotel, water_year
from snowml.map_dates import (
    ASSUMPTIONS,
    IMPROVEMENTS,
    INPUT_SOURCES,
    as_celsius,
    choose_representative_day,
    dates_in_water_year,
    dswrf_is_uninformative,
    feature_names,
    fill_temporal_gaps,
    load_known_archive_dates,
    lower_median_date,
    parse_ndsi_date,
    seasonality,
    snod_to_metres,
    temporal_neighbors,
    water_year_of,
)
from snowml.models import MODEL_ORDER, make_regressor
from snowml.units import flag_implausible_hrrr_snod

DEM_CANDIDATES = [
    "dem.tif",
    "terrain/dem.tif",
    "absaroka_dem.tif",
    "absaroka_dem (1).tif",
    "terrain/absaroka_dem (1).tif",
]
SLOPE_CANDIDATES = [
    "slope.tif",
    "terrain/slope.tif",
    "Slope_absaro.tif",
    "terrain/Slope_absaro.tif",
]
ASPECT_CANDIDATES = [
    "aspect.tif",
    "terrain/aspect.tif",
    "Aspect_absaro.tif",
    "terrain/Aspect_absaro.tif",
]
TARGETS = (("swe_mm", "swe"), ("depth_m", "depth"))


def map_settings(cfg: dict) -> dict:
    settings = {
        "historical_years": [2020, 2021, 2022, 2023, 2024],
        "projection_years": [2025, 2026, 2027, 2028, 2029],
        "min_valid_fraction": 0.50,
        "min_train_rows": 40,
        "gap_fill_max_days": 3,
        "dswrf_midnight_max_wm2": 5.0,
        "hrrr_spacing_m": 3000.0,
    }
    settings.update(cfg.get("maps") or {})
    return settings


def _eight_stations(stations: pd.DataFrame) -> pd.DataFrame:
    flag = stations["in_eight"].map(lambda value: str(value).strip().lower() in {"true", "1", "yes"})
    chosen = stations.loc[flag].copy()
    if len(chosen) < 3:
        raise ValueError("The eight-station set (Cole Creek excluded) is missing from stations.csv")
    return chosen


def peak_swe_date(snotel: pd.DataFrame, stations: pd.DataFrame, year: int) -> date:
    peaks: list[date] = []
    for station_id in stations["station_id"]:
        rows = snotel.loc[snotel["station"] == station_id]
        rows = rows.loc[water_year(rows["date"]) == year]
        if rows["swe_mm"].notna().sum() == 0:
            continue
        when = rows.loc[rows["swe_mm"].idxmax(), "date"]
        peaks.append(pd.Timestamp(when).date())
    if not peaks:
        raise ValueError(f"WY{year} has no SNOTEL SWE at the eight Table 1 stations")
    return lower_median_date(peaks)


_INPUT_LABELS = {
    "dem": "DEM",
    "slope": "slope",
    "aspect": "aspect",
    "ndsi": "NDSI composites",
    "hrrr": "HRRR grid",
    "prism": "PRISM",
}


def _missing_line(kind: str, searched: list[str]) -> str:
    looked = "; ".join(searched) if searched else "(none of the expected names were present)"
    label = _INPUT_LABELS.get(kind, kind)
    return f"Missing {label}. Looked for: {looked}. Source: {INPUT_SOURCES[kind]}"


def locate_inputs(grids_root: Path) -> dict:
    from snowml.map_grid import find_ndsi_files, first_existing

    dem, dem_searched = first_existing(grids_root, DEM_CANDIDATES)
    slope, slope_searched = first_existing(grids_root, SLOPE_CANDIDATES)
    aspect, aspect_searched = first_existing(grids_root, ASPECT_CANDIDATES)
    ndsi_files, ndsi_searched = find_ndsi_files(grids_root)
    catalog: dict[date, Path] = {}
    duplicates: list[str] = []
    for path in ndsi_files:
        day = parse_ndsi_date(path.name)
        if day is None:
            continue
        if day in catalog:
            duplicates.append(f"{day.isoformat()}: {catalog[day]} and {path}")
            continue
        catalog[day] = path
    return {
        "dem": dem,
        "dem_searched": dem_searched,
        "slope": slope,
        "slope_searched": slope_searched,
        "aspect": aspect,
        "aspect_searched": aspect_searched,
        "catalog": catalog,
        "ndsi_searched": ndsi_searched,
        "duplicates": duplicates,
    }


def shared_missing(found: dict) -> list[str]:
    missing = []
    if found["duplicates"]:
        missing.append("Duplicate NDSI dates: " + "; ".join(found["duplicates"]))
    if found["dem"] is None:
        missing.append(_missing_line("dem", found["dem_searched"]))
    if found["slope"] is None:
        missing.append(_missing_line("slope", found["slope_searched"]))
    if found["aspect"] is None:
        missing.append(_missing_line("aspect", found["aspect_searched"]))
    return missing


def classify_year(
    year: int,
    *,
    local_dates: list[date],
    known_dates: list[date],
    shared: list[str],
    settings: dict,
) -> dict:
    """Decide whether a water year can be mapped before any raster is opened."""
    projection = {int(value) for value in settings["projection_years"]}
    if year in projection or year > max(projection, default=2029):
        return {
            "status": "blocked_prism",
            "reason": (
                f"WY{year} is a projection year in the thesis. It would use PRISM temperature and "
                "precipitation on the same representative-day framework. "
                + INPUT_SOURCES["prism"]
                + " No map was written."
            ),
        }
    in_local = dates_in_water_year(local_dates, year)
    in_known = dates_in_water_year(known_dates, year)
    if not in_local and not in_known:
        last = known_dates[-1].isoformat() if known_dates else "unknown"
        blocked = {
            "status": "blocked_archive",
            "reason": (
                f"WY{year} has no Sentinel-2 NDSI composite in the supplied directory or in the known "
                f"Drive archive (through {last}). The thesis interpolates gaps shorter than three days. "
                "Successive archived composites are five days apart or longer, and WY2024 begins on "
                "2023-10-01, 46 days after the last composite on 2023-08-16. That rule does not fill "
                "this water year. No other NDSI method was substituted. No map was written."
            ),
            "available_composite_dates": [],
        }
        if shared:
            blocked["shared_inputs_missing"] = list(shared)
        return blocked
    if not in_local:
        return {
            "status": "missing_inputs",
            "missing": shared
            + [
                (
                    f"Missing NDSI composites for WY{year}. The known archive lists {len(in_known)} "
                    f"window-start dates from {in_known[0].isoformat()} to {in_known[-1].isoformat()} "
                    f"in config/ndsi_composite_dates.txt. {_missing_line('ndsi', [])}"
                )
            ],
            "available_composite_dates": [day.isoformat() for day in in_known],
        }
    if shared:
        return {
            "status": "missing_inputs",
            "missing": list(shared),
            "available_composite_dates": [day.isoformat() for day in in_local],
        }
    return {
        "status": "runnable",
        "available_composite_dates": [day.isoformat() for day in in_local],
    }


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (date,)):
        return value.isoformat()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_status(out_dir: Path, report: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "status.json"
    path.write_text(json.dumps(_json_ready(report), indent=2) + "\n")
    return path


def format_report(report: dict) -> str:
    lines = [
        "30 m map reconstruction from the thesis text. Mary's map-generation code was not recovered.",
        "NDSI is the five-day composite on the dates that exist. It is not a daily field.",
        "",
    ]
    for year, info in report["years"].items():
        status = info["status"]
        lines.append(f"WY{year}  {status}")
        if info.get("reason"):
            lines.append(f"  {info['reason']}")
        for item in info.get("missing") or []:
            lines.append(f"  {item}")
        for item in info.get("shared_inputs_missing") or []:
            lines.append(f"  {item}")
        if info.get("representative_day"):
            lines.append(
                f"  Representative day {info['representative_day']} "
                f"({info.get('days_from_peak')} days from the eight-station peak date {info.get('peak_swe_date')}), "
                f"valid fraction {info.get('valid_fraction')}."
            )
        if info.get("dswrf"):
            lines.append(f"  {info['dswrf']}")
        if info.get("training_mode"):
            lines.append(f"  Training mode: {info['training_mode']}.")
        if info.get("outputs"):
            for name, path in info["outputs"].items():
                lines.append(f"  {name}: {path}")
    return "\n".join(lines)


def exit_code(report: dict) -> int:
    statuses = [info["status"] for info in report["years"].values()]
    if any(status in {"missing_inputs", "blocked_cloud", "blocked_train", "failed"} for status in statuses):
        return 1
    if "written" not in statuses:
        return 1
    return 0


def _guard_output_dir(root: Path, out_dir: Path) -> None:
    resolved = out_dir.resolve()
    protected = [
        (root / "outputs" / "tables").resolve(),
        (root / "outputs" / "figures").resolve(),
        (root / "data" / "raw").resolve(),
    ]
    for path in protected:
        if resolved == path or path in resolved.parents:
            raise SystemExit(
                f"Refusing to write maps into {path}. Station scores and committed tables stay where they are."
            )


def build_training_table(root: Path, cfg: dict, catalog: dict[date, Path]) -> tuple[pd.DataFrame, dict]:
    from snowml.map_grid import sample_ndsi

    stations = _eight_stations(load_stations(root))
    snotel = load_snotel(root, load_stations(root), cfg)
    hrrr = load_hrrr(root, cfg)
    days = set(catalog)
    snotel = snotel.loc[snotel["station"].isin(stations["station_id"])].copy()
    hrrr = hrrr.loc[hrrr["station"].isin(stations["station_id"])].copy()
    snotel["day"] = pd.to_datetime(snotel["date"]).dt.date
    hrrr["day"] = pd.to_datetime(hrrr["date"]).dt.date
    snotel = snotel.loc[snotel["day"].isin(days)]
    hrrr = hrrr.loc[hrrr["day"].isin(days)]
    merged = hrrr.merge(snotel[["station", "day", "swe_mm", "depth_m"]], on=["station", "day"], how="inner")
    meta = stations.set_index("station_id")
    merged["elev_m"] = merged["station"].map(meta["dem_elev_m"]).astype(float)
    merged["slope_deg"] = merged["station"].map(meta["slope_deg"]).astype(float)
    merged["lon"] = merged["station"].map(meta["lon"]).astype(float)
    merged["lat"] = merged["station"].map(meta["lat"]).astype(float)
    aspect = np.deg2rad(merged["station"].map(meta["aspect_deg"]).to_numpy(dtype=float))
    merged["aspect_sin"] = np.sin(aspect)
    merged["aspect_cos"] = np.cos(aspect)
    merged["water_year"] = [water_year_of(day) for day in merged["day"]]
    limits = cfg["hrrr_qc"]
    glitch = flag_implausible_hrrr_snod(
        merged["SNOD"],
        merged["WEASD"],
        min_depth_m=float(limits["implausible_snod_min_depth_m"]),
        max_swe_mm=float(limits["implausible_snod_max_swe_mm"]),
    )
    removed = int(np.asarray(glitch).sum())
    merged = merged.loc[~np.asarray(glitch)].copy()
    tmp, tmp_converted = as_celsius(merged["TMP2m"].to_numpy(dtype=float))
    snod, snod_converted = snod_to_metres(merged["SNOD"].to_numpy(dtype=float))
    merged["TMP2m"] = tmp
    merged["SNOD"] = snod
    merged["NDSI"] = np.nan
    notes = {
        "tmp2m_from_kelvin": tmp_converted,
        "snod_from_millimetres": snod_converted,
        "hrrr_glitch_rows_removed": removed,
        "station_acquisition_rows_before_ndsi": int(len(merged)),
    }
    for day, path in catalog.items():
        index = merged.index[merged["day"] == day]
        if len(index) == 0:
            continue
        merged.loc[index, "NDSI"] = sample_ndsi(
            path,
            merged.loc[index, "lon"].to_numpy(dtype=float),
            merged.loc[index, "lat"].to_numpy(dtype=float),
        )
    harmonics = merged["day"].map(seasonality)
    merged["sin_doy"] = [pair[0] for pair in harmonics]
    merged["cos_doy"] = [pair[1] for pair in harmonics]
    notes["rows_with_ndsi"] = int(merged["NDSI"].notna().sum())
    return merged, notes


def _fit_target(frame: pd.DataFrame, columns: list[str], target: str, cfg: dict, n_estimators: int, min_rows: int):
    subset = frame.dropna(subset=columns + [target])
    if len(subset) < min_rows:
        return None, int(len(subset))
    x = subset[columns].to_numpy(dtype=np.float64)
    y = subset[target].to_numpy(dtype=np.float64)
    models = []
    for name in MODEL_ORDER:
        model = make_regressor(
            name,
            cfg["models"],
            seed=int(cfg["seed"]),
            n_jobs=int(cfg["models"]["n_jobs"]),
            n_estimators=n_estimators,
        )
        model.fit(x, y)
        models.append(model)
    return models, int(len(subset))


def _ensemble(models, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stack = np.vstack([np.asarray(model.predict(rows), dtype=np.float64).reshape(-1) for model in models])
    return stack.mean(axis=0), stack.std(axis=0, ddof=1)


def _dswrf_decision(training: pd.DataFrame, grid_values: np.ndarray, settings: dict) -> tuple[bool, str]:
    limit = float(settings["dswrf_midnight_max_wm2"])
    train_zero = dswrf_is_uninformative(training["DSWRF_inst"], max_wm2=limit) if "DSWRF_inst" in training else True
    grid_zero = dswrf_is_uninformative(grid_values, max_wm2=limit)
    if train_zero and grid_zero:
        return False, (
            "DSWRF_inst was read and left out of the model. The thesis aligns HRRR to the nearest "
            "preceding analysis hour of the midnight SNOTEL observation (07:00 UTC in this repository). "
            f"Instantaneous shortwave on that snapshot is below {limit:g} W/m², so it has no spatial "
            "melt pattern. Slope and aspect remain the terrain controls on exposure. No daytime radiation field was invented."
        )
    if train_zero and not grid_zero:
        return False, (
            "DSWRF_inst on the map grid varies, but the station rows used for training are the midnight "
            "snapshot and are effectively zero. The model would be applied to a feature it did not see. "
            "The varying grid was not used, and no replacement radiation field was invented."
        )
    if grid_zero:
        return False, (
            "Training rows have non-zero DSWRF_inst, but the representative-day grid is below "
            f"{limit:g} W/m². The feature was left out so a zero map field is not treated as daytime radiation."
        )
    return True, (
        "DSWRF_inst is included. Both the training rows and the representative-day grid vary above "
        f"{limit:g} W/m². Continuous radiation is bilinearly resampled onto the DEM."
    )


def _predict_year(
    *,
    reference,
    profile,
    slope_path: Path,
    aspect_path: Path,
    ndsi_path: Path,
    neighbor_paths: list[tuple[date, Path]],
    day: date,
    hrrr_interpolators: dict | None,
    hrrr_tifs: dict | None,
    conversions: dict,
    models: dict,
    columns: list[str],
    out_dir: Path,
    year: int,
    settings: dict,
) -> dict:
    import rasterio

    from snowml.map_grid import (
        NODATA,
        iter_windows,
        output_profile,
        read_on_reference,
        read_window,
        sample_interpolator,
        window_centers,
    )

    sin_doy, cos_doy = seasonality(day)
    year_dir = out_dir / f"WY{year}"
    year_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "swe_mean": year_dir / "swe_ensemble_mean.tif",
        "swe_std": year_dir / "swe_ensemble_std.tif",
        "depth_mean": year_dir / "depth_ensemble_mean.tif",
        "depth_std": year_dir / "depth_ensemble_std.tif",
    }
    profile_out = output_profile(profile)
    dem_cells = 0
    ndsi_cells = 0
    filled_cells = 0
    handles = {key: rasterio.open(path, "w", **profile_out) for key, path in paths.items()}
    slope_ds = rasterio.open(slope_path)
    aspect_ds = rasterio.open(aspect_path)
    ndsi_ds = rasterio.open(ndsi_path)
    neighbor_ds = [(neighbor_day, rasterio.open(path)) for neighbor_day, path in neighbor_paths]
    tif_ds = {}
    if hrrr_tifs:
        tif_ds = {name: rasterio.open(path) for name, path in hrrr_tifs.items()}
    try:
        for window in iter_windows(int(reference.height), int(reference.width)):
            ndsi = read_on_reference(ndsi_ds, profile, window, resampling="bilinear")
            ndsi[(ndsi < -1.5) | (ndsi > 1.5)] = np.nan
            if neighbor_ds:
                neighbor_arrays = []
                for neighbor_day, dataset in neighbor_ds:
                    values = read_on_reference(dataset, profile, window, resampling="bilinear")
                    values[(values < -1.5) | (values > 1.5)] = np.nan
                    neighbor_arrays.append((neighbor_day, values))
                ndsi, changed = fill_temporal_gaps(
                    day,
                    ndsi,
                    neighbor_arrays,
                    max_gap_days=int(settings["gap_fill_max_days"]),
                )
                filled_cells += changed
            dem = read_window(reference, window)
            slope = read_on_reference(slope_ds, profile, window, resampling="bilinear")
            aspect = read_on_reference(aspect_ds, profile, window, resampling="nearest")
            dem_ok = np.isfinite(dem)
            dem_cells += int(dem_ok.sum())
            ndsi_cells += int(np.logical_and(np.isfinite(ndsi), dem_ok).sum())
            aspect_rad = np.deg2rad(aspect)
            xs, ys = window_centers(reference.transform, window)
            bands = {}
            for name in columns:
                if name == "NDSI":
                    bands[name] = ndsi
                elif name == "elev_m":
                    bands[name] = dem
                elif name == "slope_deg":
                    bands[name] = slope
                elif name == "aspect_sin":
                    bands[name] = np.sin(aspect_rad)
                elif name == "aspect_cos":
                    bands[name] = np.cos(aspect_rad)
                elif name == "sin_doy":
                    bands[name] = np.full(ndsi.shape, sin_doy)
                elif name == "cos_doy":
                    bands[name] = np.full(ndsi.shape, cos_doy)
                elif hrrr_interpolators is not None:
                    bands[name] = sample_interpolator(hrrr_interpolators[name], xs, ys)
                else:
                    values = read_on_reference(tif_ds[name], profile, window, resampling="bilinear")
                    if name == "TMP2m" and conversions.get("TMP2m_from_kelvin"):
                        values = values - 273.15
                    if name == "SNOD" and conversions.get("SNOD_from_millimetres"):
                        values = values / 1000.0
                    bands[name] = values
            valid = dem_ok & np.isfinite(ndsi)
            stacked = np.stack([bands[name] for name in columns], axis=-1)
            finite_features = np.isfinite(stacked).all(axis=-1)
            valid = valid & finite_features
            swe_mean = np.full(ndsi.shape, np.nan)
            swe_std = np.full(ndsi.shape, np.nan)
            depth_mean = np.full(ndsi.shape, np.nan)
            depth_std = np.full(ndsi.shape, np.nan)
            if valid.any():
                rows = stacked[valid]
                swe_m, swe_s = _ensemble(models["swe_mm"], rows)
                depth_m, depth_s = _ensemble(models["depth_m"], rows)
                swe_mean[valid] = np.clip(swe_m, 0.0, None)
                swe_std[valid] = swe_s
                depth_mean[valid] = np.clip(depth_m, 0.0, None)
                depth_std[valid] = depth_s
            for key, array in (
                ("swe_mean", swe_mean),
                ("swe_std", swe_std),
                ("depth_mean", depth_mean),
                ("depth_std", depth_std),
            ):
                output = np.full(array.shape, NODATA, dtype=np.float32)
                finite = np.isfinite(array)
                output[finite] = array[finite].astype(np.float32)
                handles[key].write(output, 1, window=window)
    finally:
        for handle in handles.values():
            handle.close()
        slope_ds.close()
        aspect_ds.close()
        ndsi_ds.close()
        for _day, dataset in neighbor_ds:
            dataset.close()
        for dataset in tif_ds.values():
            dataset.close()
    fraction = 0.0 if dem_cells == 0 else ndsi_cells / dem_cells
    if fraction < float(settings["min_valid_fraction"]) or ndsi_cells == 0:
        for path in paths.values():
            path.unlink(missing_ok=True)
        return {
            "status": "blocked_cloud",
            "reason": (
                f"WY{year} composite {day.isoformat()} has a valid NDSI fraction of {fraction:.3f} "
                f"on the DEM, below the cloud-free threshold {float(settings['min_valid_fraction']):.2f}. "
                "No cloudier day was substituted. No map was written."
            ),
            "valid_fraction": fraction,
            "representative_day": day.isoformat(),
        }
    for path in paths.values():
        # Touch the description without rewriting pixels.
        with rasterio.open(path, "r+") as handle:
            handle.set_band_description(1, f"Reconstructed thesis map. Not Mary's original code. {path.stem}")
    return {
        "status": "written",
        "valid_fraction": fraction,
        "ndsi_cells_filled_from_gaps_under_3_days": filled_cells,
        "outputs": {key: str(path) for key, path in paths.items()},
    }


def _grid_dswrf_sample(source: dict) -> np.ndarray:
    import rasterio

    from snowml.map_grid import _to_nan

    if source["kind"] == "csv":
        frame = pd.read_csv(source["path"], usecols=["DSWRF_inst"])
        return pd.to_numeric(frame["DSWRF_inst"], errors="coerce").to_numpy(dtype=float)
    with rasterio.open(source["paths"]["DSWRF_inst"]) as dataset:
        array = dataset.read(
            1,
            out_shape=(1, min(200, dataset.height), min(200, dataset.width)),
        )
        return _to_nan(array, dataset.nodata)


def _load_hrrr_fields(source: dict, day: date, reference, settings: dict):
    from snowml.map_grid import build_hrrr_interpolators, load_hrrr_points

    if source["kind"] == "csv":
        frame, kind = load_hrrr_points(source["path"], day)
        interpolators, conversions = build_hrrr_interpolators(
            frame,
            kind,
            reference,
            spacing_m=float(settings["hrrr_spacing_m"]),
        )
        return interpolators, None, conversions, str(source["path"])
    conversions = {}
    # TMP and SNOD flags from a coarse read of those tifs.
    import rasterio

    from snowml.map_grid import _to_nan

    for name, flag in (("TMP2m", "TMP2m_from_kelvin"), ("SNOD", "SNOD_from_millimetres")):
        with rasterio.open(source["paths"][name]) as dataset:
            array = _to_nan(
                dataset.read(1, out_shape=(1, min(200, dataset.height), min(200, dataset.width))),
                dataset.nodata,
            )
        if name == "TMP2m":
            _values, converted = as_celsius(array)
        else:
            _values, converted = snod_to_metres(array)
        conversions[flag] = converted
    return None, source["paths"], conversions, str(source["paths"]["TMP2m"].parent)


def produce_year(
    *,
    root: Path,
    cfg: dict,
    year: int,
    catalog: dict[date, Path],
    reference,
    profile,
    slope_path: Path,
    aspect_path: Path,
    grids_root: Path,
    training: pd.DataFrame,
    training_notes: dict,
    out_dir: Path,
    settings: dict,
    n_estimators: int,
    per_year: bool,
    peak: date,
) -> dict:
    from snowml.map_grid import MapGridError, find_hrrr_source, valid_fraction

    local = dates_in_water_year(list(catalog), year)
    candidates = []
    fraction_basis = {}
    try:
        for day in local:
            fraction, basis = valid_fraction(catalog[day], reference)
            candidates.append((day, fraction))
            fraction_basis[day.isoformat()] = basis
    except MapGridError as exc:
        return {"status": "failed", "reason": str(exc), "peak_swe_date": peak.isoformat()}
    chosen, fraction, delta, ranked = choose_representative_day(
        candidates,
        peak,
        min_valid_fraction=float(settings["min_valid_fraction"]),
    )
    ranked_public = [
        {"date": day.isoformat(), "valid_fraction": frac, "days_from_peak": gap, "basis": fraction_basis.get(day.isoformat())}
        for day, frac, gap in ranked[:12]
    ]
    if chosen is None:
        return {
            "status": "blocked_cloud",
            "reason": (
                f"WY{year} has {len(local)} NDSI composites and none reach the cloud-free valid fraction "
                f"{float(settings['min_valid_fraction']):.2f}. The closest candidates are listed in "
                "candidate_composites. No map was written."
            ),
            "peak_swe_date": peak.isoformat(),
            "candidate_composites": ranked_public,
            "available_composite_dates": [day.isoformat() for day in local],
        }
    try:
        source, searched = find_hrrr_source(grids_root, chosen)
    except MapGridError as exc:
        return {
            "status": "failed",
            "reason": str(exc),
            "representative_day": chosen.isoformat(),
            "peak_swe_date": peak.isoformat(),
        }
    if source is None:
        return {
            "status": "missing_inputs",
            "missing": [
                _missing_line("hrrr", searched)
                + f" Needed for the representative day {chosen.isoformat()}."
            ],
            "representative_day": chosen.isoformat(),
            "peak_swe_date": peak.isoformat(),
            "days_from_peak": delta,
            "valid_fraction": fraction,
            "available_composite_dates": [day.isoformat() for day in local],
        }
    try:
        dswrf_values = _grid_dswrf_sample(source)
        include_dswrf, dswrf_reason = _dswrf_decision(training, dswrf_values, settings)
        columns = feature_names(include_dswrf=include_dswrf)
        use = training if not per_year else training.loc[training["water_year"] == year]
        models = {}
        fit_rows = {}
        for target, _label in TARGETS:
            fitted, count = _fit_target(
                use,
                columns,
                target,
                cfg,
                n_estimators,
                int(settings["min_train_rows"]),
            )
            fit_rows[target] = count
            if fitted is None:
                return {
                    "status": "blocked_train",
                    "reason": (
                        f"WY{year} has {count} paired station-acquisition rows for {target} "
                        f"after requiring an NDSI value on the composite date (minimum {int(settings['min_train_rows'])}). "
                        "NDSI was not copied onto days without a composite. No map was written."
                    ),
                    "representative_day": chosen.isoformat(),
                    "peak_swe_date": peak.isoformat(),
                    "training_rows": fit_rows,
                    "training_mode": "per_water_year" if per_year else "pooled_station_acquisitions",
                }
            models[target] = fitted
        interpolators, tifs, conversions, hrrr_label = _load_hrrr_fields(source, chosen, reference, settings)
        neighbors = temporal_neighbors(chosen, list(catalog), max_gap_days=int(settings["gap_fill_max_days"]))
        neighbor_paths = [(neighbor, catalog[neighbor]) for neighbor in neighbors if neighbor in catalog]
        predicted = _predict_year(
            reference=reference,
            profile=profile,
            slope_path=slope_path,
            aspect_path=aspect_path,
            ndsi_path=catalog[chosen],
            neighbor_paths=neighbor_paths,
            day=chosen,
            hrrr_interpolators=interpolators,
            hrrr_tifs=tifs,
            conversions=conversions,
            models=models,
            columns=columns,
            out_dir=out_dir,
            year=year,
            settings=settings,
        )
    except MapGridError as exc:
        return {
            "status": "failed",
            "reason": str(exc),
            "representative_day": chosen.isoformat(),
            "peak_swe_date": peak.isoformat(),
        }
    predicted.update(
        {
            "peak_swe_date": peak.isoformat(),
            "days_from_peak": delta,
            "representative_day": predicted.get("representative_day", chosen.isoformat()),
            "valid_fraction": predicted.get("valid_fraction", fraction),
            "candidate_composites": ranked_public,
            "available_composite_dates": [day.isoformat() for day in local],
            "ndsi_file": str(catalog[chosen]),
            "hrrr_source": hrrr_label if predicted.get("status") == "written" else predicted.get("hrrr_source"),
            "dswrf": dswrf_reason,
            "features": columns,
            "training_mode": "per_water_year" if per_year else "pooled_station_acquisitions",
            "training_rows": fit_rows if predicted.get("status") == "written" else predicted.get("training_rows"),
            "training_notes": training_notes,
            "hrrr_unit_conversions": conversions if predicted.get("status") == "written" else None,
        }
    )
    if predicted.get("status") != "written":
        year_dir = out_dir / f"WY{year}"
        if year_dir.exists():
            for path in year_dir.glob("*"):
                if path.suffix in {".tif", ".json"}:
                    path.unlink()
    if predicted.get("status") == "written":
        sidecar = {
            "label": "reconstructed from the thesis text; Mary O'Flaherty's map code was not recovered",
            "improvements_over_the_thesis": list(IMPROVEMENTS),
            "assumptions": list(ASSUMPTIONS),
            "water_year": year,
            "representative_day": chosen.isoformat(),
            "peak_swe_date": peak.isoformat(),
            "days_from_peak": delta,
            "ndsi_file": str(catalog[chosen]),
            "ndsi_is_daily": False,
            "available_composite_dates": [day.isoformat() for day in local],
            "valid_fraction": predicted["valid_fraction"],
            "ensemble": "equal-weight mean of XGBoost, LightGBM, and CatBoost",
            "uncertainty": "sample standard deviation (ddof=1) of the three model predictions",
            "features": columns,
            "dswrf": dswrf_reason,
            "training_mode": predicted["training_mode"],
            "training_rows": fit_rows,
            "training_notes": training_notes,
            "targets": {"swe_ensemble_mean": "mm", "depth_ensemble_mean": "m"},
            "manuscript_station_scores_unchanged": True,
        }
        (out_dir / f"WY{year}" / "reconstruction.json").write_text(json.dumps(_json_ready(sidecar), indent=2) + "\n")
        predicted["outputs"]["reconstruction"] = str(out_dir / f"WY{year}" / "reconstruction.json")
    return predicted


def run_maps(
    root: Path,
    cfg: dict,
    grids_root: Path,
    *,
    years: list[int] | None = None,
    out_dir: Path | None = None,
    per_year: bool = False,
    min_valid_fraction: float | None = None,
    n_estimators: int | None = None,
) -> dict:
    """Build maps for the requested water years, or record why a year has no map."""
    settings = map_settings(cfg)
    if min_valid_fraction is not None:
        settings["min_valid_fraction"] = float(min_valid_fraction)
    settings["per_year"] = bool(per_year)
    grids_root = Path(grids_root)
    out_dir = Path(out_dir) if out_dir is not None else root / "outputs" / "maps"
    _guard_output_dir(root, out_dir)
    requested = [int(year) for year in (years if years is not None else settings["historical_years"])]
    known = load_known_archive_dates(root)
    found = locate_inputs(grids_root)
    shared = shared_missing(found)
    local_dates = sorted(found["catalog"])
    report = {
        "label": "reconstructed from the thesis text; Mary O'Flaherty's map code was not recovered",
        "improvements_over_the_thesis": list(IMPROVEMENTS),
        "assumptions": list(ASSUMPTIONS),
        "ndsi_known_archive": {
            "count": len(known),
            "first": known[0].isoformat() if known else None,
            "last": known[-1].isoformat() if known else None,
            "source": "config/ndsi_composite_dates.txt",
        },
        "local_composite_dates": [day.isoformat() for day in local_dates],
        "years": {},
    }
    classified = {
        year: classify_year(
            year,
            local_dates=local_dates,
            known_dates=known,
            shared=shared,
            settings=settings,
        )
        for year in requested
    }
    runnable = [year for year, info in classified.items() if info["status"] == "runnable"]
    if not runnable:
        report["years"] = {str(year): info for year, info in classified.items()}
        write_status(out_dir, report)
        return report

    from snowml.manifest import verify_manifest
    from snowml.map_grid import MapGridError, open_reference

    verify_manifest(root)
    work = out_dir / "_work"
    try:
        _dem_path, reference, profile = open_reference(found["dem"], work)
    except MapGridError as exc:
        for year, info in classified.items():
            if info["status"] == "runnable":
                info = {"status": "failed", "reason": str(exc)}
            report["years"][str(year)] = info
        write_status(out_dir, report)
        return report
    try:
        catalog = found["catalog"]
        historical = {int(year) for year in settings["historical_years"]}
        train_catalog = {
            day: path
            for day, path in catalog.items()
            if water_year_of(day) in historical and water_year_of(day) not in set(settings["projection_years"])
        }
        if per_year:
            # Each year samples only its own composites. Build the union once and subset later.
            pass
        training, training_notes = build_training_table(root, cfg, train_catalog)
        trees = int(cfg["models"]["n_estimators"] if n_estimators is None else n_estimators)
        stations = _eight_stations(load_stations(root))
        snotel = load_snotel(root, load_stations(root), cfg)
        for year, info in classified.items():
            if info["status"] != "runnable":
                report["years"][str(year)] = info
                continue
            try:
                peak = peak_swe_date(snotel, stations, year)
                produced = produce_year(
                    root=root,
                    cfg=cfg,
                    year=year,
                    catalog=catalog,
                    reference=reference,
                    profile=profile,
                    slope_path=found["slope"],
                    aspect_path=found["aspect"],
                    grids_root=grids_root,
                    training=training,
                    training_notes=training_notes,
                    out_dir=out_dir,
                    settings=settings,
                    n_estimators=trees,
                    per_year=per_year,
                    peak=peak,
                )
            except Exception as exc:  # a year fails on its own; other years still report
                produced = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
            report["years"][str(year)] = produced
    finally:
        reference.close()
    write_status(out_dir, report)
    return report
