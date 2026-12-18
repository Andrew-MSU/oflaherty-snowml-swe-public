"""Fit the ensemble under each validation scheme and write metric tables.

The ensemble prediction on a day is the unweighted mean of XGBoost, LightGBM,
and CatBoost. Inter-model uncertainty is the sample standard deviation of those
three predictions. Annual peaks are the maximum daily value inside a water year
at a station. The predicted peak and the observed peak do not have to fall on
the same day.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from snowml.config import feature_columns, load_stations, scheme_names, station_ids_for
from snowml.metrics import RAW_COLUMN, SNOW_THRESHOLD, TARGET_UNITS, interval_coverage, regression_metrics
from snowml.models import MODEL_LABELS, MODEL_ORDER, make_regressor
from snowml.splits import SCHEME_META, assert_no_leakage, make_folds


def cross_validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    scheme: str,
    *,
    seed: int,
    n_estimators: int,
    n_jobs: int,
    model_cfg: dict,
    test_year: int = 2024,
    n_splits: int = 5,
) -> dict:
    frame = df.reset_index(drop=True)
    x = frame[feature_cols].to_numpy(dtype=np.float64)
    y = frame[target_col].to_numpy(dtype=np.float64)
    stations = frame["station"].to_numpy()
    years = frame["water_year"].to_numpy()
    folds = make_folds(
        scheme,
        stations,
        years,
        seed=seed,
        n_splits=n_splits,
        test_year=test_year,
    )
    preds = {name: np.full(len(frame), np.nan) for name in MODEL_ORDER}
    for fold in folds:
        assert_no_leakage(fold, stations, years, scheme)
        for name in MODEL_ORDER:
            model = make_regressor(
                name,
                model_cfg,
                seed=seed,
                n_jobs=n_jobs,
                n_estimators=n_estimators,
            )
            model.fit(x[fold.train_idx], y[fold.train_idx])
            hat = np.asarray(model.predict(x[fold.test_idx]), dtype=np.float64).reshape(-1)
            preds[name][fold.test_idx] = hat
    stack = np.vstack([preds[name] for name in MODEL_ORDER])
    ok = np.all(np.isfinite(stack), axis=0)
    ensemble = np.full(len(frame), np.nan)
    spread = np.full(len(frame), np.nan)
    if np.any(ok):
        ensemble[ok] = stack[:, ok].mean(axis=0)
        spread[ok] = stack[:, ok].std(axis=0, ddof=1)
    return {
        "frame": frame,
        "y_true": y,
        "preds": preds,
        "ensemble": ensemble,
        "sd": spread,
        "ok": ok,
    }


def _metric_row(meta: dict, model: str, scores: dict, extra: dict | None = None) -> dict:
    row = {
        **meta,
        "model": MODEL_LABELS[model],
        **scores,
        "mean_prediction_sd": np.nan,
        "coverage_within_1sd": np.nan,
        "member_rmse_sd": np.nan,
        "frac_negative_pred": np.nan,
    }
    if extra:
        row.update(extra)
    return row


def _score_block(y, pred, spread, model_key: str) -> dict:
    scores = regression_metrics(y, pred)
    extra = {
        "frac_negative_pred": float(np.mean(np.asarray(pred) < 0)) if len(pred) else np.nan,
    }
    if model_key == "ensemble":
        extra["mean_prediction_sd"] = float(np.nanmean(spread)) if len(spread) else np.nan
        extra["coverage_within_1sd"] = interval_coverage(y, pred, spread)
    return scores, extra


def _peaks(frame: pd.DataFrame, y, preds, ensemble, raw) -> pd.DataFrame:
    mask = np.isfinite(ensemble)
    peak = pd.DataFrame(
        {
            "station": frame.loc[mask, "station"].to_numpy(),
            "water_year": frame.loc[mask, "water_year"].to_numpy(),
            "y_true": y[mask],
            "y_ensemble": ensemble[mask],
            "y_xgboost": preds["xgboost"][mask],
            "y_lightgbm": preds["lightgbm"][mask],
            "y_catboost": preds["catboost"][mask],
            "y_raw_hrrr": raw[mask],
        }
    )
    grouped = peak.groupby(["station", "water_year"], as_index=False).agg(
        n_days=("y_true", "size"),
        y_true=("y_true", "max"),
        y_ensemble=("y_ensemble", "max"),
        y_xgboost=("y_xgboost", "max"),
        y_lightgbm=("y_lightgbm", "max"),
        y_catboost=("y_catboost", "max"),
        y_raw_hrrr=("y_raw_hrrr", "max"),
    )
    members = grouped[["y_xgboost", "y_lightgbm", "y_catboost"]]
    grouped["y_peak_sd"] = members.std(axis=1, ddof=1)
    return grouped


def run_evaluation(
    root: Path,
    cfg: dict,
    table: pd.DataFrame,
    *,
    n_estimators: int | None = None,
) -> dict:
    stations = load_stations(root)
    seed = int(cfg["seed"])
    n_estimators = int(cfg["models"]["n_estimators"] if n_estimators is None else n_estimators)
    n_jobs = int(cfg["models"]["n_jobs"])
    n_splits = int(cfg["validation"]["random_folds"])
    test_year = int(cfg["temporal_holdout"]["test_year"])
    schemes = scheme_names(cfg)
    feature_sets = ("with_hrrr_snow", "without_hrrr_snow")

    daily_rows: list[dict] = []
    peak_rows: list[dict] = []
    by_station: list[dict] = []
    by_year: list[dict] = []
    peak_frames: list[pd.DataFrame] = []
    oof_frames: list[pd.DataFrame] = []
    run_counts = []

    for station_set in cfg["station_sets"]:
        ids = station_ids_for(stations, station_set)
        subset = table.loc[table["station"].isin(ids)].copy()
        for target in ("swe_mm", "depth_m"):
            all_cols = feature_columns("with_hrrr_snow", cfg)
            model_df = subset.dropna(subset=all_cols + [target]).reset_index(drop=True)
            raw = model_df[RAW_COLUMN[target]].to_numpy(dtype=float)
            run_counts.append(
                {
                    "station_set": station_set["id"],
                    "target": target,
                    "n_rows": int(len(model_df)),
                    "n_stations": int(model_df["station"].nunique()),
                    "frac_dswrf_zero": float((model_df["DSWRF_inst"] == 0).mean()) if len(model_df) else np.nan,
                }
            )
            for feature_set in feature_sets:
                cols = feature_columns(feature_set, cfg)
                for scheme in schemes:
                    t0 = time.perf_counter()
                    fitted = cross_validate(
                        model_df,
                        cols,
                        target,
                        scheme,
                        seed=seed,
                        n_estimators=n_estimators,
                        n_jobs=n_jobs,
                        model_cfg=cfg["models"],
                        test_year=test_year,
                        n_splits=n_splits,
                    )
                    elapsed = time.perf_counter() - t0
                    y = fitted["y_true"]
                    ok = fitted["ok"]
                    meta_base = {
                        "target": target,
                        "target_units": TARGET_UNITS[target],
                        "station_set": station_set["id"],
                        "n_stations": int(model_df["station"].nunique()),
                        "feature_set": feature_set,
                        "scheme": scheme,
                        "scheme_label": SCHEME_META[scheme]["label"],
                        "validation_class": SCHEME_META[scheme]["validation_class"],
                        "prospective": SCHEME_META[scheme]["prospective"],
                    }
                    member_rmses = []
                    for name in MODEL_ORDER:
                        scores = regression_metrics(y[ok], fitted["preds"][name][ok])
                        member_rmses.append(scores["RMSE"])
                        extra = {"frac_negative_pred": float(np.mean(fitted["preds"][name][ok] < 0))}
                        daily_rows.append(_metric_row({**meta_base, "row_subset": "all_days"}, name, scores, extra))
                        snow = ok & (y > SNOW_THRESHOLD[target])
                        snow_scores = regression_metrics(y[snow], fitted["preds"][name][snow])
                        daily_rows.append(
                            _metric_row({**meta_base, "row_subset": "snow_covered"}, name, snow_scores)
                        )
                    ens_scores, ens_extra = _score_block(y[ok], fitted["ensemble"][ok], fitted["sd"][ok], "ensemble")
                    ens_extra["member_rmse_sd"] = float(np.std(member_rmses, ddof=1))
                    daily_rows.append(_metric_row({**meta_base, "row_subset": "all_days"}, "ensemble", ens_scores, ens_extra))
                    snow = ok & (y > SNOW_THRESHOLD[target])
                    snow_scores, snow_extra = _score_block(
                        y[snow], fitted["ensemble"][snow], fitted["sd"][snow], "ensemble"
                    )
                    snow_member = [
                        regression_metrics(y[snow], fitted["preds"][name][snow])["RMSE"] for name in MODEL_ORDER
                    ]
                    snow_extra["member_rmse_sd"] = float(np.std(snow_member, ddof=1))
                    daily_rows.append(
                        _metric_row({**meta_base, "row_subset": "snow_covered"}, "ensemble", snow_scores, snow_extra)
                    )

                    if feature_set == "with_hrrr_snow":
                        raw_meta = {**meta_base, "feature_set": "raw_hrrr", "row_subset": "all_days"}
                        raw_scores = regression_metrics(y[ok], raw[ok])
                        daily_rows.append(_metric_row(raw_meta, "raw_hrrr", raw_scores))
                        raw_snow = regression_metrics(y[snow], raw[snow])
                        daily_rows.append(
                            _metric_row({**raw_meta, "row_subset": "snow_covered"}, "raw_hrrr", raw_snow)
                        )

                    peaks = _peaks(fitted["frame"], y, fitted["preds"], fitted["ensemble"], raw)
                    peaks.insert(0, "target", target)
                    peaks.insert(1, "station_set", station_set["id"])
                    peaks.insert(2, "feature_set", feature_set)
                    peaks.insert(3, "scheme", scheme)
                    peak_frames.append(peaks)
                    _append_peak_metrics(peak_rows, by_year, peaks, meta_base, raw=(feature_set == "with_hrrr_snow"))
                    _append_group_metrics(
                        by_station,
                        fitted["frame"],
                        y,
                        fitted["preds"],
                        fitted["ensemble"],
                        raw,
                        ok,
                        meta_base,
                        group_col="station",
                        include_raw=(feature_set == "with_hrrr_snow"),
                    )
                    _append_group_metrics(
                        by_year,
                        fitted["frame"],
                        y,
                        fitted["preds"],
                        fitted["ensemble"],
                        raw,
                        ok,
                        {**meta_base, "scale": "daily"},
                        group_col="water_year",
                        include_raw=(feature_set == "with_hrrr_snow"),
                    )

                    oof = fitted["frame"].loc[ok, ["station", "date", "water_year"]].copy()
                    oof["target"] = target
                    oof["station_set"] = station_set["id"]
                    oof["feature_set"] = feature_set
                    oof["scheme"] = scheme
                    oof["y_true"] = y[ok]
                    oof["y_ensemble"] = fitted["ensemble"][ok]
                    oof["y_sd"] = fitted["sd"][ok]
                    oof["y_raw_hrrr"] = raw[ok]
                    oof_frames.append(oof)
                    ens = ens_scores
                    print(
                        f"{station_set['id']:5} {feature_set:18} {target:8} {scheme:18} "
                        f"RMSE {ens['RMSE']:.3f} R2 {ens['R2']:.3f} n {ens['n']}  ({elapsed:.1f}s)",
                        flush=True,
                    )

    tables = root / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pred_dir = root / "outputs" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    daily = pd.DataFrame(daily_rows)
    peak = pd.DataFrame(peak_rows)
    station_metrics = pd.DataFrame(by_station)
    year_metrics = pd.DataFrame(by_year)
    peaks_out = pd.concat(peak_frames, ignore_index=True)
    oof_out = pd.concat(oof_frames, ignore_index=True)
    daily.to_csv(tables / "metrics_daily.csv", index=False)
    peak.to_csv(tables / "metrics_peak.csv", index=False)
    station_metrics.to_csv(tables / "metrics_by_station.csv", index=False)
    year_metrics.to_csv(tables / "metrics_by_water_year.csv", index=False)
    peaks_out.to_csv(tables / "annual_peaks.csv", index=False)
    oof_path = pred_dir / "oof_predictions.csv.gz"
    oof_out.to_csv(oof_path, index=False, compression="gzip")

    metadata = _metadata(cfg, n_estimators, run_counts, table)
    (tables / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {
        "daily": daily,
        "peak": peak,
        "by_station": station_metrics,
        "by_year": year_metrics,
        "peaks": peaks_out,
        "metadata": metadata,
    }


def _append_peak_metrics(peak_rows, by_year, peaks, meta_base, *, raw: bool) -> None:
    mapping = {
        "xgboost": "y_xgboost",
        "lightgbm": "y_lightgbm",
        "catboost": "y_catboost",
        "ensemble": "y_ensemble",
    }
    member_rmses = []
    for name, col in mapping.items():
        scores = regression_metrics(peaks["y_true"], peaks[col])
        if name != "ensemble":
            member_rmses.append(scores["RMSE"])
        extra = {}
        if name == "ensemble":
            extra = {
                "mean_prediction_sd": float(peaks["y_peak_sd"].mean()),
                "member_rmse_sd": float(np.std(member_rmses, ddof=1)),
                "frac_negative_pred": float(np.mean(peaks[col] < 0)),
            }
        peak_rows.append(_metric_row({**meta_base, "row_subset": "annual_peak"}, name, scores, extra))
        for year, group in peaks.groupby("water_year"):
            year_scores = regression_metrics(group["y_true"], group[col])
            by_year.append(
                {
                    **meta_base,
                    "scale": "annual_peak",
                    "water_year": int(year),
                    "model": MODEL_LABELS[name],
                    **year_scores,
                }
            )
    if raw:
        raw_scores = regression_metrics(peaks["y_true"], peaks["y_raw_hrrr"])
        raw_meta = {**meta_base, "feature_set": "raw_hrrr", "row_subset": "annual_peak"}
        peak_rows.append(_metric_row(raw_meta, "raw_hrrr", raw_scores))
        for year, group in peaks.groupby("water_year"):
            by_year.append(
                {
                    **raw_meta,
                    "scale": "annual_peak",
                    "water_year": int(year),
                    "model": MODEL_LABELS["raw_hrrr"],
                    **regression_metrics(group["y_true"], group["y_raw_hrrr"]),
                }
            )


def _append_group_metrics(rows, frame, y, preds, ensemble, raw, ok, meta, *, group_col, include_raw) -> None:
    grouped = pd.DataFrame(
        {
            group_col: frame.loc[ok, group_col].to_numpy(),
            "y": y[ok],
            "ensemble": ensemble[ok],
            "raw": raw[ok],
            **{name: preds[name][ok] for name in MODEL_ORDER},
        }
    )
    for key, group in grouped.groupby(group_col):
        label = int(key) if group_col == "water_year" else str(key)
        for name in list(MODEL_ORDER) + ["ensemble"]:
            pred = group["ensemble"] if name == "ensemble" else group[name]
            scores = regression_metrics(group["y"], pred)
            row = {**meta, "model": MODEL_LABELS[name], group_col: label, **scores}
            rows.append(row)
        if include_raw:
            scores = regression_metrics(group["y"], group["raw"])
            rows.append(
                {
                    **meta,
                    "feature_set": "raw_hrrr",
                    "model": MODEL_LABELS["raw_hrrr"],
                    group_col: label,
                    **scores,
                }
            )


def _metadata(cfg: dict, n_estimators: int, run_counts: list[dict], table: pd.DataFrame) -> dict:
    import platform
    from importlib.metadata import PackageNotFoundError, version

    packages = {}
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "catboost", "matplotlib"]:
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            packages[pkg] = "missing"
    return {
        "seed": int(cfg["seed"]),
        "n_estimators": n_estimators,
        "n_jobs": int(cfg["models"]["n_jobs"]),
        "python": platform.python_version(),
        "packages": packages,
        "feature_sets": {
            "with_hrrr_snow": feature_columns("with_hrrr_snow", cfg),
            "without_hrrr_snow": feature_columns("without_hrrr_snow", cfg),
        },
        "excluded_features": cfg["features"].get("excluded", []),
        "hrrr_qc": cfg["hrrr_qc"],
        "counts": run_counts,
        "n_feature_rows": int(len(table)),
        "decision": (
            "Manuscript metrics come from this seeded pipeline. "
            "The 28.24 mm / R² 0.979 figure was not reproduced and is not reported as validation."
        ),
    }
