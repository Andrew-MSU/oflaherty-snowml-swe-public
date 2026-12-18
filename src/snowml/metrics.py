"""Regression scores used in every reported table.

Bias is prediction minus observation. Positive bias is an overprediction.
R² is undefined when the observations have zero variance.
"""

from __future__ import annotations

import numpy as np

TARGET_UNITS = {"swe_mm": "mm", "depth_m": "m"}
RAW_COLUMN = {"swe_mm": "WEASD", "depth_m": "SNOD"}
# Days at or below this observed value are the snow-free tail.
SNOW_THRESHOLD = {"swe_mm": 1.0, "depth_m": 0.01}


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[ok]
    y_pred = y_pred[ok]
    n = int(y_true.size)
    empty = {
        "RMSE": np.nan,
        "MAE": np.nan,
        "R2": np.nan,
        "bias_pred_minus_obs": np.nan,
        "n": 0,
    }
    if n == 0:
        return empty
    err = y_pred - y_true
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = np.nan if ss_tot == 0.0 else float(1.0 - np.sum(err**2) / ss_tot)
    return {
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "R2": r2,
        "bias_pred_minus_obs": float(np.mean(err)),
        "n": n,
    }


def interval_coverage(y_true, y_pred, spread) -> float:
    """Fraction of rows with |error| <= the supplied spread (inter-model SD)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    spread = np.asarray(spread, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(spread)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(np.abs(y_true[ok] - y_pred[ok]) <= spread[ok]))
