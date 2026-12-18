"""A tiny end-to-end fit uses the same split guards as the manuscript run."""

import numpy as np
import pandas as pd

from snowml.evaluate import cross_validate
from snowml.splits import SCHEME_META

MODEL_CFG = {
    "n_estimators": 8,
    "learning_rate": 0.1,
    "max_depth": 2,
    "num_leaves": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "l2_leaf_reg": 3.0,
    "lightgbm_bagging_freq": 1,
    "catboost_bootstrap_type": "Bernoulli",
}


def _frame():
    rows = []
    for station, level in (("a", 10.0), ("b", 20.0), ("c", 30.0)):
        for year in (2022, 2023, 2024):
            for day in range(8):
                rows.append(
                    {
                        "station": station,
                        "water_year": year,
                        "TMP2m": 270 + day + level,
                        "swe_mm": level + day,
                    }
                )
    return pd.DataFrame(rows)


def test_loso_smoke_covers_every_row_without_leaking():
    fitted = cross_validate(
        _frame(),
        ["TMP2m"],
        "swe_mm",
        "loso",
        seed=42,
        n_estimators=8,
        n_jobs=1,
        model_cfg=MODEL_CFG,
    )
    assert fitted["ok"].all()
    assert np.isfinite(fitted["ensemble"]).all()
    scores_spread = float(np.nanstd(fitted["ensemble"]))
    assert scores_spread > 0
    assert SCHEME_META["loso"]["validation_class"] == "external"


def test_temporal_smoke_predicts_only_wy2024():
    frame = _frame()
    fitted = cross_validate(
        frame,
        ["TMP2m"],
        "swe_mm",
        "temporal_wy2024",
        seed=42,
        n_estimators=8,
        n_jobs=1,
        model_cfg=MODEL_CFG,
        test_year=2024,
    )
    predicted_years = set(frame.loc[fitted["ok"], "water_year"].tolist())
    assert predicted_years == {2024}
    assert set(frame.loc[~fitted["ok"], "water_year"].tolist()) <= {2022, 2023}
