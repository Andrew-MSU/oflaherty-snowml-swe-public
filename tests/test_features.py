"""Feature lists, the station table, and the real station-day join."""

from pathlib import Path

import numpy as np
import pandas as pd

from snowml.config import feature_columns, load_config, load_stations
from snowml.data.download_hrrr import plan_hrrr_days
from snowml.features import build_feature_table

ROOT = Path(__file__).resolve().parents[1]


def test_feature_sets_keep_hrrr_snow_out_of_the_meteorology_model():
    _, cfg = load_config(ROOT)
    with_snow = feature_columns("with_hrrr_snow", cfg)
    without = feature_columns("without_hrrr_snow", cfg)
    assert "WEASD" in with_snow and "SNOD" in with_snow
    assert "WEASD" not in without and "SNOD" not in without
    assert "DSWRF_inst" not in with_snow and "DSWRF_inst" not in without
    assert set(without) == set(with_snow) - {"WEASD", "SNOD"}
    for name in ("TMP2m", "elev_m", "sin_doy", "cos_doy", "lat", "lon", "aspect_sin"):
        assert name in without


def test_station_table_is_the_absaroka_network():
    stations = load_stations(ROOT)
    assert len(stations) == 9
    assert set(stations.loc[~stations["in_eight"], "station_id"]) == {"cole_creek"}
    box = stations.loc[stations["station_id"] == "box_canyon"].iloc[0]
    assert box.triplet == "363:MT:SNTL"
    assert box.elev_m == np.float64(2048.256) or box.elev_m == 2048.256
    assert box.lon > -111


def test_hrrr_plan_covers_the_five_water_years():
    _, cfg = load_config(ROOT)
    plan = plan_hrrr_days(cfg)
    assert len(plan) == 1827
    assert int(plan[0].hour) == 7
    assert plan[0] == pd.Timestamp("2019-10-01 07:00")
    assert plan[-1] == pd.Timestamp("2024-09-30 07:00")


def test_real_feature_table_converts_inches_and_drops_the_snod_glitch():
    root, cfg = load_config(ROOT)
    table, excluded = build_feature_table(root, cfg)
    assert set(table["water_year"].unique()) <= {2020, 2021, 2022, 2023, 2024}
    assert "box_canyon" in set(table["station"])
    ratio = (table["swe_mm"] / table["swe_in"]).replace([np.inf], np.nan).dropna()
    ratio = ratio.loc[table.loc[ratio.index, "swe_in"] > 0]
    assert np.allclose(ratio, 25.4)
    depth_ratio = (table["depth_m"] / table["depth_in"]).replace([np.inf], np.nan).dropna()
    depth_ratio = depth_ratio.loc[table.loc[depth_ratio.index, "depth_in"] > 0]
    assert np.allclose(depth_ratio, 0.0254)
    glitch = (table["SNOD"] >= 2) & (table["WEASD"] <= 20)
    assert int(glitch.sum()) == 0
    assert len(excluded) == 8
    assert table["sin_doy"].between(-1, 1).all()
    assert len(table) > 15000
