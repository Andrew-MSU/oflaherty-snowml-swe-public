"""Date rules for the reconstructed maps. These tests do not read the 21 GB NDSI archive."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snowml.map_dates import (
    as_celsius,
    choose_representative_day,
    dates_in_water_year,
    dswrf_is_uninformative,
    feature_names,
    fill_temporal_gaps,
    load_known_archive_dates,
    lower_median_date,
    snod_to_metres,
    successive_gaps,
    temporal_neighbors,
    water_year_of,
)
from snowml.map_grid import MapGridError, load_hrrr_points
from snowml.predict_raster import classify_year, map_settings


def test_known_archive_is_five_day_steps_with_gaps_and_stops_before_wy2024():
    days = load_known_archive_dates(Path(__file__).resolve().parents[1])
    assert days[0] == date(2019, 10, 1)
    assert days[-1] == date(2023, 8, 16)
    assert len(days) == 178
    gaps = successive_gaps(days)
    assert min(gaps) == 5
    assert all(gap >= 5 for gap in gaps)
    assert max(gaps) > 5
    assert dates_in_water_year(days, 2024) == []
    assert len(dates_in_water_year(days, 2020)) == 49
    assert len(dates_in_water_year(days, 2023)) == 34
    # The thesis fill is gaps shorter than three days. None of these steps qualify.
    assert temporal_neighbors(days[10], days, max_gap_days=3) == []


def test_representative_day_is_an_archived_composite_not_a_manufactured_daily_date():
    days = load_known_archive_dates(Path(__file__).resolve().parents[1])
    peak = date(2021, 4, 24)
    candidates = [(day, 0.9) for day in dates_in_water_year(days, 2021)]
    chosen, _fraction, delta, _ranked = choose_representative_day(candidates, peak, min_valid_fraction=0.5)
    assert chosen in days
    assert chosen != peak
    assert chosen == date(2021, 4, 21)
    assert delta == 3


def test_closer_cloudy_composite_is_not_substituted():
    peak = date(2021, 4, 24)
    candidates = [
        (date(2021, 4, 21), 0.10),
        (date(2021, 4, 16), 0.80),
        (date(2021, 5, 1), 0.20),
    ]
    chosen, fraction, delta, ranked = choose_representative_day(candidates, peak, min_valid_fraction=0.5)
    assert chosen == date(2021, 4, 16)
    assert fraction == 0.80
    assert delta == 8
    assert ranked[0][0] == date(2021, 4, 21)
    none, _, _, _ = choose_representative_day(candidates, peak, min_valid_fraction=0.95)
    assert none is None


def test_three_day_gap_is_not_filled_and_a_shorter_gap_is():
    target_day = date(2021, 4, 21)
    target = np.array([np.nan, 0.2])
    far = [(date(2021, 4, 16), np.array([0.8, 0.8]))]
    filled, changed = fill_temporal_gaps(target_day, target, far, max_gap_days=3)
    assert changed == 0
    assert np.isnan(filled[0])
    near = [(date(2021, 4, 19), np.array([0.4, 0.4])), (date(2021, 4, 23), np.array([0.8, 0.8]))]
    filled, changed = fill_temporal_gaps(target_day, target, near, max_gap_days=3)
    assert changed == 1
    # 19 April -> 23 April, target is 21 April, so halfway between 0.4 and 0.8.
    assert filled[0] == pytest.approx(0.6)
    assert filled[1] == pytest.approx(0.2)


def test_lower_median_peak_date_matches_the_eight_station_rule():
    peaks = [
        date(2021, 3, 26),
        date(2021, 3, 28),
        date(2021, 4, 1),
        date(2021, 4, 24),
        date(2021, 4, 26),
        date(2021, 4, 27),
        date(2021, 4, 27),
        date(2021, 4, 30),
    ]
    assert lower_median_date(peaks) == date(2021, 4, 24)
    assert water_year_of(date(2023, 8, 16)) == 2023
    assert water_year_of(date(2023, 10, 1)) == 2024


def test_midnight_dswrf_is_uninformative_and_daytime_values_are_kept():
    assert dswrf_is_uninformative([0.0, 0.0, 2.0])
    assert not dswrf_is_uninformative([0.0, 180.0, 40.0])
    celsius, converted = as_celsius([273.15, 263.15])
    assert converted
    assert celsius[0] == pytest.approx(0.0)
    stayed, converted = as_celsius([-5.0, 1.0])
    assert not converted
    assert stayed[0] == pytest.approx(-5.0)
    metres, converted = snod_to_metres([400.0, 800.0, 100.0])
    assert converted
    assert metres[0] == pytest.approx(0.4)
    stayed, converted = snod_to_metres([0.2, 1.5, 0.4])
    assert not converted


def test_feature_list_puts_optional_radiation_after_humidity():
    without = feature_names(include_dswrf=False)
    with_radiation = feature_names(include_dswrf=True)
    assert "DSWRF_inst" not in without
    assert with_radiation[with_radiation.index("RH2m") + 1] == "DSWRF_inst"
    assert without[:4] == ["NDSI", "TMP2m", "TAVG", "RH2m"]
    assert "WEASD" in without and "SNOD" in without and "aspect_sin" in without


def test_wy2024_is_blocked_and_wy2025_does_not_invent_prism():
    root = Path(__file__).resolve().parents[1]
    known = load_known_archive_dates(root)
    settings = map_settings({"maps": {"projection_years": [2025, 2026, 2027, 2028, 2029]}})
    blocked = classify_year(2024, local_dates=[], known_dates=known, shared=["Missing DEM."], settings=settings)
    assert blocked["status"] == "blocked_archive"
    assert "No map was written" in blocked["reason"]
    assert blocked["shared_inputs_missing"] == ["Missing DEM."]
    prism = classify_year(2025, local_dates=[], known_dates=known, shared=[], settings=settings)
    assert prism["status"] == "blocked_prism"
    assert "PRISM" in prism["reason"]
    missing = classify_year(2021, local_dates=[], known_dates=known, shared=["Missing DEM."], settings=settings)
    assert missing["status"] == "missing_inputs"
    assert any("NDSI" in item for item in missing["missing"])


def test_station_extract_sized_hrrr_table_is_rejected(tmp_path):
    frame = pd.DataFrame(
        {
            "lat": np.linspace(45.0, 45.2, 9),
            "lon": np.linspace(-110.2, -110.0, 9),
            "TMP2m": np.full(9, 270.0),
            "TAVG": np.full(9, -3.0),
            "RH2m": np.full(9, 60.0),
            "WSPD10": np.full(9, 2.0),
            "WEASD": np.full(9, 80.0),
            "SNOD": np.full(9, 0.3),
            "DSWRF_inst": np.zeros(9),
        }
    )
    path = tmp_path / "tiny.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(MapGridError, match="station sample"):
        load_hrrr_points(path, date(2021, 4, 21))
