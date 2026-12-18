"""Unit conversions and the archived SNOTEL files."""

from pathlib import Path

import pandas as pd
import pytest

from snowml.units import (
    DEPTH_INCHES_TO_M,
    SWE_INCHES_TO_MM,
    assert_archived_snotel_is_inches,
    assert_hrrr_snow_units,
    depth_inches_to_m,
    feet_to_m,
    flag_implausible_hrrr_snod,
    swe_inches_to_mm,
)

ROOT = Path(__file__).resolve().parents[1]


def test_conversion_factors():
    assert swe_inches_to_mm(1) == pytest.approx(25.4)
    assert swe_inches_to_mm(10) == pytest.approx(254.0)
    assert depth_inches_to_m(1) == pytest.approx(0.0254)
    assert depth_inches_to_m(10) == pytest.approx(0.254)
    assert feet_to_m(6720) == pytest.approx(2048.256)
    assert SWE_INCHES_TO_MM == 25.4
    assert DEPTH_INCHES_TO_M == 0.0254


def test_conversion_is_not_an_identity():
    assert swe_inches_to_mm(5.8) != pytest.approx(5.8)
    assert depth_inches_to_m(22) != pytest.approx(22)


def test_archived_snotel_columns_are_inches():
    folder = ROOT / "data" / "raw" / "snotel"
    files = sorted(folder.glob("*.csv"))
    assert len(files) == 9
    for path in files:
        raw = pd.read_csv(path)
        assert_archived_snotel_is_inches(raw["WTEQ"], raw["SNWD"], station=path.name)
        swe = pd.to_numeric(raw["WTEQ"])
        depth = pd.to_numeric(raw["SNWD"])
        assert swe_inches_to_mm(swe.max()) == pytest.approx(swe.max() * 25.4)
        assert depth_inches_to_m(depth.max()) == pytest.approx(depth.max() * 0.0254)
        assert swe_inches_to_mm(swe.max()) > 200
        assert depth_inches_to_m(depth.max()) < 10


def test_archived_values_match_awdb_inch_readings():
    # Live AWDB on 2026-12-11, storedUnitCode "in".
    box = pd.read_csv(ROOT / "data" / "raw" / "snotel" / "box_canyon_hourly_midnight_2003_2024.csv")
    row = box.loc[box["DateTime"].astype(str).str.startswith("2024-01-15")].iloc[0]
    assert row.WTEQ == pytest.approx(2.2)
    assert row.SNWD == pytest.approx(10.0)
    assert swe_inches_to_mm(row.WTEQ) == pytest.approx(55.88)
    assert depth_inches_to_m(row.SNWD) == pytest.approx(0.254)

    white = pd.read_csv(ROOT / "data" / "raw" / "snotel" / "white_mill_hourly_midnight_2003_2024.csv")
    wrow = white.loc[white["DateTime"].astype(str).str.startswith("2024-01-01")].iloc[0]
    assert wrow.WTEQ == pytest.approx(5.8)
    assert swe_inches_to_mm(wrow.WTEQ) == pytest.approx(147.32)


def test_inch_gate_rejects_millimetres():
    with pytest.raises(ValueError):
        assert_archived_snotel_is_inches([0, 1500], [0, 100], station="fake")


def test_hrrr_unit_gate():
    assert_hrrr_snow_units([0, 220], [0, 1.6])
    with pytest.raises(ValueError):
        assert_hrrr_snow_units([0, 12], [0, 1.6])


def test_implausible_snod_rule_flags_the_november_glitch_pattern():
    flagged = flag_implausible_hrrr_snod([11.8, 1.61, 0.2], [0.5, 211.0, 30.0])
    assert flagged.tolist() == [True, False, False]
