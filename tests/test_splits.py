"""Hold-out splits do not share the held-out station or year."""

import numpy as np
import pytest

from snowml.splits import assert_no_leakage, make_folds


def _panel():
    stations = np.array(["a", "b", "c"] * 20)
    years = np.array(([2020] * 10 + [2021] * 10 + [2022] * 10 + [2023] * 10 + [2024] * 10 + [2025] * 10))
    # 3 stations * 20 = 60, years length must match. Rebuild explicitly.
    stations = np.repeat(["a", "b", "c"], 12)
    years = np.tile(np.array([2020, 2021, 2022, 2023, 2024, 2025]), 6)
    assert len(stations) == len(years)
    return stations, years


def test_loso_has_no_station_leakage():
    stations, years = _panel()
    folds = make_folds("loso", stations, years, seed=42)
    assert len(folds) == 3
    seen = []
    for fold in folds:
        assert_no_leakage(fold, stations, years, "loso")
        held = set(stations[fold.test_idx])
        assert held.isdisjoint(set(stations[fold.train_idx]))
        seen.extend(held)
        assert np.intersect1d(fold.train_idx, fold.test_idx).size == 0
    assert set(seen) == {"a", "b", "c"}


def test_loyo_has_no_year_leakage():
    stations, years = _panel()
    folds = make_folds("loyo", stations, years, seed=42)
    held_years = []
    for fold in folds:
        assert_no_leakage(fold, stations, years, "loyo")
        test_years = set(years[fold.test_idx].tolist())
        train_years = set(years[fold.train_idx].tolist())
        assert len(test_years) == 1
        assert test_years.isdisjoint(train_years)
        held_years.extend(test_years)
    assert set(held_years) == {2020, 2021, 2022, 2023, 2024, 2025}


def test_temporal_holdout_is_prospective_and_drops_the_future():
    stations, years = _panel()
    folds = make_folds("temporal_wy2024", stations, years, seed=42, test_year=2024)
    assert len(folds) == 1
    fold = folds[0]
    assert_no_leakage(fold, stations, years, "temporal_wy2024")
    assert set(years[fold.train_idx].tolist()) <= {2020, 2021, 2022, 2023}
    assert set(years[fold.test_idx].tolist()) == {2024}
    assert 2025 not in set(years[fold.train_idx].tolist())
    assert 2025 not in set(years[fold.test_idx].tolist())
    assert np.intersect1d(fold.train_idx, fold.test_idx).size == 0


def test_temporal_rejects_a_leaky_hand_built_fold():
    stations, years = _panel()
    fold = make_folds("temporal_wy2024", stations, years, seed=42)[0]
    leaked = fold.__class__(
        fold.scheme,
        np.concatenate([fold.train_idx, fold.test_idx[:1]]),
        fold.test_idx,
        fold.held_out,
    )
    with pytest.raises(AssertionError):
        assert_no_leakage(leaked, stations, years, "temporal_wy2024")


def test_random_folds_are_deterministic_and_share_stations():
    stations = np.repeat(["a", "b", "c"], 20)
    years = np.full(60, 2021)
    first = make_folds("random_5fold", stations, years, seed=42, n_splits=5)
    second = make_folds("random_5fold", stations, years, seed=42, n_splits=5)
    assert len(first) == 5
    for left, right in zip(first, second):
        assert np.array_equal(left.test_idx, right.test_idx)
        assert np.intersect1d(left.train_idx, left.test_idx).size == 0
    shared = any(set(stations[fold.train_idx]) & set(stations[fold.test_idx]) for fold in first)
    assert shared


def test_validation_labels():
    from snowml.splits import SCHEME_META

    assert SCHEME_META["random_5fold"]["validation_class"] == "internal_optimistic"
    for scheme in ("loso", "loyo", "temporal_wy2024"):
        assert SCHEME_META[scheme]["validation_class"] == "external"
    assert SCHEME_META["temporal_wy2024"]["prospective"] is True
    assert SCHEME_META["loyo"]["prospective"] is False
