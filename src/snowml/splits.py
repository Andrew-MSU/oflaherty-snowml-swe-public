"""Validation splits.

Random 5-fold CV shuffles station-days. Neighboring days from the same station
land in both train and test, so that score is internal and optimistic.

Leave-one-station-out, leave-one-year-out, and the WY2024 holdout do not share
the held-out station or year between train and test. Leave-one-year-out is not
a prospective forecast: when an early year is held out, later years remain in
the training set. The temporal holdout trains on WY2020–2023 and tests WY2024 only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold

SCHEMES = ("random_5fold", "loso", "loyo", "temporal_wy2024")

SCHEME_META = {
    "random_5fold": {
        "validation_class": "internal_optimistic",
        "label": "Random 5-fold",
        "prospective": False,
    },
    "loso": {
        "validation_class": "external",
        "label": "LOSO",
        "prospective": False,
    },
    "loyo": {
        "validation_class": "external",
        "label": "LOYO",
        "prospective": False,
    },
    "temporal_wy2024": {
        "validation_class": "external",
        "label": "WY2024 holdout",
        "prospective": True,
    },
}


@dataclass(frozen=True)
class Fold:
    scheme: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    held_out: str


def make_folds(
    scheme: str,
    stations: np.ndarray,
    water_years: np.ndarray,
    *,
    seed: int = 42,
    n_splits: int = 5,
    test_year: int = 2024,
) -> list[Fold]:
    stations = np.asarray(stations)
    years = np.asarray(water_years).astype(int)
    n = len(stations)
    if len(years) != n:
        raise ValueError("stations and water_years must have the same length")
    if scheme not in SCHEME_META:
        raise KeyError(scheme)

    if scheme == "random_5fold":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = []
        for i, (train_idx, test_idx) in enumerate(splitter.split(np.arange(n)), start=1):
            folds.append(Fold(scheme, train_idx.astype(int), test_idx.astype(int), held_out=f"fold{i}"))
        return folds

    if scheme == "loso":
        folds = []
        for station in sorted(pd_unique(stations)):
            test_idx = np.flatnonzero(stations == station)
            train_idx = np.flatnonzero(stations != station)
            folds.append(Fold(scheme, train_idx, test_idx, held_out=str(station)))
        return folds

    if scheme == "loyo":
        folds = []
        for year in sorted(pd_unique(years)):
            test_idx = np.flatnonzero(years == int(year))
            train_idx = np.flatnonzero(years != int(year))
            folds.append(Fold(scheme, train_idx, test_idx, held_out=str(int(year))))
        return folds

    test_idx = np.flatnonzero(years == int(test_year))
    train_idx = np.flatnonzero(years < int(test_year))
    if test_idx.size == 0 or train_idx.size == 0:
        raise ValueError(f"Temporal split for WY{test_year} is empty")
    return [Fold(scheme, train_idx, test_idx, held_out=str(int(test_year)))]


def assert_no_leakage(fold: Fold, stations: np.ndarray, water_years: np.ndarray, scheme: str) -> None:
    """Raise if a spatial or temporal holdout shares groups, or if indices overlap."""
    stations = np.asarray(stations)
    years = np.asarray(water_years).astype(int)
    train_idx = np.asarray(fold.train_idx, dtype=int)
    test_idx = np.asarray(fold.test_idx, dtype=int)
    if train_idx.size == 0 or test_idx.size == 0:
        raise AssertionError(f"{scheme}: empty train or test")
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError(f"{scheme}: train and test indices overlap")

    if scheme == "loso":
        held = set(stations[test_idx])
        if len(held) != 1:
            raise AssertionError(f"LOSO test fold has stations {held}")
        if held & set(stations[train_idx]):
            raise AssertionError(f"LOSO leaked station {held}")
    elif scheme == "loyo":
        held = set(int(y) for y in years[test_idx])
        if len(held) != 1:
            raise AssertionError(f"LOYO test fold has years {held}")
        if held & set(int(y) for y in years[train_idx]):
            raise AssertionError(f"LOYO leaked year {held}")
    elif scheme == "temporal_wy2024":
        test_years = set(int(y) for y in years[test_idx])
        train_years = set(int(y) for y in years[train_idx])
        if test_years != {2024}:
            raise AssertionError(f"Temporal test years are {test_years}, expected {{2024}}")
        if any(year >= 2024 for year in train_years):
            raise AssertionError(f"Temporal train includes WY2024 or later: {train_years}")
    elif scheme == "random_5fold":
        return
    else:
        raise KeyError(scheme)


def pd_unique(values: np.ndarray):
    """Order-stable unique that works for strings and ints without importing pandas."""
    seen = []
    for value in values.tolist():
        if value not in seen:
            seen.append(value)
    return seen
