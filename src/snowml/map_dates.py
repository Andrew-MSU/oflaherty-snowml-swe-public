"""Date rules for the reconstructed 30 m maps.

This is a reconstruction from Mary O'Flaherty's thesis text. Her map-generation
code was not in the archived repositories.

NDSI enters as the five-day median composite named by each GeoTIFF. It is not
a daily field. The Earth Engine script is run a month at a time; the composite
step is five days. At this latitude the Sentinel-2 pair revisits more often
than every five days at the equator, so a window can hold more than one scene,
one scene, or none. Missing windows stay missing. The thesis linearly
interpolates gaps shorter than three days. Successive dates in the known
archive are five days apart or longer, so that rule does not create a composite
the archive does not contain, and it does not fill water year 2024.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

import numpy as np

NDSI_NAME = re.compile(r"NDSI_(\d{4})_(\d{2})_(\d{2})\.tif$", re.IGNORECASE)

# Thesis Chapter 4 lists these raster predictors. TAVG, WEASD, and SNOD are
# named with them in Chapters 3, 5, and 6. sin_doy and cos_doy are an
# improvement so pooled acquisition dates are not treated as one season.
# aspect_sin and aspect_cos are the circular encoding of aspect.
CONTINUOUS_HRRR = ("TMP2m", "TAVG", "RH2m", "WSPD10", "WEASD", "SNOD", "DSWRF_inst")

INPUT_SOURCES = {
    "dem": (
        'DEM GeoTIFF "absaroka_dem (1).tif" or dem.tif '
        "(about 32 MB). The DEM is the 30 m alignment grid in UTM Zone 12N (EPSG:32612)."
    ),
    "slope": (
        'Slope GeoTIFF "Slope_absaro.tif" or slope.tif (about 279 MB), slope in degrees.'
    ),
    "aspect": (
        'Aspect GeoTIFF "Aspect_absaro.tif" or aspect.tif (about 279 MB), aspect in degrees.'
    ),
    "ndsi": (
        "Five-day median GeoTIFFs named NDSI_YYYY_MM_DD.tif, 178 files from 2019-10-01 through "
        "2023-08-16, about 21 GB. The filenames are listed in config/ndsi_composite_dates.txt. "
        "The Earth Engine script is gee/ndsi_5day_export.js; run it a month at a time. "
        "There is no WY2024 GeoTIFF in the archived name list."
    ),
    "hrrr": (
        "Daily point tables named "
        "midnight_snapshot_points_latlon_utm12_YYYYMMDD__30mWy20xx.csv "
        "(07:00 UTC, midnight Mountain Standard Time, about 5,150 points), "
        "or hrrr/YYYYMMDD.csv, or one GeoTIFF per variable. "
        "data/raw/hrrr/hrrr_at_snotel_alldays.csv is the nine-station series and is not a map grid. "
        "data/raw/manifests/daily_file_manifest.txt lists 457 every-4th-day filenames from that archive."
    ),
    "prism": (
        "WY2025–WY2029 in the thesis use PRISM temperature and precipitation in place of HRRR. "
        "No PRISM grids are in this repository. Projections are not invented."
    ),
}

IMPROVEMENTS = (
    "NDSI is the five-day composite on its window-start date. It is not copied onto the other days in the window and it is not expanded into a daily field.",
    "Gaps are filled only when another composite is strictly fewer than three days away, which is the thesis rule. The known archive's shortest step is five days, so that rule fills nothing there. Holes and missing windows, including all of WY2024, stay empty instead of a nearest-pixel fill from a later or earlier composite.",
    "Aspect is nearest-neighbor resampled in degrees, then stored as sine and cosine so 0° and 360° are the same direction.",
    "DSWRF_inst is read from the same midnight HRRR analysis as the other atmospheric fields. When that snapshot is below 5 W/m² everywhere it is left out of the fit. A supplied field with spatial variation is kept. No daytime radiation grid is synthesized.",
    "The default fit pools every paired station-acquisition row in water years that have a composite. A separate model for each water year is available with --per-year. Eight stations and a mostly masked NDSI sample do not support a stable per-year model on their own.",
    "Sine and cosine of day of year distinguish acquisition dates in the pooled fit. Both are constant across a single map day.",
    "Map training uses DEM elevation at the stations (stations.csv dem_elev_m) so the elevation the trees see matches the DEM on the grid. Station-score models still use surveyed NRCS elevation.",
    "TMP2m is converted from kelvin to °C when the median is above 100, which is the thesis unit. The station-score table is not rewritten.",
    "Predicted SWE and snow depth are clipped at zero after the ensemble mean. Uncertainty is the sample standard deviation of the three unclipped predictions.",
    "The mapped day is the cloud-free composite closest to the eight-station lower-median peak-SWE date. A cloudier composite closer to that peak is not substituted.",
)

ASSUMPTIONS = (
    "Mary O'Flaherty's map code was not recovered. The thesis text is the specification.",
    "The filename date is the composite window start and the map day. Scene times inside the window were not archived.",
    "HRRR on the map is the midnight-aligned analysis for that calendar day, not a mean over the five-day window.",
    "Peak accumulation is the lower median of the eight Table 1 station dates of maximum SWE. Cole Creek is excluded, as in Table 1.",
    "Cloud-free means a valid NDSI fraction of at least the configured threshold (default 0.50) on the DEM footprint. The thesis gives no fraction. The Earth Engine scene filter is cloudy-pixel percentage under 10, and MSK_CLDPRB at or above 5 is masked.",
    "Hyperparameters are the repository values (400 trees, learning rate 0.05, depth 6, subsample 0.8), inside the thesis search ranges. Randomized search was not recovered and is not rerun.",
    "Ensemble uncertainty uses the sample standard deviation of the three models (ddof=1), the same definition as the station ensemble.",
    "SNOD stays in metres, matching the HRRR extract. A grid whose 95th percentile exceeds 20 is treated as millimetres and divided by 1000, and the conversion is recorded. One thesis sentence calls SNOD millimetres.",
    "WEASD and predicted SWE are millimetres. Predicted snow depth is metres.",
    "Fewer than 40 paired station-acquisition rows does not produce a map.",
    "Continuous predictors are bilinearly resampled to the DEM. Aspect uses nearest neighbor.",
    "WY2025–WY2029 are not mapped. PRISM fields are not invented.",
)


def parse_ndsi_date(name: str) -> date | None:
    match = NDSI_NAME.search(Path(name).name)
    if match is None:
        return None
    return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))


def water_year_of(day: date) -> int:
    return day.year + 1 if day.month >= 10 else day.year


def load_known_archive_dates(root: Path) -> list[date]:
    path = root / "config" / "ndsi_composite_dates.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    found: list[date] = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        found.append(date.fromisoformat(text))
    return sorted(set(found))


def successive_gaps(days: list[date]) -> list[int]:
    ordered = sorted(set(days))
    return [(right - left).days for left, right in zip(ordered, ordered[1:])]


def dates_in_water_year(days: list[date], year: int) -> list[date]:
    return sorted(day for day in days if water_year_of(day) == year)


def lower_median_date(days: list[date]) -> date:
    """Middle date. For an even count, the earlier of the two central dates."""
    if not days:
        raise ValueError("No dates for a median")
    ordered = sorted(days)
    return ordered[(len(ordered) - 1) // 2]


def temporal_neighbors(day: date, catalog: list[date], *, max_gap_days: int = 3) -> list[date]:
    """Composites strictly closer than ``max_gap_days``. A 3-day gap is not shorter than three days."""
    return sorted(
        other
        for other in catalog
        if other != day and abs((other - day).days) < max_gap_days
    )


def fill_temporal_gaps(
    target_day: date,
    target: np.ndarray,
    neighbors: list[tuple[date, np.ndarray]],
    *,
    max_gap_days: int = 3,
) -> tuple[np.ndarray, int]:
    """Fill masked target cells from composites fewer than ``max_gap_days`` away.

    Two neighbors on opposite sides of ``target_day`` are linearly interpolated.
    One neighbor is copied. Farther composites are ignored. Returns the filled
    array and the number of cells that changed.
    """
    filled = np.array(target, dtype=float, copy=True)
    holes = ~np.isfinite(filled)
    if not holes.any() or not neighbors:
        return filled, 0
    usable = []
    for day, values in neighbors:
        gap = abs((day - target_day).days)
        if gap < max_gap_days:
            usable.append((day, np.asarray(values, dtype=float), gap))
    if not usable:
        return filled, 0
    changed = 0
    flat = filled.reshape(-1)
    hole_index = np.flatnonzero(holes.reshape(-1))
    neighbor_values = [(day, values.reshape(-1), gap) for day, values, gap in usable]
    for index in hole_index:
        before = [
            (day, values[index], gap)
            for day, values, gap in neighbor_values
            if day < target_day and np.isfinite(values[index])
        ]
        after = [
            (day, values[index], gap)
            for day, values, gap in neighbor_values
            if day > target_day and np.isfinite(values[index])
        ]
        if before and after:
            left_day, left_value, _left_gap = max(before, key=lambda item: item[0])
            right_day, right_value, _right_gap = min(after, key=lambda item: item[0])
            span = (right_day - left_day).days
            weight = 0.0 if span == 0 else (target_day - left_day).days / span
            flat[index] = (1.0 - weight) * left_value + weight * right_value
            changed += 1
        elif before or after:
            _day, value, _gap = min(before or after, key=lambda item: item[2])
            flat[index] = value
            changed += 1
    return filled, changed


def choose_representative_day(
    candidates: list[tuple[date, float]],
    peak: date,
    *,
    min_valid_fraction: float,
) -> tuple[date | None, float | None, int | None, list[tuple[date, float, int]]]:
    """Closest cloud-free composite.

    ``candidates`` are ``(window_start, valid_fraction)`` already limited to one
    water year. Cloud-free means ``valid_fraction >= min_valid_fraction``.
    Ties break toward the higher valid fraction, then the earlier date.
    The returned list is every candidate ordered by distance to ``peak``.
    """
    ranked: list[tuple[date, float, int]] = []
    clear: list[tuple[date, float, int]] = []
    for day, fraction in candidates:
        delta = abs((day - peak).days)
        ranked.append((day, float(fraction), delta))
        if fraction >= min_valid_fraction:
            clear.append((day, float(fraction), delta))
    ranked.sort(key=lambda item: (item[2], -item[1], item[0]))
    if not clear:
        return None, None, None, ranked
    clear.sort(key=lambda item: (item[2], -item[1], item[0]))
    day, fraction, delta = clear[0]
    return day, fraction, delta, ranked


def dswrf_is_uninformative(values, *, max_wm2: float = 5.0) -> bool:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return True
    return float(np.max(finite)) < max_wm2


def as_celsius(values) -> tuple[np.ndarray, bool]:
    """Convert kelvin to °C when the median is above 100. Values already in °C stay."""
    array = np.asarray(values, dtype=float).copy()
    finite = array[np.isfinite(array)]
    if finite.size and float(np.median(finite)) > 100.0:
        return array - 273.15, True
    return array, False


def snod_to_metres(values) -> tuple[np.ndarray, bool]:
    """HRRR SNOD is metres. A grid whose 95th percentile exceeds 20 is treated as millimetres."""
    array = np.asarray(values, dtype=float).copy()
    finite = array[np.isfinite(array)]
    if finite.size and float(np.percentile(finite, 95)) > 20.0:
        return array / 1000.0, True
    return array, False


def feature_names(*, include_dswrf: bool) -> list[str]:
    names = ["NDSI", "TMP2m", "TAVG", "RH2m"]
    if include_dswrf:
        names.append("DSWRF_inst")
    names.extend(
        [
            "WSPD10",
            "WEASD",
            "SNOD",
            "elev_m",
            "slope_deg",
            "aspect_sin",
            "aspect_cos",
            "sin_doy",
            "cos_doy",
        ]
    )
    return names


def seasonality(day: date) -> tuple[float, float]:
    doy = float(day.timetuple().tm_yday)
    angle = 2.0 * np.pi * doy / 365.25
    return float(np.sin(angle)), float(np.cos(angle))


def parse_ymd(text: str) -> date:
    return datetime.strptime(text, "%Y%m%d").date()
