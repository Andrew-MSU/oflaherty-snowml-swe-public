"""SNOTEL and HRRR unit conversions.

Archived SNOTEL ``WTEQ`` and ``SNWD`` columns are inches. The AWDB element
metadata reports ``storedUnitCode = in``. The manuscript targets are
SWE in millimetres and snow depth in metres. HRRR ``WEASD`` is kg m-2 (mm of
SWE) and ``SNOD`` is metres. Those HRRR fields are not converted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SWE_INCHES_TO_MM = 25.4
DEPTH_INCHES_TO_M = 0.0254
FEET_TO_M = 0.3048


def swe_inches_to_mm(values) -> np.ndarray:
    return np.asarray(values, dtype=float) * SWE_INCHES_TO_MM


def depth_inches_to_m(values) -> np.ndarray:
    return np.asarray(values, dtype=float) * DEPTH_INCHES_TO_M


def feet_to_m(values) -> np.ndarray:
    return np.asarray(values, dtype=float) * FEET_TO_M


def assert_archived_snotel_is_inches(
    swe_inches,
    depth_inches,
    *,
    station: str,
    max_swe_inches: float = 80.0,
    max_depth_inches: float = 250.0,
) -> None:
    """Reject a file that is already in millimetres or metres.

    Alpine SNOTEL SWE in this network tops out under about 60 inches.
    The same series stored as millimetres would have a maximum near 1,500.
    """
    swe = np.asarray(pd.to_numeric(swe_inches, errors="coerce"), dtype=float)
    depth = np.asarray(pd.to_numeric(depth_inches, errors="coerce"), dtype=float)
    swe = swe[np.isfinite(swe)]
    depth = depth[np.isfinite(depth)]
    if swe.size == 0 or depth.size == 0:
        raise ValueError(f"{station}: SNOTEL file has no numeric WTEQ/SNWD values")
    if swe.max() > max_swe_inches:
        raise ValueError(
            f"{station}: max WTEQ {swe.max():.2f} exceeds {max_swe_inches} inches. "
            "The column looks like millimetres and must not be multiplied by 25.4."
        )
    if depth.max() > max_depth_inches:
        raise ValueError(
            f"{station}: max SNWD {depth.max():.2f} exceeds {max_depth_inches} inches. "
            "The column looks like it is already in centimetres or millimetres."
        )
    if swe.max() < 1 or depth.max() < 1:
        raise ValueError(
            f"{station}: snow maxima are implausibly small for an inch record "
            f"(WTEQ max {swe.max():.3f}, SNWD max {depth.max():.3f})."
        )


def assert_hrrr_snow_units(
    weasd_mm,
    snod_m,
    *,
    min_weasd: float = 50.0,
    max_weasd: float = 5000.0,
    min_snod: float = 0.2,
    max_snod: float = 20.0,
) -> None:
    """Check that a multi-year HRRR extract is in mm and metres, not inches."""
    weasd = np.asarray(weasd_mm, dtype=float)
    snod = np.asarray(snod_m, dtype=float)
    weasd = weasd[np.isfinite(weasd)]
    snod = snod[np.isfinite(snod)]
    if weasd.size == 0 or snod.size == 0:
        raise ValueError("HRRR snow columns are empty")
    wmax = float(weasd.max())
    smax = float(snod.max())
    if not (min_weasd <= wmax <= max_weasd):
        raise ValueError(
            f"HRRR WEASD max {wmax:.2f} is outside {min_weasd}–{max_weasd} mm. "
            "Expected kg m-2, which is millimetres of SWE."
        )
    if not (min_snod <= smax <= max_snod):
        raise ValueError(
            f"HRRR SNOD max {smax:.2f} is outside {min_snod}–{max_snod} m."
        )


def flag_implausible_hrrr_snod(
    snod_m,
    weasd_mm,
    *,
    min_depth_m: float = 2.0,
    max_swe_mm: float = 20.0,
) -> np.ndarray:
    """True where HRRR depth is deep but SWE on the same row is ~0.

    The 2019-11-09 HRRR analysis has SNOD of 2–12 m and WEASD under 1 mm
    at eight of the nine stations. Those rows are a model glitch, not snow.
    """
    snod = np.asarray(snod_m, dtype=float)
    weasd = np.asarray(weasd_mm, dtype=float)
    return (snod >= min_depth_m) & (weasd <= max_swe_mm)
