"""Raster helpers for the reconstructed maps. Rasterio is imported by the caller."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata

from snowml.map_dates import CONTINUOUS_HRRR, as_celsius, snod_to_metres

NODATA = -9999.0
MIN_HRRR_LOCATIONS = 100


class MapGridError(RuntimeError):
    """A supplied grid cannot be used. The message names the file and the reason."""


def require_rasterio():
    try:
        import rasterio  # noqa: F401
    except ImportError as exc:
        raise MapGridError(
            "rasterio is required to read the DEM and write a map. "
            "Install it with: pip install -e '.[maps]'"
        ) from exc


def first_existing(root: Path, relatives: list[str]) -> tuple[Path | None, list[str]]:
    searched = []
    for relative in relatives:
        path = root / relative
        searched.append(str(path))
        if path.is_file():
            return path, searched
    return None, searched


def find_ndsi_files(root: Path) -> tuple[list[Path], list[str]]:
    searched = []
    found: list[Path] = []
    for relative in ("ndsi", "NDSI", "NDSI/NDSI"):
        directory = root / relative
        searched.append(str(directory))
        if directory.is_dir():
            found.extend(path for path in directory.rglob("NDSI_*.tif") if path.is_file())
    searched.append(str(root / "NDSI_*.tif"))
    found.extend(path for path in root.glob("NDSI_*.tif") if path.is_file())
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in sorted(found):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique, searched


def _ymd_in_name(name: str, ymd: str) -> bool:
    import re

    return re.search(rf"(?<!\d){ymd}(?!\d)", name) is not None


def find_hrrr_source(root: Path, day) -> tuple[dict | None, list[str]]:
    """Locate one day's spatial HRRR file.

    Returns a dict ``{"kind": "csv", "path": Path}`` or
    ``{"kind": "tifs", "paths": {variable: Path}}``, plus the paths that were checked.
    """
    ymd = day.strftime("%Y%m%d")
    iso = day.isoformat()
    from snowml.map_dates import water_year_of

    year = water_year_of(day)
    relatives = [
        f"hrrr/{ymd}.csv",
        f"hrrr/{iso}.csv",
        f"hrrr/WY{year}/midnight_snapshot_points_latlon_utm12_{ymd}__30mWy{year}.csv",
        f"hrrr/midnight_snapshot_points_latlon_utm12_{ymd}__30mWy{year}.csv",
        f"midnight_snapshot_points_latlon_utm12_{ymd}__30mWy{year}.csv",
    ]
    tif_relatives = [f"hrrr/{variable}_{ymd}.tif" for variable in CONTINUOUS_HRRR]
    tif_relatives += [f"hrrr/{ymd}_{variable}.tif" for variable in CONTINUOUS_HRRR]
    tif_relatives += [f"hrrr/{ymd}/{variable}.tif" for variable in CONTINUOUS_HRRR]
    searched = [str(root / relative) for relative in relatives + tif_relatives]
    for relative in relatives:
        path = root / relative
        if path.is_file():
            return {"kind": "csv", "path": path}, searched
    tifs = {}
    for variable in CONTINUOUS_HRRR:
        for relative in (
            f"hrrr/{variable}_{ymd}.tif",
            f"hrrr/{ymd}_{variable}.tif",
            f"hrrr/{ymd}/{variable}.tif",
        ):
            path = root / relative
            if path.is_file():
                tifs[variable] = path
                break
    if len(tifs) == len(CONTINUOUS_HRRR):
        return {"kind": "tifs", "paths": tifs}, searched
    hrrr_dir = root / "hrrr"
    if hrrr_dir.is_dir():
        matches = [
            path
            for path in hrrr_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".csv", ".tif"}
            and _ymd_in_name(path.name, ymd)
        ]
        csvs = [path for path in matches if path.suffix.lower() == ".csv"]
        if len(csvs) == 1:
            return {"kind": "csv", "path": csvs[0]}, searched
        if len(csvs) > 1:
            names = ", ".join(str(path) for path in csvs)
            raise MapGridError(
                f"More than one HRRR CSV matches {iso}: {names}. Keep a single daily file."
            )
    return None, searched


def _to_nan(array: np.ndarray, nodata) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32).astype(np.float64)
    if nodata is not None and np.isfinite(nodata):
        values[np.isclose(values, float(nodata))] = np.nan
    values[~np.isfinite(values)] = np.nan
    return values


def read_window(dataset, window) -> np.ndarray:
    return _to_nan(dataset.read(1, window=window), dataset.nodata)


def same_grid(dataset, profile) -> bool:
    import rasterio

    if dataset.crs is None or profile.get("crs") is None:
        return False
    if rasterio.crs.CRS.from_user_input(dataset.crs) != rasterio.crs.CRS.from_user_input(profile["crs"]):
        return False
    if int(dataset.width) != int(profile["width"]) or int(dataset.height) != int(profile["height"]):
        return False
    return all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(dataset.transform, profile["transform"]))


def _cell_is_30m(transform) -> bool:
    return abs(abs(float(transform.a)) - 30.0) < 0.5 and abs(abs(float(transform.e)) - 30.0) < 0.5


def open_reference(dem_path: Path, work_dir: Path):
    """Return ``(path, dataset)`` for a 30 m EPSG:32612 DEM grid.

    The dataset is left open. The caller closes it.
    """
    require_rasterio()
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import calculate_default_transform, reproject

    work_dir.mkdir(parents=True, exist_ok=True)
    source = rasterio.open(dem_path)
    try:
        if source.crs is None:
            raise MapGridError(
                f"{dem_path} has no CRS. The thesis alignment grid is UTM Zone 12N (EPSG:32612)."
            )
        target_crs = CRS.from_epsg(32612)
        already = source.crs == target_crs and _cell_is_30m(source.transform)
        if already:
            profile = source.profile.copy()
            profile.update(dtype="float32", count=1, nodata=NODATA)
            return dem_path, source, profile
        transform, width, height = calculate_default_transform(
            source.crs, target_crs, source.width, source.height, *source.bounds, resolution=30
        )
        # Snap the origin onto a 30 m grid.
        minx = np.floor(transform.c / 30.0) * 30.0
        maxy = np.ceil(transform.f / 30.0) * 30.0
        maxx = minx + np.ceil((transform.c + transform.a * width - minx) / 30.0) * 30.0
        miny = maxy + np.floor((transform.f + transform.e * height - maxy) / 30.0) * 30.0
        width = int(round((maxx - minx) / 30.0))
        height = int(round((maxy - miny) / 30.0))
        transform = from_origin(minx, maxy, 30, 30)
        if width < 1 or height < 1 or width * height > 80_000_000:
            raise MapGridError(
                f"{dem_path} would become a {width} by {height} 30 m grid. "
                "That extent is too large to align. Supply the Absaroka DEM already in EPSG:32612 at 30 m."
            )
        profile = source.profile.copy()
        profile.update(
            driver="GTiff",
            crs=target_crs,
            transform=transform,
            width=width,
            height=height,
            dtype="float32",
            count=1,
            nodata=NODATA,
            compress="deflate",
        )
        aligned = work_dir / "dem_30m_utm12.tif"
        destination = np.full((height, width), NODATA, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=NODATA,
            resampling=Resampling.bilinear,
        )
        with rasterio.open(aligned, "w", **profile) as handle:
            handle.write(destination, 1)
    finally:
        if source.closed is False and (source.crs != CRS.from_epsg(32612) or not _cell_is_30m(source.transform)):
            source.close()
    # Re-open the path we will keep. If `already`, source is still open and was returned above.
    dataset = rasterio.open(aligned)
    return aligned, dataset, dataset.profile.copy()


def read_on_reference(dataset, profile, window, *, resampling: str) -> np.ndarray:
    require_rasterio()
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.windows import transform as window_transform

    if same_grid(dataset, profile):
        return read_window(dataset, window)
    method = Resampling.nearest if resampling == "nearest" else Resampling.bilinear
    height = int(window.height)
    width = int(window.width)
    destination = np.full((height, width), np.nan, dtype=np.float64)
    reproject(
        source=rasterio.band(dataset, 1),
        destination=destination,
        src_transform=dataset.transform,
        src_crs=dataset.crs,
        src_nodata=dataset.nodata,
        dst_transform=window_transform(window, profile["transform"]),
        dst_crs=profile["crs"],
        dst_nodata=np.nan,
        resampling=method,
    )
    return destination


def valid_fraction(ndsi_path: Path, reference) -> tuple[float, str]:
    """Fraction of finite DEM cells that have a finite NDSI value.

    Exact when the composite shares the reference grid. Otherwise a warp onto
    a grid of about 400 cells on the long side, labeled ``coarse``.
    """
    require_rasterio()
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    with rasterio.open(ndsi_path) as src:
        if same_grid(src, reference.profile):
            finite = 0
            dem_finite = 0
            for _, window in reference.block_windows(1):
                ndsi = read_window(src, window)
                dem = read_window(reference, window)
                ndsi[(ndsi < -1.5) | (ndsi > 1.5)] = np.nan
                dem_ok = np.isfinite(dem)
                finite += int(np.logical_and(np.isfinite(ndsi), dem_ok).sum())
                dem_finite += int(dem_ok.sum())
            if dem_finite == 0:
                return 0.0, "exact"
            return finite / dem_finite, "exact"
        long_side = max(int(reference.height), int(reference.width))
        scale = max(long_side / 400.0, 1.0)
        height = max(1, int(round(reference.height / scale)))
        width = max(1, int(round(reference.width / scale)))
        base = reference.transform
        coarse_transform = Affine(base.a * (reference.width / width), base.b, base.c, base.d, base.e * (reference.height / height), base.f)
        ndsi = np.full((height, width), np.nan, dtype=np.float64)
        dem = np.full((height, width), np.nan, dtype=np.float64)
        reproject(
            source=rasterio.band(src, 1),
            destination=ndsi,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=coarse_transform,
            dst_crs=reference.crs,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
        reproject(
            source=rasterio.band(reference, 1),
            destination=dem,
            src_transform=reference.transform,
            src_crs=reference.crs,
            src_nodata=reference.nodata,
            dst_transform=coarse_transform,
            dst_crs=reference.crs,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        ndsi[(ndsi < -1.5) | (ndsi > 1.5)] = np.nan
        dem_ok = np.isfinite(dem)
        if not dem_ok.any():
            return 0.0, "coarse"
        return float(np.logical_and(np.isfinite(ndsi), dem_ok).sum() / dem_ok.sum()), "coarse"


def sample_ndsi(path: Path, longitudes, latitudes) -> np.ndarray:
    require_rasterio()
    import rasterio
    from pyproj import Transformer

    longitudes = np.asarray(longitudes, dtype=float)
    latitudes = np.asarray(latitudes, dtype=float)
    with rasterio.open(path) as src:
        if src.crs is None:
            raise MapGridError(f"{path} has no CRS, so station NDSI cannot be sampled.")
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = transformer.transform(longitudes, latitudes)
        sampled = []
        for item in src.sample(list(zip(xs, ys)), indexes=1, masked=True):
            value = np.asarray(item, dtype=float).ravel()
            if value.size == 0:
                sampled.append(np.nan)
                continue
            number = float(value[0])
            masked = np.ma.is_masked(item) or not np.isfinite(number)
            if (not masked) and src.nodata is not None and np.isfinite(src.nodata) and np.isclose(number, float(src.nodata)):
                masked = True
            if masked or number < -1.5 or number > 1.5:
                sampled.append(np.nan)
            else:
                sampled.append(number)
    return np.asarray(sampled, dtype=float)


def _coordinate_columns(frame: pd.DataFrame) -> tuple[str, str, str]:
    if {"utm_e", "utm_n"}.issubset(frame.columns):
        return "utm_e", "utm_n", "utm"
    if {"x_utm12", "y_utm12"}.issubset(frame.columns):
        return "x_utm12", "y_utm12", "utm"
    if {"lat", "lon"}.issubset(frame.columns):
        return "lon", "lat", "geographic"
    if {"latitude", "longitude"}.issubset(frame.columns):
        return "longitude", "latitude", "geographic"
    raise MapGridError(
        "HRRR table needs utm_e/utm_n, x_utm12/y_utm12, or lat/lon columns. "
        f"Columns found: {', '.join(map(str, frame.columns))}"
    )


def _restrict_frame_to_day(frame: pd.DataFrame, day) -> pd.DataFrame:
    for column in ("date", "timestamp", "DateTime", "datetime"):
        if column not in frame.columns:
            continue
        parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
        dates = parsed.dt.date
        kept = frame.loc[dates == day].copy()
        if kept.empty:
            raise MapGridError(
                f"HRRR table has a {column} column but no rows on {day.isoformat()}."
            )
        return kept
    return frame


def load_hrrr_points(path: Path, day) -> tuple[pd.DataFrame, str]:
    frame = pd.read_csv(path)
    missing = [name for name in CONTINUOUS_HRRR if name not in frame.columns]
    if missing:
        raise MapGridError(
            f"{path} is missing HRRR columns {', '.join(missing)}. "
            "The midnight snapshot needs TMP2m, TAVG, RH2m, WSPD10, WEASD, SNOD, and DSWRF_inst."
        )
    frame = _restrict_frame_to_day(frame, day)
    x_name, y_name, kind = _coordinate_columns(frame)
    locations = frame.drop_duplicates([x_name, y_name])
    if len(locations) < MIN_HRRR_LOCATIONS:
        raise MapGridError(
            f"{path} has {len(locations)} distinct locations. A 30 m map needs the spatial HRRR "
            f"grid (about 5,150 points in the Drive midnight snapshots), not a station sample. "
            "data/raw/hrrr/hrrr_at_snotel_alldays.csv cannot be resampled into a map. No map was written."
        )
    return frame, kind


def _to_reference_xy(frame: pd.DataFrame, kind: str, crs) -> tuple[np.ndarray, np.ndarray]:
    from pyproj import Transformer

    x_name, y_name, declared = _coordinate_columns(frame)
    if declared != kind:
        raise MapGridError("HRRR coordinate columns changed while loading")
    xs = pd.to_numeric(frame[x_name], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(frame[y_name], errors="coerce").to_numpy(dtype=float)
    if kind == "geographic":
        transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xs, ys = transformer.transform(xs, ys)
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
    return xs, ys


def build_hrrr_interpolators(frame: pd.DataFrame, kind: str, reference, *, spacing_m: float = 3000.0):
    """Bilinear fields on a regular grid, with nearest fill for cells the linear step leaves empty.

    That is the thesis resampling rule for continuous HRRR variables, then the
    thesis nearest-neighbor fill for cells the bilinear step does not cover.
    """
    xs, ys = _to_reference_xy(frame, kind, reference.crs)
    bounds = reference.bounds
    pad = spacing_m
    x_axis = np.arange(bounds.left - pad, bounds.right + pad + spacing_m, spacing_m)
    y_axis = np.arange(bounds.bottom - pad, bounds.top + pad + spacing_m, spacing_m)
    if x_axis.size < 2 or y_axis.size < 2:
        raise MapGridError("The reference grid is too small to place an HRRR field.")
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    conversions = {}
    interpolators = {}
    for name in CONTINUOUS_HRRR:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if name == "TMP2m":
            values, converted = as_celsius(values)
            conversions["TMP2m_from_kelvin"] = converted
        elif name == "SNOD":
            values, converted = snod_to_metres(values)
            conversions["SNOD_from_millimetres"] = converted
        good = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(values)
        if good.sum() < MIN_HRRR_LOCATIONS:
            raise MapGridError(f"HRRR column {name} has fewer than {MIN_HRRR_LOCATIONS} finite points.")
        try:
            linear = griddata((xs[good], ys[good]), values[good], (grid_x, grid_y), method="linear")
        except Exception:
            linear = np.full(grid_x.shape, np.nan, dtype=float)
        nearest = griddata((xs[good], ys[good]), values[good], (grid_x, grid_y), method="nearest")
        field = np.where(np.isfinite(linear), linear, nearest)
        interpolators[name] = RegularGridInterpolator(
            (y_axis, x_axis),
            field,
            bounds_error=False,
            fill_value=None,
        )
    return interpolators, conversions


def sample_interpolator(interpolator, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    points = np.column_stack([ys.ravel(), xs.ravel()])
    return np.asarray(interpolator(points), dtype=float).reshape(xs.shape)


def window_centers(transform, window) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(int(window.row_off), int(window.row_off + window.height)) + 0.5
    cols = np.arange(int(window.col_off), int(window.col_off + window.width)) + 0.5
    column_grid, row_grid = np.meshgrid(cols, rows)
    xs = transform.a * column_grid + transform.b * row_grid + transform.c
    ys = transform.d * column_grid + transform.e * row_grid + transform.f
    return xs, ys


def output_profile(reference_profile: dict) -> dict:
    profile = dict(reference_profile)
    profile.update(driver="GTiff", dtype="float32", count=1, nodata=NODATA, compress="deflate")
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile["tiled"] = False
    height = int(profile["height"])
    width = int(profile["width"])
    if height >= 256 and width >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)
    return profile


def iter_windows(height: int, width: int, *, max_cells: int = 750_000):
    from rasterio.windows import Window

    rows = max(1, min(height, max_cells // max(width, 1)))
    for row0 in range(0, height, rows):
        yield Window(0, row0, width, min(rows, height - row0))
