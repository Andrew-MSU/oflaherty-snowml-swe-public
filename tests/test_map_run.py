"""Map command: missing grids fail by name, WY2024 writes nothing, a tiny grid can write a map."""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
from pyproj import Transformer
from rasterio.transform import from_origin, rowcol

from snowml.cli import main
from snowml.config import load_config
from snowml.map_dates import load_known_archive_dates, water_year_of
from snowml.predict_raster import run_maps

ROOT = Path(__file__).resolve().parents[1]


def _hashes(directory: Path) -> dict[str, str]:
    found = {}
    for path in sorted(directory.glob("*")):
        if path.is_file():
            found[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def test_missing_grids_are_named_and_do_not_write_a_geotiff(tmp_path):
    empty = tmp_path / "grids"
    empty.mkdir()
    out = tmp_path / "out"
    code = main(["map", "--grids-root", str(empty), "--out", str(out), "--water-year", "2021", "--water-year", "2024", "--water-year", "2025"])
    assert code == 1
    status = json.loads((out / "status.json").read_text())
    assert status["label"].startswith("reconstructed from the thesis text")
    missing = " ".join(status["years"]["2021"]["missing"])
    assert "Missing DEM" in missing
    assert "Missing slope" in missing
    assert "Missing aspect" in missing
    assert "NDSI" in missing
    assert "absaroka_dem" in missing
    assert status["years"]["2024"]["status"] == "blocked_archive"
    assert status["years"]["2025"]["status"] == "blocked_prism"
    assert list(out.rglob("*.tif")) == []


def _write(path, array, profile):
    data = np.where(np.isfinite(array), array, profile["nodata"]).astype(np.float32)
    with rasterio.open(path, "w", **profile) as handle:
        handle.write(data, 1)


def test_tiny_grid_writes_one_day_and_leaves_station_tables_untouched(tmp_path):
    before = _hashes(ROOT / "outputs" / "tables")
    known = load_known_archive_dates(ROOT)
    wy2021 = [day for day in known if water_year_of(day) == 2021]
    clear_day = date(2021, 4, 21)
    assert clear_day in wy2021
    others = [day for day in wy2021 if day != clear_day][:39]
    assert len(others) == 39

    _root, cfg = load_config(ROOT)
    stations = pd.read_csv(ROOT / "config" / "stations.csv")
    site = stations.loc[stations["station_id"] == "box_canyon"].iloc[0]
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True)
    east, north = transformer.transform(float(site["lon"]), float(site["lat"]))
    transform = from_origin(east - 4.5 * 30.0, north + 4.5 * 30.0, 30.0, 30.0)
    row, col = rowcol(transform, east, north)
    assert (row, col) == (4, 4)

    profile = {
        "driver": "GTiff",
        "height": 8,
        "width": 8,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32612",
        "transform": transform,
        "nodata": -9999.0,
    }
    grids = tmp_path / "grids"
    (grids / "ndsi").mkdir(parents=True)
    (grids / "hrrr").mkdir()
    dem = 2000.0 + np.arange(8, dtype=float)[:, None] + np.arange(8, dtype=float)[None, :]
    _write(grids / "dem.tif", dem, profile)
    _write(grids / "slope.tif", np.full((8, 8), 12.0), profile)
    _write(grids / "aspect.tif", np.full((8, 8), 40.0), profile)

    for index, day in enumerate(others):
        sparse = np.full((8, 8), np.nan)
        sparse[row, col] = 0.15 + 0.01 * index
        _write(grids / "ndsi" / f"NDSI_{day:%Y_%m_%d}.tif", sparse, profile)
    clear = np.full((8, 8), 0.75)
    clear[0, 0] = np.nan
    _write(grids / "ndsi" / f"NDSI_{clear_day:%Y_%m_%d}.tif", clear, profile)

    xs = np.linspace(east - 100.0, east + 100.0, 11)
    ys = np.linspace(north - 100.0, north + 100.0, 11)
    grid_x, grid_y = np.meshgrid(xs, ys)
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()
    # Inverse of the test transform is unnecessary: points are already in UTM.
    # Store lon/lat as well so either coordinate pair is accepted. UTM is preferred.
    frame = pd.DataFrame(
        {
            "utm_e": flat_x,
            "utm_n": flat_y,
            "TMP2m": 268.0 + (flat_x - flat_x.min()) / 50.0,
            "TAVG": -4.0 + (flat_y - flat_y.min()) / 80.0,
            "RH2m": np.full(flat_x.shape, 62.0),
            "WSPD10": 1.5 + (flat_x - flat_x.min()) / 200.0,
            "WEASD": 120.0 + (flat_y - flat_y.min()) / 5.0,
            "SNOD": 0.35 + (flat_y - flat_y.min()) / 2000.0,
            "DSWRF_inst": np.zeros(flat_x.shape),
        }
    )
    frame.to_csv(grids / "hrrr" / f"{clear_day:%Y%m%d}.csv", index=False)

    out = tmp_path / "maps"
    report = run_maps(
        ROOT,
        cfg,
        grids,
        years=[2021],
        out_dir=out,
        n_estimators=8,
    )
    info = report["years"]["2021"]
    assert info["status"] == "written", info
    assert info["representative_day"] == "2021-04-21"
    assert "DSWRF_inst" not in info["features"]
    assert "midnight" in info["dswrf"]
    assert info["training_mode"] == "pooled_station_acquisitions"
    assert info["ndsi_cells_filled_from_gaps_under_3_days"] == 0
    sidecar = json.loads((out / "WY2021" / "reconstruction.json").read_text())
    assert sidecar["ndsi_is_daily"] is False
    assert "2021-04-21" in sidecar["available_composite_dates"]
    assert sidecar["manuscript_station_scores_unchanged"] is True
    assert "Mary O'Flaherty's map code was not recovered" in sidecar["label"]

    with rasterio.open(out / "WY2021" / "swe_ensemble_mean.tif") as handle:
        swe = handle.read(1, masked=True)
        assert handle.crs.to_epsg() == 32612
        assert abs(abs(handle.res[0]) - 30) < 0.1
    assert np.ma.is_masked(swe[0, 0]) or not np.isfinite(swe[0, 0])
    finite = np.asarray(swe.filled(np.nan), dtype=float)
    finite = finite[np.isfinite(finite)]
    assert finite.size == 63
    assert finite.min() >= 0.0
    assert finite.max() > 0.0
    with rasterio.open(out / "WY2021" / "depth_ensemble_mean.tif") as handle:
        depth = handle.read(1, masked=True)
    depth_values = np.asarray(depth.filled(np.nan), dtype=float)
    assert np.isfinite(depth_values).sum() == 63
    assert np.nanmin(depth_values) >= 0.0
    assert _hashes(ROOT / "outputs" / "tables") == before
