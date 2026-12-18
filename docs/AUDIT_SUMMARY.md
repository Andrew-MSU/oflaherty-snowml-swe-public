# Audit summary

This note records the data and metric decisions needed to reproduce the station-level pipeline. The numbers to cite are the ones `make reproduce` writes to `outputs/tables/SUMMARY.md`.

## Figures that are not results of this repository

A thesis-edit note reported SWE validation RMSE of 28.24 mm and R² of 0.979, and snow-depth RMSE of 0.118 m and R² of 0.962. Those figures were not recovered from the code or the files archived here, and they are not validation results. A separate thesis sentence gave yearly SWE error of roughly 150–250 mm. This repository does not adopt that sentence. In-sample fit is not reported.

## Decisions that change a reported number

- SNOTEL `WTEQ` and `SNWD` in `data/raw/snotel/` are inches. Targets are `swe_mm = WTEQ × 25.4` and `depth_m = SNWD × 0.0254`. AWDB `storedUnitCode` for both elements is `in`. The archived notebook renamed `WTEQ` to `SWE` and did not convert it. See `notebooks/README.md`.
- Nine stations include Cole Creek. Eight stations drop it. Figures use the nine-station set. Both sets are in the summary tables. Completeness, the inch check, the 2019-11-09 HRRR snow-depth glitch, and the unused predictors are in `docs/STATION_AUDIT.md`.
- The archived Box Canyon file is AWDB triplet 363:MT:SNTL at the Absaroka–Beartooth pillow. The check against the live API and against the other pillows is in `docs/BOX_CANYON_SANITY.md`.
- Three scores are always reported together: raw HRRR `WEASD` or `SNOD`, the ensemble with HRRR snow as predictors, and the ensemble without HRRR snow. Meteorology, terrain, seasonality, and station coordinates are described in the repository README.
- NDSI station samples in `data/raw/ndsi/ndsi_at_stations.csv` are mostly masked, and there is no filled water-year 2024 raster. NDSI is not a model feature. The Earth Engine scripts in `gee/` can export GeoTIFFs, and `make reproduce` does not call Earth Engine.
- Random 5-fold CV (seed 42) is internal: adjacent days from the same station occur in train and test. Leave-one-station-out, leave-one-year-out, and the water-year 2024 holdout (train 2020–2023) are external. Leave-one-year-out is not prospective, because later years stay in train when an earlier year is held out.
- Hyperparameters are fixed in `config/config.yml` (400 trees, learning rate 0.05, depth 6, subsample 0.8) and were not tuned on the test folds. LightGBM subsample uses `bagging_freq=1`. CatBoost subsample uses `bootstrap_type=Bernoulli`.
- SNOTEL rows are the AWDB observation stamped 00:00 UTC. HRRR rows are the 07:00 UTC analysis (midnight Mountain Standard Time). The modeling table joins on the calendar date.
- `DSWRF_inst` is excluded. On the midnight extract it is zero on 99.9% of rows.
- Package pins follow the notebook session in `environment.yml` and `pyproject.toml` (Python 3.12, XGBoost 2.1.4, LightGBM 4.6.0, CatBoost 1.2.7, scikit-learn 1.5.1). The thesis text named older builds of the tree libraries. This run follows the pins.
- `config/data_manifest.csv` is checked before training. A changed raw file stops the run. Seed 42 is set for NumPy and for each tree library.

## What is not in this repository

The committed station extracts under `data/raw/` are enough for `make reproduce`. The repository does not include HRRR GRIB files or the daily HRRR grids (only the station extract and `data/raw/manifests/daily_file_manifest.txt`), Sentinel-2 GeoTIFFs, or the DEM and the slope and aspect rasters. Slope and aspect at the nine stations were derived from the Absaroka DEM with Horn's method. Surveyed NRCS elevation, not the DEM cell, is the elevation predictor.

30 m maps are a separate command, `python -m snowml map`. It does not rerun the station scores. The representative-day rule and the grids it requires are in `docs/MAP_RECONSTRUCTION.md`. If a required grid is absent, the command names it and writes no GeoTIFF.

`notebooks/Masters_ML.ipynb` is the archived ensemble recipe. It has no saved outputs, and its path settings are placeholders. It is not the entry point for the tables in `outputs/tables/`.
