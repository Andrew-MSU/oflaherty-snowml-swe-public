# Snowpack ML for the Absaroka–Beartooth Wilderness

Reproducible station-level SWE (mm) and snow depth (m) for the manuscript by Mary K. O'Flaherty and Andrew K. Laskowski (Montana State University).

On 11 December 2026 the manuscript was pointed at this pipeline. The 28.24 mm / R² 0.979 figure in the thesis-edit notes was not reproduced from any code or file we have, and it is not used as a validation result. The numbers in `outputs/tables/SUMMARY.md` are the ones this repository computes.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make test
make reproduce
```

`make reproduce` runs `python -m snowml run --all`: check the raw-file manifest, audit the stations, build the station-day table, fit XGBoost, LightGBM, and CatBoost, write the tables, and draw the figures. The random seed is 42.

A conda environment with the same pins is `environment.yml` (Python 3.12.5, the build printed by Mary's notebook). This repository was executed on Python 3.12.3 with those package versions. The thesis text named older builds of the tree libraries; the pins follow the notebook session, not that paragraph.

## What is modeled

Each row is one SNOTEL station on one day in water years 2020–2024, which is the period the HRRR extract covers.

Targets, after the unit fix:

- SWE (mm) = SNOTEL `WTEQ` (inches) × 25.4
- snow depth (m) = SNOTEL `SNWD` (inches) × 0.0254

The archived files really are in inches. AWDB reports `storedUnitCode = in`, and the Box Canyon and White Mill files match the live API values cited in `docs/BOX_CANYON_SANITY.md`. Mary's notebook renamed `WTEQ` to `SWE` and did not convert it.

Three scores are always reported side by side:

| Predictors | What a reviewer should conclude |
| --- | --- |
| Raw HRRR `WEASD` or `SNOD`, no ML | The atmospheric model's own snow field |
| Ensemble **with** HRRR snow (`WEASD`, `SNOD`) plus meteorology, terrain, and seasonality | Bias correction of HRRR snow |
| Ensemble **without** HRRR snow | Prediction from meteorology, terrain, and seasonality only |

Meteorology is HRRR `TMP2m`, `TAVG`, `RH2m`, and `WSPD10`. Terrain is NRCS elevation, DEM slope, and sin/cos of DEM aspect. Seasonality is sin/cos of day of year. Station latitude and longitude are included in both ensembles. `DSWRF_inst` is on the extract and is not a predictor: the HRRR sample is local midnight, so instantaneous shortwave is zero on 99.9% of rows.

NDSI is not a predictor. The station samples we have are mostly masked, and there is no filled WY2024 raster. See `gee/README.md`.

The ensemble is the unweighted mean of XGBoost, LightGBM, and CatBoost. Uncertainty is the standard deviation of those three predictions, not a calibrated interval. Hyperparameters are fixed in `config/config.yml` (400 trees, learning rate 0.05, depth 6, subsample 0.8) and were not tuned on the test folds. LightGBM subsample is applied with `bagging_freq=1`. CatBoost subsample is applied with `bootstrap_type=Bernoulli`. The notebook set subsample without those switches, so the values were ignored.

One HRRR analysis, 2019-11-09, has multi-metre snow depth and about 0 mm SWE at eight stations. Those rows are removed before fitting and scoring. The rule is `hrrr_qc` in the config.

## Validation

| Scheme | Class | What is held out |
| --- | --- | --- |
| Random 5-fold, seed 42 | Internal, optimistic | Random station-days. Adjacent days from the same station occur in train and test. |
| Leave-one-station-out | External | One entire station |
| Leave-one-year-out | External, not prospective | One water year. Other years, including later ones, stay in train. |
| Temporal holdout | External, prospective | Train WY2020–2023, test WY2024 |

In-sample fit is not reported. Annual peaks are the maximum daily value in the water year. The predicted peak and the observed peak do not have to fall on the same day.

Both station lists are scored. **Nine** is every archived pillow, including Cole Creek. **Eight** drops Cole Creek, which is what thesis Table 1 says and not what Figure 9 drew. Figures use the nine-station set. Tables report both. Details are in `docs/STATION_AUDIT.md`.

## Reproducibility

- Seed 42 is set for NumPy and for each tree library (`random_state` / `random_seed`, plus LightGBM bagging seeds).
- `make reproduce` exports `PYTHONHASHSEED=42`.
- `config/data_manifest.csv` is checked before training. A changed raw file stops the run.
- Package versions are written to `outputs/tables/run_metadata.json`.
- Tests cover the inch conversion, the LOSO / LOYO / temporal leakage rules, and repeated fits with the same seed.

```bash
make test
```

## Raw data and how to download it again

The committed files under `data/raw/` are enough for `make reproduce`. Provenance and checksums are in `config/data_manifest.csv` and `data/README.md`. Metric and data decisions that a rerun depends on are in `docs/AUDIT_SUMMARY.md`, `docs/STATION_AUDIT.md`, and `docs/BOX_CANYON_SANITY.md`.

SNOTEL. The working downloader is `src/snowml/data/download_snotel.py`. The archival R script is `src/snowml/data/UpdatedSNOTEL.R` (placeholders are comments, so that file is not valid R as saved). Both talk to the USDA AWDB REST API, which needs no key. The Python command refuses to overwrite the archived CSVs unless you pass `--force`:

```bash
python -m snowml download snotel --force
```

It keeps the AWDB row stamped 00:00, which is what the R script kept after parsing timestamps as UTC. HRRR rows are the 07:00 UTC analysis (midnight Mountain Standard Time). The modeling table joins on the calendar date. Those two clocks differ by seven hours. Daily SWE moves little in that gap, and the archived extracts do not carry an hour.

HRRR. `python -m snowml download hrrr` prints the plan: 1,827 analyses at 07:00 UTC from 2019-10-01 through 2024-09-30, longitude −112 to −108.5, latitude 44.5 to 46.0. Fetching GRIB needs the optional `download` extra (`herbie-data`, `cfgrib`) and is not part of `make reproduce`. The station extract and the list of source filenames (`data/raw/manifests/daily_file_manifest.txt`) are the files this run uses.

Sentinel-2 NDSI. Run the scripts in `gee/` in the Earth Engine Code Editor, then export GeoTIFFs to Drive. This repository does not ship the rasters. The product is a five-day median composite, not a daily NDSI field. Dates that exist are listed in `config/ndsi_composite_dates.txt`.

Terrain. Slope and aspect at the stations were derived from the Absaroka DEM with Horn's method during the Dec 9 audit. The 279 MB slope and aspect rasters are not included. Surveyed NRCS elevation, not the DEM cell, is the elevation predictor.

## Layout

```
config/          stations, YAML, SHA-256 manifest
gee/             Mary's Earth Engine scripts
src/snowml/      units, features, models, splits, figures, CLI
src/snowml/data/ SNOTEL downloader and the archival R script
data/raw/        station-level inputs (committed)
data/processed/  station-day table (built, not committed)
outputs/tables/  metrics, SUMMARY.md
outputs/figures/ PNG and PDF
outputs/predictions/  out-of-fold predictions (built, not committed)
tests/
docs/            audit summary, station audit, Box Canyon check, map reconstruction
notebooks/       archived Masters_ML.ipynb
```

30 m maps are a separate reconstruction from the thesis text. Mary's map code was not recovered. `python -m snowml map --grids-root <directory>` reads a DEM, slope, aspect, five-day NDSI composites, and daily HRRR grids when those files are supplied. If a required grid is absent the command names it and writes no GeoTIFF. It does not rerun the station scores. See `docs/MAP_RECONSTRUCTION.md`.

## Citation

Cite this archive using `CITATION.cff`. The Zenodo DOI will be added after the GitHub release is archived.

Mary K. O'Flaherty and Andrew K. Laskowski. Station-level SWE and snow-depth ensemble for the Absaroka–Beartooth Wilderness. Zenodo. DOI pending.

The archived SNOTEL, Earth Engine, and notebook files remain Mary's, with the headers they carried.
