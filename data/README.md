# Data

`data/raw/` is the station-level extract needed to reproduce the manuscript metrics. Checksums are in `config/data_manifest.csv`.

| Path | What it is |
| --- | --- |
| `raw/snotel/` | Nine midnight SNOTEL files, WY2004–WY2024 (1 Oct 2003 through 30 Sep 2024). `WTEQ` and `SNWD` are inches. |
| `raw/hrrr/hrrr_at_snotel_alldays.csv` | Nearest HRRR grid point, one row per station per day, WY2020–WY2024. `WEASD` is mm, `SNOD` is m, `TMP2m` is K. |
| `raw/terrain/` | DEM elevation and Horn slope/aspect at the nine stations. |
| `raw/ndsi/ndsi_at_stations.csv` | Sparse Sentinel-2 NDSI samples. Not a model feature. |
| `raw/manifests/daily_file_manifest.txt` | Names of the daily HRRR tables that were sampled. Those tables are not in the repo. |
| `raw/stations_drive.csv` | The rounded lat/lon list archived with the notebook. The model uses `config/stations.csv` (NRCS coordinates). |

`data/processed/` and `data/interim/` are created by `make reproduce` and are not committed.

Download steps, if you need to rebuild rather than reuse these files, are in the repository README.
