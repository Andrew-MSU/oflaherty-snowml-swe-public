# 30 m SWE and snow-depth maps

This is a reconstruction from Mary K. O'Flaherty's December 2025 thesis, *Advanced Machine Learning Applications for Snowpack and SWE Prediction in the Absaroka–Beartooth Wilderness, Montana*. Her map-generation code was not in the archived repositories. The thesis text is the specification. An improvement is acceptable where it is technically justified. Improvements are labeled below. They do not change the station-level scores or the committed files in `outputs/tables`.

`make reproduce` does not run this step.

## What the thesis specifies

Checked against the thesis text:

- Predicted SWE and snow depth are 30 m maps across the Absaroka–Beartooth region (abstract; Chapter 5, Figures 4 and 5).
- Each water-year map is one day. The day is the closest cloud-free Sentinel-2 acquisition, typically during peak accumulation. It is not a seasonal or monthly mean (Chapter 5).
- Sentinel-2 NDSI is a five-day median composite from Google Earth Engine (`COPERNICUS/S2_SR`, NDSI = (B3 − B11) / (B3 + B11), scenes under 10% cloud, `MSK_CLDPRB` mask). The script in `gee/ndsi_5day_export.js` is run a month at a time because it calls `getInfo()` inside the loop. The composite step is five days (Chapter 3; the script header).
- The sister-satellite revisit is about five days at the equator and more frequent at higher latitudes (Chapter 3). A five-day window can therefore hold more than one scene, one scene, or none. The export is one GeoTIFF per window that had at least one scene after the cloud filter, not a daily NDSI field.
- Raster predictors are resampled to 30 m and aligned to the DEM in UTM Zone 12N (EPSG:32612). Bilinear resampling for continuous variables. Nearest neighbor for categorical layers (Chapter 4).
- Predictors named for the annual training data are NDSI, TMP2m, RH2m, DSWRF_inst, WSPD10, elevation, slope, and aspect (Chapter 4). TAVG is named with TMP2m as a thermal control (Chapters 3 and 4). WEASD and SNOD are the HRRR snow fields (Chapters 3 and 6). Chapter 5 also lists NDSI_filled, elevation, SNOD, WEASD, TMP2m, RH2m, WSPD10, TAVG, slope, and aspect.
- The ensemble is the equal-weight mean of XGBoost, LightGBM, and CatBoost. Pixel-wise standard deviation among the three models is the uncertainty (Chapter 4).
- Historical maps are WY2020–WY2024. WY2025–WY2029 use the same representative-day framework with PRISM temperature and precipitation in place of HRRR (Chapters 4 and 5). This reconstruction does not invent those PRISM fields.
- Missing NDSI is described as `NDSI_filled` from adjacent clear-sky composites by a nearest-pixel analysis (Chapter 3). A separate quality-control sentence linearly interpolates gaps shorter than three days and drops longer gaps (Chapter 4).

One thesis sentence calls SNOD millimetres. The HRRR extract in this repository, and the GRIB convention, store SNOD in metres. The map keeps metres unless a supplied grid's 95th percentile is above 20, in which case it is treated as millimetres, divided by 1000, and the conversion is written into the run record.

## NDSI dates that actually exist

`config/ndsi_composite_dates.txt` is the list of archived GeoTIFF names. The rasters are not in this repository.

| | |
| --- | --- |
| Files | 178 |
| First | 2019-10-01 |
| Last | 2023-08-16 |
| Shortest step | 5 days |
| Longer gaps | yes (up to 36 days) |
| WY2020 | 49 composites |
| WY2021 | 49 |
| WY2022 | 46 |
| WY2023 | 34, through 2023-08-16 |
| WY2024 | none |

The map command records the composite dates it was given. It does not copy a composite onto the other days in its window, and it does not invent a date between two composites.

The Chapter 4 three-day interpolation does not apply to this archive: every successive pair is at least five days apart. WY2024 starts on 2023-10-01, 46 days after the last composite. That gap is not filled. No other NDSI method is substituted. If a WY2024 GeoTIFF is supplied later, the command will use it.

## Representative day

For each water year the peak date is the lower median of the eight Table 1 stations' dates of maximum SWE. Cole Creek is excluded, as in Table 1. The mapped day is the composite in that water year whose valid-pixel fraction on the DEM is at least 0.50 (configurable) and which is closest to that peak. A cloudier composite that is closer to the peak is not used.

The 0.50 fraction is an assumption. The thesis says "cloud-free" and does not give a number. The Earth Engine scene filter is cloudy-pixel percentage under 10, which is not the same as the fraction of valid pixels in the composite.

Before that cloud test, the lower-median peak and the closest archived composite are:

| Water year | Lower-median peak SWE date | Closest archived composite | Days apart |
| --- | --- | --- | --- |
| 2020 | 2020-04-16 | 2020-04-16 | 0 |
| 2021 | 2021-04-24 | 2021-04-21 | 3 |
| 2022 | 2022-04-24 | 2022-04-21 | 3 |
| 2023 | 2023-04-06 | 2023-04-06 | 0 |
| 2024 | 2024-04-01 | none | — |

The cloud-free test can move the chosen day, or block the year, once the GeoTIFF is read. Those peak dates are not themselves a map.

## Radiation

The thesis aligns HRRR to the nearest preceding analysis hour of the midnight local SNOTEL observation (Chapters 3 and 4). In this repository that hour is 07:00 UTC. `DSWRF_inst` is instantaneous downward shortwave at that hour. On the station extract it is zero on all but 9 of 16,443 rows, and the maximum is 2 W/m².

The map command still requires the column, so a missing radiation field is named rather than skipped quietly. When the representative-day values stay under 5 W/m², the field is left out of the fit. Slope and aspect remain the terrain controls on exposure. A grid that varies is still left out when the station training rows are the midnight zeros, because the model would be applied to a feature it did not see. No noon or daily-mean radiation product is synthesized. The run record states which of these happened.

## What the command does

```bash
pip install -e ".[maps]"
python -m snowml map --grids-root /path/to/grids
```

Expected layout under `--grids-root`:

```
dem.tif or "absaroka_dem (1).tif"     # alignment grid; resampled to 30 m EPSG:32612 if needed
slope.tif or Slope_absaro.tif
aspect.tif or Aspect_absaro.tif
ndsi/NDSI_YYYY_MM_DD.tif              # five-day composite, window-start date
hrrr/YYYYMMDD.csv                     # or midnight_snapshot_points_latlon_utm12_YYYYMMDD__30mWyYYYY.csv
                                      # or one GeoTIFF per variable: hrrr/TMP2m_YYYYMMDD.tif, ...
```

Continuous fields (NDSI, temperature, humidity, wind, radiation, WEASD, SNOD, elevation, slope) are bilinear. Aspect is nearest-neighbor, then sine and cosine. HRRR point tables are bilinearly interpolated, and cells the bilinear step leaves empty are nearest-neighbor filled, which is the Chapter 3 missing-value rule. A table with fewer than 100 locations is rejected. The nine-station file `data/raw/hrrr/hrrr_at_snotel_alldays.csv` cannot be turned into a map.

Outputs, per water year that succeeds: `swe_ensemble_mean.tif`, `swe_ensemble_std.tif`, `depth_ensemble_mean.tif`, `depth_ensemble_std.tif`, and `reconstruction.json`. SWE is millimetres. Snow depth is metres. Uncertainty is the sample standard deviation of the three unclipped predictions (ddof=1), the same definition as the station ensemble. The written mean is clipped at zero. Pixels without NDSI stay nodata.

The default training pool is every station-acquisition row in water years that have a composite, eight stations, NDSI sampled only on the composite date. `--per-year` fits only that water year, which is what the thesis describes. Fewer than 40 paired rows writes no map.

Hyperparameters are the repository values in `config/config.yml` (400 trees, learning rate 0.05, depth 6, subsample 0.8). They sit inside the thesis search ranges. The randomized search was not recovered and is not rerun.

## Improvements over the thesis method

1. NDSI stays on the composite date. It is not treated as a daily field.
2. The three-day gap fill is implemented and is not widened. On this archive it fills nothing. Masked pixels stay masked.
3. Aspect is sine and cosine after nearest-neighbor resampling, so 0° and 360° are the same direction.
4. Midnight `DSWRF_inst` is read and then left out when it carries no spatial information. No daytime substitute is invented.
5. The default model pools station-acquisition rows across water years that have NDSI. Eight stations and a mostly masked station sample are a weak basis for a separate model each year. `--per-year` restores the thesis split.
6. Sine and cosine of day of year distinguish those acquisition dates. Both are constant on a single map day.
7. Map training uses DEM elevation at the stations (`dem_elev_m`). The station-score models still use surveyed NRCS elevation.
8. `TMP2m` is converted from kelvin to °C when the median is above 100. The station-score table is not rewritten.
9. Predicted SWE and snow depth are clipped at zero. The ensemble spread is computed before that clip.
10. The mapped composite must meet the valid-fraction threshold. A closer cloudy composite is not a silent fallback.

## Where the grids come from

| Input | Where it is | In this repository? |
| --- | --- | --- |
| DEM | `absaroka_dem (1).tif` or `dem.tif`, about 32 MB | No |
| Slope | `Slope_absaro.tif` or `slope.tif`, about 279 MB | No. Station slope/aspect were derived from the DEM and are in `config/stations.csv` |
| Aspect | `Aspect_absaro.tif` or `aspect.tif`, about 279 MB | No |
| NDSI | 178 GeoTIFFs named `NDSI_YYYY_MM_DD.tif`, about 21 GB | Filenames only, in `config/ndsi_composite_dates.txt` |
| HRRR, one day | `midnight_snapshot_points_latlon_utm12_YYYYMMDD__30mWy20xx.csv`, about 5,150 points, 07:00 UTC | The nine-station series is in `data/raw/hrrr/`. `data/raw/manifests/daily_file_manifest.txt` names 457 every-4th-day files, not the full spatial set |
| PRISM | Named in the thesis for WY2025–WY2029 | No. Not invented |

Known by filename: the DEM, slope, and aspect rasters; NDSI from 2019-10-01 through 2023-08-16; HRRR snapshots `20200416`, `20210421`, `20220421`, `20230406`, and `20240401`. The full NDSI archive is not in this repository.

## Can a map be produced for each historical year?

Nothing in the git checkout is a 30 m grid, so this working copy cannot write a map for any year. The command will name the missing DEM, slope, aspect, NDSI, and HRRR inputs.

With the files known to exist:

| Water year | NDSI composites known | HRRR spatial table for the closest peak-season composite | Map from known inputs |
| --- | --- | --- | --- |
| WY2020 | Yes, including 2020-04-16 | Yes, `…20200416__30mWy2020.csv` | Possible once the DEM, slope, aspect, the NDSI GeoTIFFs, and that day's HRRR table are on disk and the chosen composite is cloud-free. Not produced here. |
| WY2021 | Yes, including 2021-04-21 | Yes, `…20210421__30mWy2021.csv` | Same. |
| WY2022 | Yes, including 2022-04-21 | Yes, `…20220421__30mWy2022.csv` | Same. |
| WY2023 | Yes, through 2023-08-16, including 2023-04-06 | Yes, `…20230406__30mWy2023.csv` | Same. Late summer 2023 is gappier; the April composite is in the archive. |
| WY2024 | No GeoTIFF | Yes, `…20240401__30mWy2024.csv` exists, and it is not sufficient | Blocked. The three-day gap fill cannot cross from 2023-08-16 to WY2024. |

The valid-pixel fraction inside each GeoTIFF has not been measured. A year whose composites are all below the cloud-free threshold will be blocked instead of mapped.

## Projection years

WY2025–WY2029 stop with a message that PRISM temperature and precipitation are required and were not invented. No GeoTIFF is written.
