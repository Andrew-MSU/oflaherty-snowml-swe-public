# Station audit: nine pillows and eight

The thesis does not use one station list. Chapter text says nine stations were selected, Table 1 drops Cole Creek, and Figure 9 draws Cole Creek. This repository scores both lists from the same feature table.

## Nine and eight

The nine-station set is every archived midnight file. The eight-station set drops Cole Creek (`in_eight = false` in `config/stations.csv`). Cole Creek has **432** missing snow-depth days in the 2003–2024 file and **432** in WY2020–2024. Its SWE column is complete. Depth metrics for the nine-station set simply omit those missing days. SWE metrics include Cole Creek.

Primary figures use the nine-station set because that is the archived network and the set drawn in the thesis figure. Every summary table also reports the eight-station set.

| Station | In the eight | Days | SWE missing | Depth missing | Depth missing WY2020–24 | Max SWE (in) | Max SWE (mm) | Max depth (in) | Max depth (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Box Canyon | yes | 7671 | 0 | 1 | 0 | 17.8 | 452.1 | 56.0 | 1.42 |
| Burnt Mountain | yes | 7671 | 0 | 0 | 0 | 11.9 | 302.3 | 54.0 | 1.37 |
| Cole Creek | no | 7671 | 0 | 432 | 432 | 26.7 | 678.2 | 91.0 | 2.31 |
| East Boulder | yes | 7671 | 1723 | 1724 | 0 | 10.5 | 266.7 | 53.0 | 1.35 |
| Fisher Creek | yes | 7671 | 0 | 0 | 0 | 57.2 | 1452.9 | 159.0 | 4.04 |
| Monument Peak | yes | 7671 | 0 | 0 | 0 | 35.7 | 906.8 | 107.0 | 2.72 |
| Northeast Entrance | yes | 7671 | 0 | 0 | 0 | 17.4 | 442.0 | 56.0 | 1.42 |
| Placer Basin | yes | 7671 | 0 | 1 | 0 | 34.1 | 866.1 | 107.0 | 2.72 |
| White Mill | yes | 7671 | 0 | 0 | 0 | 45.7 | 1160.8 | 126.0 | 3.20 |

## Units

`WTEQ` and `SNWD` in the archived CSVs are inches. The model targets are `swe_mm = WTEQ × 25.4` and `depth_m = SNWD × 0.0254`. Every station's maximum WTEQ is below 80 inches and every maximum SNWD is below 250 inches, which is the inch range for these pillows and not the millimetre range. AWDB `storedUnitCode` for WTEQ and SNWD is `in`. The archived White Mill and Box Canyon values cited in `docs/BOX_CANYON_SANITY.md` match the API.

HRRR `WEASD` is left in kg m-2 (mm). HRRR `SNOD` is left in metres. Max WEASD on the station extract is 220.3 mm, far below the SNOTEL peaks in the table above. That gap is HRRR snow bias, which is why the raw HRRR baseline is reported separately from the ensembles.

## HRRR snow-depth glitch

8 station-days have SNOD ≥ 2 m and WEASD ≤ 20 mm, all on 2019-11-09. Those depths are not snow. They are removed before training, scoring, and the raw depth baseline. The rule is in `config/config.yml` under `hrrr_qc`.

## Predictors that were not used

Instantaneous downward shortwave (`DSWRF_inst`) is zero on 99.9% of the midnight HRRR rows (maximum 2 W m-2). It is stored on the feature table and excluded from every model.

`TAVG` (°C) and `TMP2m` (K) describe the same temperature (correlation of TAVG with TMP2m − 273.15 is 1.000). Both are kept because both are on Mary's HRRR extract. They are collinear; trees will split on one of them.

NDSI station samples in `data/raw/ndsi/ndsi_at_stations.csv` are not model features. The Dec 9 audit found about 91% of sampled pixels masked and no filled WY2024 raster. Inventing an NDSI feature from that file would add a mostly empty column.

## Elevation

`elev_m` is the NRCS station elevation in feet converted by ×0.3048. `dem_elev_m`, slope, and aspect come from the Absaroka DEM sample (Horn slope and aspect). Northeast Entrance differs by about 100 m between the surveyed pillow and the DEM cell, so the model uses the surveyed elevation. Slope and aspect still come from the DEM, because NRCS does not publish them. Both numbers are constant at a station. Under leave-one-station-out they do not identify the held-out pillow by a category code, but they do let the model extrapolate from similar terrain.
