# Box Canyon sanity check

The archived `box_canyon_hourly_midnight_2003_2024.csv` is the Absaroka–Beartooth SNOTEL pillow, AWDB triplet **363:MT:SNTL**.

## Direct match to AWDB

Queried 2026-12-11, the AWDB station catalogue lists two Box Canyon, Montana records at the same ridge: snow course `10D31:MT:SNOW` and SNOTEL `363:MT:SNTL` (45.27178, -110.24899, 6,720 ft). That is the point in `stations.csv` (45.27, -110.25). It is not triplet 836 and not the coordinates 46.14, -114.51 used by the unrelated `masterfile (1).R` avalanche workflow. Those coordinates are **345 km** from 363:MT:SNTL.

The archived file matches the AWDB hourly value stamped 2024-01-15 00:00 for 363:MT:SNTL: **WTEQ 2.2 inches, SNWD 10 inches**. The element metadata on that response has `storedUnitCode = in`. White Mill (862:MT:SNTL) matches the same way on 2024-01-01 (WTEQ 5.8 in). That value match identifies the file as station 363.

The nearest HRRR grid point stored with these rows is within **1.35 km** of the NRCS coordinates (median offset 0.89 km). The join was made at the Absaroka site.

## Correlation screen against the other eight pillows

Daily SWE from the full 2003–2024 midnight files. The seasonal cycle is removed by subtracting each station's mean on that day of year. Pearson correlations use pairwise complete days (at least 300 overlapping days).

| Station | Median r, daily SWE | Median r, DOY anomaly | Median r, Dec–Mar anomaly |
| --- | ---: | ---: | ---: |
| Box Canyon | 0.75 | 0.59 | 0.75 |
| Burnt Mountain | 0.62 | 0.41 | 0.56 |
| Cole Creek | 0.73 | 0.40 | 0.44 |
| East Boulder | 0.65 | 0.37 | 0.50 |
| Fisher Creek | 0.76 | 0.54 | 0.76 |
| Monument Peak | 0.84 | 0.64 | 0.83 |
| Northeast Entrance | 0.75 | 0.61 | 0.75 |
| Placer Basin | 0.83 | 0.66 | 0.76 |
| White Mill | 0.80 | 0.57 | 0.75 |

Box Canyon's nearest station is **Monument Peak**, 6.1 km away. Their day-of-year anomaly correlation is **0.64** (n = 7,671). The median of all unique anomaly pairs is the reference for "a stronger pair": this neighbor pair is at or above that median.

The highest anomaly correlation in the network is 0.92, so no two files are duplicates of each other.

Mean annual peak SWE at Box Canyon is 267 mm. A linear fit of mean peak SWE to NRCS elevation on the other eight stations (r = 0.90) predicts Box Canyon within **+28 mm**. Median bulk density (SWE / depth on days with SWE > 5 mm and depth > 0.05 m), in g cm-3: box_canyon 0.25, burnt_mountain 0.24, cole_creek 0.27, east_boulder 0.25, fisher_creek 0.30, monument_peak 0.27, northeast_entrance 0.24, placer_basin 0.26, white_mill 0.29.

## What the check supports

Box Canyon's median pairwise anomaly correlation is 0.59 (other stations 0.37–0.66). That is within 0.10 of the lowest other station, and its nearest neighbor is one of the stronger anomaly pairs, so the series behaves like the Absaroka–Beartooth network. The archived file matches AWDB 363:MT:SNTL at 45.272, -110.249 (2024-01-15 WTEQ 2.2 in, SNWD 10 in), 345 km from the unrelated Twin Lakes coordinates in masterfile (1).R.

The correlation screen cannot by itself prove a triplet, because other Montana snow pillows share the same winter. The AWDB value match is the identity evidence. The correlation screen answers the separate question of whether the series is grossly unlike its neighbors. It is not. The manuscript runs therefore keep Box Canyon in both the nine-station and the eight-station sets.
