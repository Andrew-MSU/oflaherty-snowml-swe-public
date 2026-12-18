# Earth Engine scripts

These are Mary's scripts, copied unchanged from her GitHub repositories.

- `snow_ndsi.js` is `GEE/SnowNDSI`. It builds one median NDSI image for a short date window over a small AOI and exports a 30 m GeoTIFF.
- `ndsi_5day_export.js` is `OFlaherty_RemoteSensing_Masters/GEE_5_Day_Return`. It walks a date range in 5-day steps, masks `MSK_CLDPRB` above 5, computes NDSI as `(B3 − B11) / (B3 + B11)` on `COPERNICUS/S2_SR`, and exports a median GeoTIFF per window. The AOI line (`[-112, 44.5, -108.5, 46]`) and the start and end dates are commented out in the original. Set those in the Code Editor before running. The script calls `getInfo()` inside the loop, so run it for a month at a time rather than the full record.

## How to run

1. Open [the Earth Engine Code Editor](https://code.earthengine.google.com/) with an account that can export to Google Drive.
2. Paste one script, set the AOI and dates, and run it.
3. Start the exports from the Tasks tab. Files land in Drive (`NDSI_Exports` for the 5-day script).
4. Station samples, not the GeoTIFFs, are what this repository stores: `data/raw/ndsi/ndsi_at_stations.csv`. Those samples are mostly masked and are not model features. A filled NDSI table would have to be joined in `snowml.features` before it could be used.

`make reproduce` does not call Earth Engine.

The five-day script is batched by month because `getInfo()` runs inside the loop. The composite itself is a five-day median of whatever Sentinel-2 scenes fall in the window after the cloud filter, not a daily NDSI series. At the equator the sister satellites revisit about every five days; the thesis notes the revisit is more frequent at higher latitudes, so a window can contain more than one scene, one scene, or none. Windows with no scene that passes the filter are absent from the export. The archived names run from 2019-10-01 through 2023-08-16, mostly every five days, with longer gaps, and none in water year 2024. The map command uses those composite dates and does not spread one composite across the other days in its window.
