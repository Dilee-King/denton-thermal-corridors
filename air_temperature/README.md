# Mapping Monthly Mean Air Temperature from Personal Weather Station Observations

## Overview

This Python workflow maps monthly mean near-surface air temperature (°C) from personal weather station (PWS) observations and gridded environmental predictors. It screens observations, fits an XGBoost temperature trend, and uses ordinary kriging of the residuals to supply a spatial predictor for the final XGBoost model.

Each output GeoTIFF inherits the projection, extent and pixel size of the predictor grid. Each month, the workflow selects the XGBoost configuration with the lowest pooled RMSE across spatial folds. Use separate validation data to assess accuracy in your study area.

## Input data

Supply these files locally. The example configuration uses the following layout.

```text
config.yaml
data/
  stations.csv
  observations/<station_id>/*.csv
  predictors/predictors_YYYY-MM.tif
```

- **Stations** — One row per `station_id` with WGS84 `latitude` and `longitude` in decimal degrees. All stations must fall inside the grid. IDs in the same cell form a site group. To supply your own groups, include `site_group` for every station and keep IDs in the same cell together.
- **Observations** — Provide `timestamp_utc` (UTC) and `temperature_C` (°C) for each reading, for example from the [Weather Underground PWS network](https://www.wunderground.com/pws/overview). Within each 15-minute interval, the script takes the earliest finite reading with the lowest `source_priority` (optional, 1–4, default 1). Include the month before and after the study period when available for continuity checks.
- **Predictors** — Prepare one aligned, eight-band GeoTIFF per month. Use a north-up projected grid with square pixels and horizontal units in metres. Set the band descriptions exactly as shown, in this order.

| Band | GeoTIFF description | Values |
|---:|---|---|
| 1 | `elevation_m` | Elevation in metres |
| 2 | `building_fraction` | Building cover, 0–1 |
| 3 | `impervious_fraction` | Impervious cover, 0–1 |
| 4 | `tree_canopy_fraction` | Tree canopy cover, 0–1 |
| 5 | `water_fraction` | Water cover, 0–1 |
| 6 | `distance_to_water_m` | Distance to water in metres |
| 7 | `nirv` | Monthly near-infrared reflectance of vegetation, unitless |
| 8 | `ecostress_lst_norm_C` | Monthly ECOSTRESS land surface temperature normalized to a common overpass time, °C |

Mark missing values with NoData or NaN. Bands 1–6 must be present at eligible stations. Cells with missing static predictors receive NoData. Keep bands 7–8 in place even when missing. The model uses available satellite predictors and falls back to the model without satellite inputs if the matching subset has too few observations.

## Configuration

Copy [config.example.yaml](config.example.yaml) to `config.yaml` in the repository root. Set the inclusive start and end months (`YYYY-MM`), the local IANA time zone and the input and output paths. Relative paths resolve from the folder containing your configuration file.

Leave `study.bounds` empty (`null`) to use the full raster. If the last row or column represents partial cells, supply `[west, south, east, north]` in grid coordinates. The west and north edges must match the raster.

The defaults use 5,000 m spatial blocks, three folds and a random seed of `42`. Adjust `spatial_block_m`, `inner_folds` (at least three) and `random_seed` under `model`. Keep the same seed when repeating an analysis because it affects spatial fold assignments. Each training subset needs at least 25 screened station records and enough distinct locations to fit a variogram. With three folds, this minimum applies within each individual fold.

## Usage

Run from the repository root. The workflow was tested with Python 3.13.

```sh
python -m pip install -r requirements.txt
python air_temperature/prepare_stations.py --config config.yaml
python air_temperature/reconstruct.py --config config.yaml
```

1. Station preparation keeps months with at least 65% of expected quarter-hour intervals and coverage of all 24 local hours. It weights the 24 hourly means equally and writes station tables under `output/stations/`.
2. Reconstruction writes `output/AT_YYYY-MM.tif` for each configured month. To process a subset, append `--months YYYY-MM` with one or more actual month labels to the last command.

Rerun station preparation after changing observations, the roster, the study period, the time zone, the grid or the block size. Use a separate output folder to keep results from different runs.
