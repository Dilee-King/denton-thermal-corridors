# Mapping monthly mean air temperature in Denton, Texas

These scripts produce 100 m maps of monthly mean near-surface air temperature (°C) for Denton and the surrounding region from December 2023 through November 2024. For each month, the mapping model selects its XGBoost configuration by three-fold cross-validation using 5 km spatial blocks. The separate station-group evaluation reported in Table S4 is outside the scope of these scripts.

## Input data

Supply the following inputs locally. The repository contains code only.

- **Station roster** — Use the full regional roster in `roster.csv`, with one row per `station_id` and WGS84 coordinates in `latitude` and `longitude`. To preserve the study's site groups, supply the `site_group` label for each station. Stations in the same 100 m cell must share a label. If the column is omitted, the script groups stations by 100 m cell and the resulting fold assignments may differ from those in the study.
- **Observations** — Place [Weather Underground PWS](https://www.wunderground.com/pws/overview) CSVs in `observations/<station_id>/`. Use `timestamp_utc` and `temperature_C`. Within each 15-minute interval, the lowest optional `source_priority` (1–4, default 1) takes precedence, followed by the earliest valid reading. Include November 2023 and December 2024 where available for continuity checks at the study boundaries.
- **Predictors** — Supply one eight-band GeoTIFF per month in `predictors/`, named `Denton_predictors_YYYY-MM_100m.tif`. Match the band descriptions and order in `FEATURES` and the grid returned by `grid(100)` in [station_grid.py](station_grid.py) (EPSG:32138, 524 rows × 539 columns).

## Usage

Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python air_temperature/prepare_stations.py --roster roster.csv --observations observations --output stations
python air_temperature/reconstruct.py --stations stations --predictors predictors --output maps
```

The first script writes station geometry and monthly station tables to `stations/`. The second writes `maps/Yearly_TA_YYYY-MM_100m.tif` for each month. To map a single month, append `--months 2024-06` to the last command.
