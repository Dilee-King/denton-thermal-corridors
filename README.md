# Monthly air temperature mapping from personal weather stations

Estimate monthly mean near-surface air temperature (°C) from personal weather station observations and gridded environmental predictors. The Python workflow combines station quality checks, XGBoost and ordinary kriging to produce one GeoTIFF per month.

Start with the [input data and setup guide](air_temperature/README.md). Copy the [configuration template](air_temperature/config.example.yaml) to `config.yaml` in this directory and set your study period, time zone and file paths.

```sh
python -m pip install -r requirements.txt
python air_temperature/prepare_stations.py --config config.yaml
python air_temperature/reconstruct.py --config config.yaml
```
