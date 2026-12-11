"""Configuration shared by station preparation and monthly mapping."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yaml


@dataclass(frozen=True)
class Config:
    months: list[str]
    timezone: str
    station_roster: Path
    observations: Path
    predictors: Path
    stations: Path
    output: Path
    spatial_block_m: float = 5000.0
    inner_folds: int = 3
    random_seed: int = 20261122
    bounds: tuple[float, float, float, float] | None = None


def _section(value, name, allowed):
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping for {name}")
    for key in value:
        if key not in allowed:
            raise ValueError(f"Unknown setting in {name}: {key}")
    return value


def _required(section, key, name):
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Provide a nonempty string for {name}.{key}")
    return value.strip()


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def load_config(path):
    """Read a YAML file. Interpret relative paths from the file's directory."""
    path = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    _section(data, "configuration", {"study", "paths", "model"})
    study = _section(data.get("study"), "study", {"start_month", "end_month", "timezone", "bounds"})
    paths = _section(data.get("paths"), "paths", {"station_roster", "observations", "predictors", "output"})
    model = _section(data.get("model", {}), "model", {"spatial_block_m", "inner_folds", "random_seed"})

    start, end = [_required(study, k, "study") for k in ("start_month", "end_month")]
    for month in (start, end):
        if not re.fullmatch(r"(?!0000)[0-9]{4}-(0[1-9]|1[0-2])", month):
            raise ValueError(f"Expected YYYY-MM for each study month, got {month!r}")
    if start > end:
        raise ValueError("study.start_month must be on or before study.end_month")
    months = pd.period_range(start, end, freq="M").astype(str).tolist()
    timezone = _required(study, "timezone", "study")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Expected an IANA time zone in study.timezone, got {timezone!r}") from exc

    bounds = study.get("bounds")
    if bounds is not None:
        if not isinstance(bounds, list) or len(bounds) != 4 or not all(map(_number, bounds)):
            raise ValueError("study.bounds must contain four finite coordinates [west, south, east, north]")
        bounds = tuple(map(float, bounds))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("study.bounds must satisfy west < east and south < north")

    block = model.get("spatial_block_m", Config.spatial_block_m)
    folds = model.get("inner_folds", Config.inner_folds)
    seed = model.get("random_seed", Config.random_seed)
    if not _number(block) or block <= 0:
        raise ValueError("model.spatial_block_m must be a positive distance in meters")
    if type(folds) is not int or folds < 3:
        raise ValueError("model.inner_folds must be an integer of at least 3 for cross-fitting")
    if type(seed) is not int or seed < 0:
        raise ValueError("model.random_seed must be a nonnegative integer")

    def location(key):
        return (path.parent / Path(_required(paths, key, "paths")).expanduser()).resolve()

    output = location("output")
    return Config(months=months, timezone=timezone, station_roster=location("station_roster"),
                  observations=location("observations"), predictors=location("predictors"),
                  stations=output / "stations", output=output, spatial_block_m=float(block),
                  inner_folds=folds, random_seed=seed, bounds=bounds)


def preparation_signature(cfg, grid):
    """Identify the settings and grid used to build the station tables."""
    return {
        "months": cfg.months,
        "timezone": cfg.timezone,
        "spatial_block_m": cfg.spatial_block_m,
        "bounds": list(cfg.bounds) if cfg.bounds is not None else None,
        "shape": list(grid.shape),
        "transform": list(grid.transform),
        "crs": grid.crs.to_string(),
        "roster_sha256": sha256(cfg.station_roster.read_bytes()).hexdigest(),
        "observations": str(cfg.observations),
    }
