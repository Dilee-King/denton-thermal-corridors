"""Prepare monthly mean air temperature from personal weather station observations.

Input data
----------
Provide the full regional station roster as a CSV with one row per station_id
and WGS84 coordinates in latitude and longitude. Include site_group to use
preassigned station groups. Otherwise, stations are grouped by predictor cell.

Place observation CSVs in <observations>/<station_id>/. Use timestamp_utc for
observation time and temperature_C for air temperature in degrees Celsius.
Within each 15-minute interval, the lowest source_priority (1 to 4, default 1)
takes precedence. Ties are resolved by the earliest valid observation time.

Weather Underground PWS network
https://www.wunderground.com/pws/overview
"""
import argparse
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import rasterio

from station_grid import PredictionGrid, station_geometry
from workflow_config import load_config, preparation_signature


GROSS, SPIKE, STEP, FLAT = 1, 2, 3, 4
FLAG_NAMES = {GROSS: "gross", SPIKE: "spike_dip", STEP: "step", FLAT: "persistent"}


def screen(values):
    """Distinct sequential reasons. Missing timestamps break continuity tests."""
    v = values.copy()
    reason = np.zeros(len(v), dtype=np.uint8)
    gross = (v < -40) | (v > 60)
    reason[gross] = GROSS
    v[gross] = np.nan
    up, down = v[1:-1] - v[:-2], v[1:-1] - v[2:]
    spike = (np.abs(up) > 10) & (np.abs(down) > 10) & (up * down > 0) & (np.abs(v[:-2] - v[2:]) <= 3)
    spike_ids = 1 + np.flatnonzero(spike)
    reason[spike_ids] = SPIKE
    v[spike_ids] = np.nan
    step_ids = 1 + np.flatnonzero(np.abs(np.diff(v)) > 10)
    reason[step_ids] = STEP
    v[step_ids] = np.nan
    # Thirteen consecutive identical quarter readings span three hours from first to last.
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    ends = np.r_[starts[1:], len(v)]
    for a, b in zip(starts[(ends - starts >= 13) & np.isfinite(v[starts])],
                    ends[(ends - starts >= 13) & np.isfinite(v[starts])]):
        reason[a:b] = FLAT
        v[a:b] = np.nan
    return v, reason


def month_windows(months, timezone):
    """Build a quarter-hour timeline with a guard month at each end for screening."""
    start = (pd.Period(months[0], freq="M") - 1).start_time
    stop = (pd.Period(months[-1], freq="M") + 2).start_time
    # Local midnight can be ambiguous or absent. Select local dates from a UTC timeline.
    pad = pd.Timedelta(days=1)
    clock = pd.date_range(start - pad, stop + pad, freq="15min", tz="UTC",
                          inclusive="left").tz_convert(ZoneInfo(timezone))
    wall = clock.tz_localize(None)
    clock = clock[(wall >= start) & (wall < stop)]
    labels = clock.strftime("%Y-%m").to_numpy()
    windows = {}
    for month in months:
        positions = np.flatnonzero(labels == month)
        local = clock[positions]
        # Keep repeated local hours separate and allow partial hours at DST transitions.
        starts = np.r_[True, (np.diff(local.hour) != 0) | (np.diff(local.minute) != 15)]
        windows[month] = positions, np.cumsum(starts) - 1, local.hour[starts].to_numpy()
    return clock, windows


def aggregate(v, hour_index, clocks):
    """Average readings within each hour, then group the hourly means by local hour."""
    finite = np.isfinite(v)
    nh = np.bincount(hour_index[finite], minlength=len(clocks))
    total = np.bincount(hour_index[finite], weights=v[finite], minlength=len(clocks))
    valid = nh > 0
    hours = np.divide(total, nh, out=np.full(len(nh), np.nan), where=valid)
    hcounts = np.bincount(clocks[valid], minlength=24)
    sums = np.bincount(clocks[valid], weights=hours[valid], minlength=24)
    bins = np.divide(sums, hcounts, out=np.full(24, np.nan), where=hcounts > 0)
    return bins, int(valid.sum()), int(nh.sum())


def read_observations(path):
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if {"timestamp_utc", "temperature_C"} <= set(frame):
        utc = frame["timestamp_utc"]
        temperature = pd.to_numeric(frame["temperature_C"], errors="coerce")
        priority = pd.to_numeric(frame["source_priority"]) if "source_priority" in frame else 1
        if "source_priority" in frame and not priority.isin([1, 2, 3, 4]).all():
            raise ValueError(f"Invalid source priority in {path}")
    else:
        fields = [name for name in frame if re.fullmatch(r"Temperature\s*\(°?[CF]\)", name)]
        if "UTC Time" not in frame or len(fields) != 1:
            raise ValueError(f"Missing UTC time or temperature column in {path}")
        utc = frame["UTC Time"]
        temperature = pd.to_numeric(frame[fields[0]], errors="coerce")
        if "F" in fields[0]:
            temperature = (temperature - 32) * (5 / 9)
        priority = 1
    result = pd.DataFrame({"utc": pd.to_datetime(utc, format="mixed", utc=True),
                           "C": temperature, "priority": priority})
    return result.loc[np.isfinite(result.C)]


def station_quarters(files, clock):
    if not files:
        return np.full(len(clock), np.nan)
    readings = pd.concat([read_observations(path) for path in files], ignore_index=True)
    readings = readings.sort_values(["priority", "utc"], kind="stable")
    quarter = readings.utc.dt.floor("15min")
    chosen = readings.assign(slot=quarter).drop_duplicates("slot").set_index("slot").C
    return chosen.reindex(clock.tz_convert("UTC")).to_numpy(dtype=float)


def observation_files(root, station_id):
    if station_id in {".", ".."} or not station_id.strip() or re.search(r"[/\\:]", station_id):
        raise ValueError(f"Invalid station folder name: {station_id!r}")
    folder = (root / station_id).resolve()
    if not folder.is_relative_to(root):
        raise ValueError(f"Station folder outside the observations directory: {station_id}")
    files = sorted(folder.glob("*.csv"))
    if any(not path.resolve().is_relative_to(root) for path in files):
        raise ValueError(f"Observation file outside the observations directory: {station_id}")
    return files


def prepare(cfg):
    roster = pd.read_csv(cfg.station_roster, dtype={"station_id": str, "site_group": str})
    root = cfg.observations.resolve()
    if not root.is_dir():
        raise ValueError(f"Missing observations directory: {root}")
    with rasterio.open(cfg.predictors / f"predictors_{cfg.months[0]}.tif") as ds:
        grid = PredictionGrid.from_dataset(ds, cfg.bounds)
    geometry = station_geometry(roster, grid, cfg.spatial_block_m)
    clock, windows = month_windows(cfg.months, cfg.timezone)
    output = {month: [] for month in cfg.months}
    file_count = 0
    for station_id in geometry.station_id:
        files = observation_files(root, station_id)
        file_count += len(files)
        try:
            values = station_quarters(files, clock)
        except ValueError as exc:
            raise ValueError(f"Invalid observations for {station_id}: {exc}") from exc
        cleaned, _ = screen(values)
        for month, (positions, hour_index, clocks) in windows.items():
            means, _, quarters = aggregate(cleaned[positions], hour_index, clocks)
            all_hours = np.isfinite(means).all()
            output[month].append({
                "station_id": station_id, "month": month, "time_pass": bool(
                    quarters * 100 >= 65 * len(positions) and all_hours),
                "monthly_Ta_C": means.mean() if all_hours else np.nan})
    if file_count == 0:
        raise ValueError("No observation CSVs matched the station roster")
    cfg.stations.mkdir(parents=True, exist_ok=True)
    manifest = cfg.stations / "preparation.json"
    # A partial write must not leave a previous run's signature in place.
    manifest.unlink(missing_ok=True)
    geometry.to_csv(cfg.stations / "station_geometry.csv", index=False, float_format="%.12g")
    for month, records in output.items():
        pd.DataFrame(records).to_csv(cfg.stations / f"temporal_{month}.csv", index=False, float_format="%.12g")
    manifest.write_text(json.dumps(preparation_signature(cfg, grid), indent=2), encoding="utf-8")
    print(f"Prepared {len(geometry)} stations for {len(cfg.months)} months in {cfg.stations}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="Path to the workflow YAML file")
    args = parser.parse_args()
    try:
        prepare(load_config(args.config))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
