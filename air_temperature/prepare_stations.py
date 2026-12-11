"""Prepare monthly mean air temperature from personal weather station observations.

Input data
----------
Provide the full regional station roster as a CSV with one row per station_id
and WGS84 coordinates in latitude and longitude. Include site_group to use
preassigned station groups. Otherwise, stations are grouped by 100 m cell.

Place observation CSVs in <observations>/<station_id>/. Use timestamp_utc for
observation time and temperature_C for air temperature in degrees Celsius.
Within each 15-minute interval, the lowest source_priority (1 to 4, default 1)
takes precedence. Ties are resolved by the earliest valid observation time.

Weather Underground PWS network
https://www.wunderground.com/pws/overview
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from station_grid import MONTHS, station_geometry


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


def aggregate(v, clocks):
    quarters = v.reshape(-1, 4)
    nh = np.isfinite(quarters).sum(axis=1)
    valid = nh > 0
    hours = np.divide(np.nansum(quarters, axis=1), nh, out=np.full(len(nh), np.nan), where=valid)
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
    return chosen.reindex(clock.tz_convert("UTC")).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roster = pd.read_csv(args.roster, dtype={"station_id": str, "site_group": str})
    if roster.station_id.isna().any() or not roster.station_id.is_unique:
        raise ValueError("Roster must contain one row per station ID")
    geometry = station_geometry(roster)
    # Guard months preserve continuity of the temporal QC at the study boundaries.
    clock = pd.date_range("2023-11-01", "2025-01-01", freq="15min",
                          tz="America/Chicago", inclusive="left")
    months = clock.strftime("%Y-%m").to_numpy()
    windows = {month: np.flatnonzero(months == month) for month in MONTHS}
    output = {month: [] for month in MONTHS}
    file_count = 0
    for station_id in geometry.station_id:
        files = sorted((args.observations / station_id).glob("*.csv"))
        file_count += len(files)
        values = station_quarters(files, clock)
        cleaned, _ = screen(values)
        for month, positions in windows.items():
            means, _, quarters = aggregate(cleaned[positions], clock.hour[positions[::4]].to_numpy())
            clocks = np.isfinite(means).sum()
            output[month].append({
                "station_id": station_id, "month": month, "time_pass": bool(
                    quarters * 100 >= 65 * len(positions) and clocks == 24),
                "monthly_Ta_C": means.mean() if clocks == 24 else np.nan})
    if file_count == 0:
        raise ValueError("No observation CSVs matched the station roster")
    args.output.mkdir(parents=True, exist_ok=True)
    geometry.to_csv(args.output / "station_geometry_and_folds.csv", index=False, float_format="%.12g")
    for month, records in output.items():
        pd.DataFrame(records).to_csv(args.output / f"temporal_{month}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
