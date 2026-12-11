"""Predictor grid, station groups and deterministic spatial folds."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS as RasterCRS

FEATURES = ["elevation_m", "building_fraction", "impervious_fraction", "tree_canopy_fraction",
            "water_fraction", "distance_to_water_m", "nirv", "ecostress_lst_norm_C"]


@dataclass(frozen=True)
class PredictionGrid:
    """North-up raster with an optional partial column or row at its east or south edge."""
    shape: tuple[int, int]
    crs: RasterCRS
    transform: Affine
    bounds: tuple[float, float, float, float]

    @property
    def size(self):
        return self.transform.a

    @classmethod
    def from_dataset(cls, ds, bounds=None):
        if not ds.crs or not ds.crs.is_projected or ds.crs.linear_units_factor[1] != 1.0:
            raise ValueError(f"{ds.name} requires a projected CRS in metres")
        t = ds.transform
        if (not np.isfinite(t).all() or t.b != 0 or t.d != 0 or t.a <= 0 or t.e != -t.a):
            raise ValueError(f"{ds.name} requires a north-up grid with square pixels")
        left, bottom, right, top = ds.bounds
        if bounds is not None:
            west, south, east, north = bounds
            # Only the last row and column can be partial. Never shift the raster origin.
            tol = t.a * 1e-8
            if (not np.isfinite(bounds).all() or abs(west - left) > tol or abs(north - top) > tol
                    or not right - t.a < east <= right + tol or not bottom - tol <= south < bottom + t.a):
                raise ValueError("Study bounds must match the grid except for a partial east or south edge")
            right, bottom = min(right, east), max(bottom, south)
        grid = cls(ds.shape, ds.crs, t, (left, bottom, right, top))
        grid.check_dataset(ds)
        return grid

    def check_dataset(self, ds):
        """Require matching band names, order, projection and cell alignment for every month."""
        if list(ds.descriptions) != FEATURES:
            raise ValueError(f"{ds.name} must contain these bands in order: {', '.join(FEATURES)}")
        if ds.shape != self.shape or ds.crs != self.crs or ds.transform != self.transform:
            raise ValueError(f"{ds.name} does not match the first predictor grid")

    def pixel_xy(self, rows, cols):
        """Return projected centres of the parts of the cells inside the study bounds."""
        west, south, east, north = self.bounds
        rows, cols = np.broadcast_arrays(rows, cols)
        left = west + cols.ravel() * self.size
        top = north - rows.ravel() * self.size
        return np.column_stack(((left + np.minimum(left + self.size, east)) / 2,
                                (top + np.maximum(top - self.size, south)) / 2))


def balanced_folds(groups, nfolds, seed):
    """Allocate whole groups, approximately balancing rows; tie breaks use a fixed seed."""
    keys, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(keys) < nfolds:
        raise ValueError("Too few geographical groups for this split")
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(keys)), -counts))
    load = np.zeros(nfolds, dtype=int)
    fold = np.empty(len(keys), dtype=int)
    for pos in order:
        target = int(rng.choice(np.flatnonzero(load == load.min())))
        fold[pos] = target
        load[target] += counts[pos]
    return fold[inverse]


def station_geometry(roster, grid, spatial_block_m):
    """Assign cells and spatial blocks. Randomization occurs only in balanced_folds."""
    columns = ["station_id", "latitude", "longitude"]
    if not set(columns).issubset(roster.columns):
        raise ValueError("The station roster requires station_id, latitude and longitude")
    if not np.isfinite(spatial_block_m) or spatial_block_m <= 0:
        raise ValueError("spatial_block_m must be positive and finite")
    if "site_group" in roster:
        columns.append("site_group")
    df = roster[columns].sort_values("station_id").reset_index(drop=True).copy()
    station_ids = df.station_id.astype("string")
    if df.empty or station_ids.fillna("").str.strip().eq("").any() or not station_ids.is_unique:
        raise ValueError("The roster must contain one row per nonempty station ID")
    df["latitude"] = pd.to_numeric(df.latitude, errors="coerce")
    df["longitude"] = pd.to_numeric(df.longitude, errors="coerce")
    if not (df.latitude.between(-90, 90) & df.longitude.between(-180, 180)).all():
        raise ValueError("The roster requires valid WGS84 coordinates")
    west, south, east, north = grid.bounds
    project = Transformer.from_crs(4326, grid.crs, always_xy=True)
    df["x_m"], df["y_m"] = project.transform(df.longitude, df.latitude)
    if not (df.x_m.between(west, east, inclusive="left") & df.y_m.between(south, north, inclusive="right")).all():
        raise ValueError("A roster station is outside the mapping domain")
    df["row"] = np.floor((north - df.y_m) / grid.size).astype(int)
    df["col"] = np.floor((df.x_m - west) / grid.size).astype(int)
    cells = ["row", "col"]
    if "site_group" not in df:
        df["site_group"] = df.groupby(cells)["station_id"].transform("first")
    else:
        labels = df["site_group"].astype("string").str.strip()
        if labels.isna().any() or labels.eq("").any():
            raise ValueError("Provide a site_group for every station or omit the column")
        df["site_group"] = labels.astype(str)
        if (df.groupby(cells)["site_group"].nunique() > 1).any():
            raise ValueError("Stations sharing a grid cell must have the same site_group")
    group_xy = df.groupby("site_group")[["x_m", "y_m"]].transform("mean")
    bx = np.floor((group_xy.x_m - west) / spatial_block_m).astype(int)
    by = np.floor((north - group_xy.y_m) / spatial_block_m).astype(int)
    # Number occupied blocks in (x, y) order without assuming a maximum extent.
    _, df["block_id"] = np.unique(np.column_stack((bx, by)), axis=0, return_inverse=True)
    return df[["station_id", "latitude", "longitude", "x_m", "y_m", "row", "col", "site_group", "block_id"]]
