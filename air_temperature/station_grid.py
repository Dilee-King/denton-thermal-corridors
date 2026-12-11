"""Denton prediction grid, site groups and deterministic cross-validation folds."""
import math

import numpy as np
import pandas as pd
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS as RasterCRS

CRS = RasterCRS.from_epsg(32138)
WEST, SOUTH, EAST, NORTH = 710855.86832486, 2129757.97878768, 764685.86832486, 2182117.97878768
SEED = 20261122
MONTHS = ["2023-12"] + [f"2024-{month:02d}" for month in range(1, 12)]
FEATURES = ["elevation_m", "building_fraction", "impervious_fraction", "tree_canopy_fraction",
            "water_fraction", "distance_to_water_m", "nirv", "ecostress_lst_norm_C"]


def grid(scale):
    shape = math.ceil((NORTH - SOUTH) / scale), math.ceil((EAST - WEST) / scale)
    return shape, Affine(scale, 0, WEST, 0, -scale, NORTH)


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


def station_geometry(roster):
    """Locate stations on the 100 m grid and preserve supplied site groups."""
    columns = ["station_id", "latitude", "longitude"]
    if "site_group" in roster:
        columns.append("site_group")
    df = roster[columns].sort_values("station_id").reset_index(drop=True).copy()
    df["x_m"], df["y_m"] = Transformer.from_crs(4326, CRS, always_xy=True).transform(df.longitude, df.latitude)
    if not (df.x_m.between(WEST, EAST, inclusive="left") & df.y_m.between(SOUTH, NORTH, inclusive="right")).all():
        raise ValueError("A roster station is outside the mapping domain")
    df["row_100"] = np.floor((NORTH - df.y_m) / 100).astype(int)
    df["col_100"] = np.floor((df.x_m - WEST) / 100).astype(int)
    cells = ["row_100", "col_100"]
    if "site_group" not in df:
        df["site_group"] = df.groupby(cells)["station_id"].transform("first")
    else:
        labels = df["site_group"].astype("string").str.strip()
        if labels.isna().any() or labels.eq("").any():
            raise ValueError("Provide a site_group for every station or omit the column")
        df["site_group"] = labels.astype(str)
        if (df.groupby(cells)["site_group"].nunique() > 1).any():
            raise ValueError("Stations sharing a 100 m cell must have the same site_group")
    group_xy = df.groupby("site_group")[["x_m", "y_m"]].transform("mean")
    bx = np.floor((group_xy.x_m - WEST) / 5000).astype(int)
    by = np.floor((NORTH - group_xy.y_m) / 5000).astype(int)
    df["block_5km"] = bx * 100 + by
    df["station_fold"] = balanced_folds(df.site_group, 5, SEED)
    df["block_fold"] = balanced_folds(df.block_5km, 5, SEED + 1)
    assert (df.groupby("site_group")[["station_fold", "block_fold"]].nunique() == 1).all().all()
    return df
