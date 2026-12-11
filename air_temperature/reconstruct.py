"""Fit and map monthly 100 m air temperature, December 2023 through November 2024.

Inputs: the directory created by prepare_stations.py and monthly eight-band GeoTIFFs
named Denton_predictors_YYYY-MM_100m.tif (band names and order in station_grid.py).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from kriging import ResidualKriging
from station_grid import CRS, EAST, FEATURES, MONTHS, NORTH, SEED, SOUTH, WEST, balanced_folds, grid


CONFIGS = {"shallow": dict(max_depth=2, num_boost_round=72, min_child_weight=12),
           "moderate": dict(max_depth=3, num_boost_round=112, min_child_weight=12)}
FIXED = dict(objective="reg:squarederror", tree_method="hist", device="cpu", eta=0.05,
             reg_lambda=10.0, subsample=1.0, colsample_bytree=1.0, max_bin=128,
             nthread=1, seed=SEED, verbosity=0)
MASK_NAMES = ["both_satellites", "lst_only", "nirv_only", "static_only"]



def pixel_xy(rows, cols, size):
    left = WEST + cols*size
    top = NORTH - rows*size
    return np.column_stack(((left + np.minimum(left+size, EAST))/2,
                            (top + np.maximum(top-size, SOUTH))/2))


def satellite_mask(x):
    return (~np.isfinite(x[:, 6])).astype(np.uint8) + 2*(~np.isfinite(x[:, 7])).astype(np.uint8)


def feature_indices(mask, width):
    return [i for i in range(width) if not ((i == 6 and mask & 1) or (i == 7 and mask & 2))]


class ModelFamily:
    """Separate fitted regressors for each observed combination of satellite inputs."""
    def __init__(self):
        self.boosters = {}

    @classmethod
    def fit(cls, x, y, choice):
        family = cls()
        options = CONFIGS[choice].copy()
        rounds = options.pop("num_boost_round")
        for mask in range(4):
            columns = feature_indices(mask, x.shape[1])
            subset = x[:, columns]
            available = np.isfinite(subset).all(axis=1)
            if available.sum() < 25:
                raise ValueError("Too few trainable sites for " + MASK_NAMES[mask])
            d = xgb.DMatrix(np.ascontiguousarray(subset[available]), label=y[available], nthread=1)
            family.boosters[mask] = xgb.train(FIXED | options, d, num_boost_round=rounds)
        return family

    def predict(self, x, hide=0):
        masks = satellite_mask(x) | hide
        pred = np.empty(len(x), dtype=np.float32)
        for mask in np.unique(masks):
            select = masks == mask
            subset = x[select][:, feature_indices(int(mask), x.shape[1])]
            pred[select] = self.boosters[int(mask)].inplace_predict(np.ascontiguousarray(subset))
        return pred

class MonthData:
    def __init__(self, month, stations, predictors):
        size = 100
        source = pd.read_csv(stations / f"temporal_{month}.csv", dtype={"station_id": str, "time_pass": "boolean"})
        geom = pd.read_csv(stations / "station_geometry_and_folds.csv", dtype={"station_id": str, "site_group": str})
        self.rows = source.loc[source.time_pass].merge(geom, on="station_id", validate="one_to_one").reset_index(drop=True)
        row = self.rows[f"row_{size}"].to_numpy()
        col = self.rows[f"col_{size}"].to_numpy()
        self.stack = predictors / f"Denton_predictors_{month}_100m.tif"
        with rasterio.open(self.stack) as ds:
            if (list(ds.descriptions) != FEATURES or ds.crs is None or
                    ds.crs.to_epsg() != CRS.to_epsg() or (ds.shape, ds.transform) != grid(size)):
                raise ValueError(f"Unexpected bands, grid extent or CRS in {ds.name}")
            self.x = ds.read(masked=True)[:, row, col].filled(np.nan).T.copy()
        if not np.isfinite(self.x[:, :6]).all():
            raise ValueError("Missing static predictors at station locations")
        self.y = self.rows.monthly_Ta_C.to_numpy()
        self.xy = self.rows[["x_m", "y_m"]].to_numpy()
        self.center = pixel_xy(row, col, size)
        self.groups = self.rows.site_group.to_numpy()
        self.indices = np.arange(len(self.y))

    def neighbor_check(self, donors, targets):
        # Three distinct nearby sites; collapse linked co-located IDs and exclude the target site.
        group, inv = np.unique(self.groups[donors], return_inverse=True)
        if len(group) < 4:
            raise ValueError("The neighbor check needs at least four distinct training sites")
        counts = np.bincount(inv)
        loc = np.column_stack([np.bincount(inv, weights=self.xy[donors, j])/counts for j in (0, 1)])
        y = np.bincount(inv, weights=self.y[donors])/counts
        _, order = cKDTree(loc).query(self.xy[targets], k=4)
        different = group[order] != self.groups[targets, None]
        nearest = order[different & (np.cumsum(different, axis=1) <= 3)].reshape(-1, 3)
        ref = y[nearest].mean(axis=1)
        delta = np.abs(self.y[targets] - ref)
        limit = np.maximum(1., .2 * np.abs(ref))
        return pd.DataFrame({"neighbor_mean_C":ref, "abs_neighbor_difference_C":delta, "limit_C":limit,
            "spatial_pass":delta <= limit, "literal_20pct_pass":delta <= .2*np.abs(ref),
            "fixed_2C_pass":delta <= 2.,
            "neighbor_site_1":group[nearest[:, 0]], "neighbor_site_2":group[nearest[:, 1]],
            "neighbor_site_3":group[nearest[:, 2]]})


class Context:
    """Every response, fitted trend and variogram in a context comes from the donor set alone."""
    def __init__(self, data, pool):
        self.qc = data.neighbor_check(pool, pool)
        self.keep = pool[self.qc.spatial_pass.to_numpy()]
        self.trend = ModelFamily.fit(data.x[self.keep], data.y[self.keep], "shallow")
        self.residual = data.y[self.keep] - self.trend.predict(data.x[self.keep])
        self.krig = ResidualKriging(data.xy[self.keep], self.residual)

    def at(self, data, targets):
        return self.krig.predict(data.center[targets])[0]


def fit_nested(data):
    """Cross-fit residuals and select the monthly mapping model using three folds of 5 km blocks."""
    pool = data.indices
    splits = balanced_folds(data.rows.block_5km.to_numpy(), 3, SEED+31)
    part = [pool[splits == i] for i in range(3)]
    inner_model = [Context(data, p) for p in part]
    # For an inner scoring split, its two training groups predict each other's ninth feature.
    pair_predictions = {(i,j):inner_model[i].at(data, part[j]) for i in range(3) for j in range(3) if i != j}
    oof = np.full(len(data.y), np.nan)
    scores = {name: [] for name in CONFIGS}
    for held in range(3):
        a, b = [i for i in range(3) if i != held]
        inner_train = np.concatenate((part[a], part[b]))
        validation = part[held]
        ctx = Context(data, inner_train)
        oof[validation] = ctx.at(data, validation)
        candidate_x = np.column_stack((data.x[inner_train], np.r_[pair_predictions[b,a], pair_predictions[a,b]]))
        train_ok = ctx.qc.spatial_pass.to_numpy()
        test_ok = data.neighbor_check(ctx.keep, validation).spatial_pass.to_numpy()
        x_test = np.column_stack((data.x[validation], oof[validation]))
        for name in CONFIGS:
            model = ModelFamily.fit(candidate_x[train_ok], data.y[inner_train][train_ok], name)
            error = model.predict(x_test)[test_ok] - data.y[validation][test_ok]
            scores[name].append(error)
    score = {name:float(np.sqrt(np.mean(np.concatenate(errors)**2))) for name,errors in scores.items()}
    choice = min(score, key=score.get)
    ctx = Context(data, pool)
    assert np.isfinite(oof[pool]).all()
    x_train = np.column_stack((data.x[ctx.keep], oof[ctx.keep]))
    model = ModelFamily.fit(x_train, data.y[ctx.keep], choice)
    return ctx, model, choice, score



def write_prediction(data, model, ctx, choice, month, output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"Yearly_TA_{month}_100m.tif"
    stage = path.with_suffix(".partial.tif")
    with rasterio.open(data.stack) as ds:
        shape, transform, crs = ds.shape, ds.transform, ds.crs
        layers = ds.read(masked=True).filled(np.nan)
    if not np.isfinite(layers[:6]).all():
        raise ValueError("Missing static predictors in the mapping domain")
    with rasterio.open(stage, "w", driver="GTiff", width=shape[1], height=shape[0],
                       count=1, dtype="float32", crs=crs, transform=transform, nodata=-9999.,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate",
                       predictor=3) as dst:
        for start in range(0, shape[0], 32):
            end = min(start + 32, shape[0])
            rows, cols = np.mgrid[start:end, :shape[1]]
            query = pixel_xy(rows.ravel(), cols.ravel(), 100)
            residual, _ = ctx.krig.predict(query)
            env = layers[:, start:end].reshape(len(FEATURES), -1).T
            values = model.predict(np.column_stack((env, residual))).reshape(end - start, shape[1])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite prediction in {month}")
            dst.write(values, 1, window=((start, end), (0, shape[1])))
        dst.set_band_description(1, month + "_monthly_mean_Ta_C")
        dst.update_tags(units="degree_Celsius", month=month, grid_m="100", hyperparameter_choice=choice)
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, required=True, help="Directory created by prepare_stations.py")
    parser.add_argument("--predictors", type=Path, required=True, help="Directory of eight-band monthly predictor rasters")
    parser.add_argument("--output", type=Path, required=True, help="Destination for monthly 100 m AT rasters")
    parser.add_argument("--months", nargs="+", choices=MONTHS, default=MONTHS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for month in args.months:
            data = MonthData(month, args.stations, args.predictors)
            ctx, model, choice, scores = fit_nested(data)
            write_prediction(data, model, ctx, choice, month, args.output)
            print(f"{month}: {len(ctx.keep)} training stations; {choice}; inner RMSE {scores}", flush=True)


if __name__ == "__main__":
    main()
