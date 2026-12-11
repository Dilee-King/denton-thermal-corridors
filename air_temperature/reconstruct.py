"""Map monthly mean air temperature from prepared station tables and predictor GeoTIFFs."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from kriging import ResidualKriging
from station_grid import PredictionGrid, balanced_folds
from workflow_config import load_config, preparation_signature


CONFIGS = {"shallow": dict(max_depth=2, num_boost_round=72, min_child_weight=12),
           "moderate": dict(max_depth=3, num_boost_round=112, min_child_weight=12)}
FIXED = dict(objective="reg:squarederror", tree_method="hist", device="cpu", eta=0.05,
             reg_lambda=10.0, subsample=1.0, colsample_bytree=1.0, max_bin=128,
             nthread=1, verbosity=0)
MASK_NAMES = ["both_satellites", "lst_only", "nirv_only", "static_only"]
MIN_TRAINING_ROWS = 25


def satellite_mask(x):
    return (~np.isfinite(x[:, 6])).astype(np.uint8) + 2*(~np.isfinite(x[:, 7])).astype(np.uint8)


def feature_indices(mask, width):
    return [i for i in range(width) if not ((i == 6 and mask & 1) or (i == 7 and mask & 2))]


class ModelFamily:
    """Separate fitted regressors for each observed combination of satellite inputs."""
    def __init__(self):
        self.boosters = {}

    @classmethod
    def fit(cls, x, y, choice, seed):
        family = cls()
        if len(y) < MIN_TRAINING_ROWS:
            raise ValueError(f"Only {len(y)} stations passed screening in a training subset. "
                             f"At least {MIN_TRAINING_ROWS} are required. Check station coverage and block size.")
        options = CONFIGS[choice].copy()
        options["seed"] = seed
        rounds = options.pop("num_boost_round")
        for mask in range(4):
            columns = feature_indices(mask, x.shape[1])
            subset = x[:, columns]
            available = np.isfinite(subset).all(axis=1)
            if available.sum() < MIN_TRAINING_ROWS:
                if mask == 3:
                    raise ValueError("Too few stations with complete static predictors")
                continue
            d = xgb.DMatrix(np.ascontiguousarray(subset[available]), label=y[available], nthread=1)
            family.boosters[mask] = xgb.train(FIXED | options, d, num_boost_round=rounds)
        return family

    def predict(self, x):
        masks = satellite_mask(x)
        pred = np.empty(len(x), dtype=np.float32)
        for mask in np.unique(masks):
            select = masks == mask
            # Sparse satellite coverage can preclude fitting the matching regressor.
            key = int(mask) if int(mask) in self.boosters else 3
            subset = x[select][:, feature_indices(key, x.shape[1])]
            pred[select] = self.boosters[key].inplace_predict(np.ascontiguousarray(subset))
        return pred


class MonthData:
    def __init__(self, month, cfg, grid, geom):
        self.grid = grid
        self.seed = cfg.random_seed
        self.folds = cfg.inner_folds
        source = pd.read_csv(cfg.stations / f"temporal_{month}.csv",
                             dtype={"station_id": str, "time_pass": "boolean"})
        if not source.month.eq(month).all() or set(source.station_id) != set(geom.station_id):
            raise ValueError("Inconsistent station tables. Run prepare_stations.py again.")
        self.rows = source.loc[source.time_pass].merge(geom, on="station_id", validate="one_to_one")
        if self.rows.empty:
            raise ValueError("No stations passed the monthly time coverage checks")
        self.center = grid.pixel_xy(self.rows.row.to_numpy(), self.rows.col.to_numpy())
        self.stack = cfg.predictors / f"predictors_{month}.tif"
        with rasterio.open(self.stack) as ds:
            grid.check_dataset(ds)
            samples = list(ds.sample(self.center, masked=True))
            self.x = np.ma.vstack(samples).astype(np.float32).filled(np.nan)
        if not np.isfinite(self.x[:, :6]).all():
            raise ValueError("Missing static predictors at station locations")
        self.y = self.rows.monthly_Ta_C.to_numpy()
        if not np.isfinite(self.y).all():
            raise ValueError("Missing temperature for a station marked eligible")
        self.xy = self.rows[["x_m", "y_m"]].to_numpy()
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
        self.trend = ModelFamily.fit(data.x[self.keep], data.y[self.keep], "shallow", data.seed)
        self.residual = data.y[self.keep] - self.trend.predict(data.x[self.keep])
        self.krig = ResidualKriging(data.xy[self.keep], self.residual)

    def at(self, data, targets):
        return self.krig.predict(data.center[targets])[0]


def fit_nested(data):
    """Tune on held-out spatial blocks with cross-fitted kriging features."""
    pool = data.indices
    folds = range(data.folds)
    blocks = data.rows.block_id.to_numpy()
    if len(np.unique(blocks)) < data.folds:
        raise ValueError("Fewer occupied spatial blocks than inner folds. Check spatial_block_m.")
    splits = balanced_folds(blocks, data.folds, data.seed + 31)
    part = [pool[splits == i] for i in folds]

    # For scoring fold i, the training feature at fold j must exclude both i and j.
    train_features = {}
    for i, j in combinations(folds, 2):
        donors = np.concatenate([part[k] for k in folds if k not in (i, j)])
        ctx = Context(data, donors)
        train_features[i, j] = ctx.at(data, part[j])
        train_features[j, i] = ctx.at(data, part[i])
    oof = np.full(len(data.y), np.nan)
    scores = {name: [] for name in CONFIGS}
    for held in folds:
        others = [i for i in folds if i != held]
        inner_train = np.concatenate([part[i] for i in others])
        validation = part[held]
        ctx = Context(data, inner_train)
        oof[validation] = ctx.at(data, validation)
        krig_train = np.concatenate([train_features[held, i] for i in others])
        candidate_x = np.column_stack((data.x[inner_train], krig_train))
        train_ok = ctx.qc.spatial_pass.to_numpy()
        test_ok = data.neighbor_check(ctx.keep, validation).spatial_pass.to_numpy()
        x_test = np.column_stack((data.x[validation], oof[validation]))
        for name in CONFIGS:
            model = ModelFamily.fit(candidate_x[train_ok], data.y[inner_train][train_ok], name, data.seed)
            error = model.predict(x_test)[test_ok] - data.y[validation][test_ok]
            scores[name].append(error)
    if not any(errors.size for folds_for_model in scores.values() for errors in folds_for_model):
        raise ValueError("No held-out stations passed the neighbor check for model selection")
    score = {name: float(np.sqrt(np.mean(np.concatenate(errors)**2))) for name, errors in scores.items()}
    choice = min(score, key=score.get)
    ctx = Context(data, pool)
    if not np.isfinite(oof).all():
        raise ValueError("Nonfinite cross-fitted residuals")
    x_train = np.column_stack((data.x[ctx.keep], oof[ctx.keep]))
    model = ModelFamily.fit(x_train, data.y[ctx.keep], choice, data.seed)
    return ctx, model, choice, score


def write_prediction(data, model, ctx, choice, month, cfg):
    """Write one aligned raster, bounding memory even for wide study areas."""
    path = cfg.output / f"AT_{month}.tif"
    stage = path.with_suffix(".partial.tif")
    grid = data.grid
    nodata = -9999.0
    profile = dict(driver="GTiff", width=grid.shape[1], height=grid.shape[0], count=1,
                   dtype="float32", crs=grid.crs, transform=grid.transform, nodata=nodata,
                   tiled=True, blockxsize=128, blockysize=128, compress="deflate",
                   predictor=3, BIGTIFF="IF_SAFER")
    try:
        with rasterio.open(data.stack) as ds, rasterio.open(stage, "w", **profile) as dst:
            for _, window in dst.block_windows(1):
                layers = ds.read(window=window, masked=True, out_dtype="float32").filled(np.nan)
                valid = np.isfinite(layers[:6]).all(axis=0)
                values = np.full(valid.shape, nodata, dtype=np.float32)
                if valid.any():
                    rows, cols = np.nonzero(valid)
                    query = grid.pixel_xy(rows + window.row_off, cols + window.col_off)
                    residual, _ = ctx.krig.predict(query)
                    features = np.column_stack((layers[:, valid].T, residual))
                    values[valid] = model.predict(features)
                    if not np.isfinite(values[valid]).all():
                        raise ValueError("Nonfinite map predictions")
                dst.write(values, 1, window=window)
            dst.set_band_description(1, month + "_monthly_mean_Ta_C")
            dst.update_tags(units="degree_Celsius", month=month, grid_m=f"{grid.size:g}",
                            hyperparameter_choice=choice, **CONFIGS[choice],
                            spatial_block_m=cfg.spatial_block_m, inner_folds=cfg.inner_folds,
                            random_seed=cfg.random_seed, timezone=cfg.timezone,
                            fitted_models=",".join(MASK_NAMES[k] for k in model.boosters))
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def run(cfg, months=None):
    months = months or cfg.months
    unknown = sorted(set(months) - set(cfg.months))
    if unknown:
        raise ValueError(f"Months outside the configured period: {', '.join(unknown)}")
    with rasterio.open(cfg.predictors / f"predictors_{cfg.months[0]}.tif") as ds:
        grid = PredictionGrid.from_dataset(ds, cfg.bounds)
    signature = cfg.stations / "preparation.json"
    if not signature.exists() or json.loads(signature.read_text(encoding="utf-8")) != preparation_signature(cfg, grid):
        raise ValueError("Missing or incompatible station tables. Run prepare_stations.py with this config.")
    geom = pd.read_csv(cfg.stations / "station_geometry.csv", dtype={"station_id": str, "site_group": str})
    # Check all requested stacks before committing the first map.
    for month in months:
        with rasterio.open(cfg.predictors / f"predictors_{month}.tif") as ds:
            grid.check_dataset(ds)
    with threadpool_limits(limits=1):
        for month in months:
            try:
                data = MonthData(month, cfg, grid, geom)
                ctx, model, choice, scores = fit_nested(data)
                write_prediction(data, model, ctx, choice, month, cfg)
            except ValueError as exc:
                raise ValueError(f"{month}: {exc}") from exc
            print(f"{month}: {len(ctx.keep)} training stations; {choice}; inner RMSE {scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML file used for station preparation")
    parser.add_argument("--months", nargs="+", metavar="YYYY-MM", help="Map a subset of the configured months")
    args = parser.parse_args()
    try:
        run(load_config(args.config), args.months)
    except (ValueError, OSError, rasterio.errors.RasterioIOError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
