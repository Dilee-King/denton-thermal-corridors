"""Local ordinary kriging of trend residuals with an empirically fitted exponential variogram."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist


NEIGHBORS = 16
LAG_EDGES_M = np.array([0, 300, 700, 1200, 2000, 3000, 4500, 6000, 8000, 11000, 15000, 21000, 30000])


def empirical_fit(xy, residual):
    distance = pdist(xy)
    gamma = 0.5 * pdist(residual[:, None], metric="sqeuclidean")
    bins = np.searchsorted(LAG_EDGES_M, distance, side="right") - 1
    valid = (bins >= 0) & (bins < len(LAG_EDGES_M)-1)
    bins = bins[valid]
    count = np.bincount(bins, minlength=len(LAG_EDGES_M)-1)
    dist_mean = np.bincount(bins, weights=distance[valid], minlength=len(count)) / np.maximum(count, 1)
    empirical = np.bincount(bins, weights=gamma[valid], minlength=len(count)) / np.maximum(count, 1)
    usable = count >= 15
    if usable.sum() < 3:
        raise ValueError("Insufficient populated lag bins for residual kriging")
    var = max(float(np.var(residual)), 1e-5)
    h, observed = dist_mean[usable], empirical[usable] / var
    weight = np.sqrt(np.minimum(count[usable], 500) / 500)

    def loss(p):
        nugget, partial, log_scale = p
        return weight * (nugget + partial * (-np.expm1(-h / np.exp(log_scale))) - observed)

    fit = least_squares(loss, [0.55, 0.45, np.log(4000.)],
                        bounds=([1e-5, 1e-6, np.log(250.)], [5., 5., np.log(30000.)]),
                        max_nfev=100)
    nugget, partial = fit.x[:2] * var
    params = dict(nugget_C2=float(nugget), partial_sill_C2=float(partial),
                  exponential_scale_m=float(np.exp(fit.x[2])), nearest_sites=NEIGHBORS)
    table = pd.DataFrame({"lag_min_m":LAG_EDGES_M[:-1], "lag_max_m":LAG_EDGES_M[1:],
        "mean_distance_m":dist_mean, "pairs":count, "empirical_semivariance_C2":empirical,
        "included":usable, "fitted_semivariance_C2":nugget+partial*(-np.expm1(-dist_mean/params["exponential_scale_m"]))})
    return params, table


class ResidualKriging:
    def __init__(self, xy, residual, params=None):
        points, index = np.unique(np.asarray(xy), axis=0, return_inverse=True)
        self.xy = points
        self.residual = np.bincount(index, weights=residual) / np.bincount(index)
        self.tree = cKDTree(points)
        if params is None:
            self.params, self.bins = empirical_fit(points, self.residual)
        else:
            self.params, self.bins = params, None

    def predict(self, query):
        # Group repeated nearest-neighbour sets. Solve once per set, not once per pixel.
        k = min(self.params["nearest_sites"], len(self.xy))
        distances, indices = self.tree.query(query, k=k, workers=1)
        sets, membership = np.unique(np.sort(indices, axis=1), axis=0, return_inverse=True)
        coords = self.xy[sets]
        between = np.linalg.norm(coords[:, :, None, :] - coords[:, None, :, :], axis=-1)
        scale = self.params["exponential_scale_m"]
        sill = self.params["partial_sill_C2"]
        covariance = sill * np.exp(-between / scale)
        covariance[:, np.arange(k), np.arange(k)] += self.params["nugget_C2"]
        rhs = np.stack((self.residual[sets], np.ones(sets.shape)), axis=2)
        solved = np.linalg.solve(covariance, rhs)
        mean = solved[:, :, 0].sum(axis=1) / solved[:, :, 1].sum(axis=1)
        coef = solved[:, :, 0] - mean[:, None] * solved[:, :, 1]
        d = np.linalg.norm(coords[membership] - np.asarray(query)[:, None, :], axis=-1)
        estimate = mean[membership] + np.sum(sill*np.exp(-d/scale)*coef[membership], axis=1)
        return estimate, distances[:, 0]
