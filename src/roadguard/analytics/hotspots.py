"""Getis-Ord Gi* hot-spot statistic on district polygons (no extra dependencies).

Weights are binary queen contiguity (districts that share a border or a corner) with
each district counted as its own neighbour, as Gi* requires. Significance comes from
conditional permutation: a district keeps its value while the values of its neighbours
are drawn at random from the other districts.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np

from roadguard.geospatial.districts import METRIC_CRS


def queen_weights(gdf: gpd.GeoDataFrame, tolerance_m: float = 50.0) -> np.ndarray:
    """Binary contiguity matrix (zero diagonal). A small buffer bridges digitising gaps."""
    g = gdf.to_crs(METRIC_CRS).geometry.buffer(tolerance_m).reset_index(drop=True)
    n = len(g)
    w = np.zeros((n, n))
    for i in range(n):
        hits = g.intersects(g.iloc[i]).to_numpy()
        w[i, hits] = 1.0
    np.fill_diagonal(w, 0.0)
    return w


def gi_star(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gi* z-scores (Getis and Ord 1995) with self-inclusive binary weights."""
    x = np.asarray(x, float)
    n = len(x)
    ws = w + np.eye(n)
    xbar = x.mean()
    s = np.sqrt((x ** 2).mean() - xbar ** 2)
    wsum = ws.sum(axis=1)
    w2 = (ws ** 2).sum(axis=1)
    num = ws @ x - xbar * wsum
    den = s * np.sqrt((n * w2 - wsum ** 2) / (n - 1))
    return num / den


def gi_star_pvalues(x: np.ndarray, w: np.ndarray, n_perm: int = 9999,
                    seed: int = 0) -> np.ndarray:
    """Two-sided pseudo p-values from conditional permutation of neighbour values."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    obs = gi_star(x, w)
    p = np.empty(n)
    for i in range(n):
        k = int(w[i].sum())
        others = np.delete(x, i)
        draws = np.array([rng.choice(others, size=k, replace=False) for _ in range(n_perm)])
        local = x[i] + draws.sum(axis=1)  # numerator only changes through the local sum
        wsum, w2 = k + 1, k + 1
        xbar = x.mean()
        s = np.sqrt((x ** 2).mean() - xbar ** 2)
        den = s * np.sqrt((n * w2 - wsum ** 2) / (n - 1))
        z = (local - xbar * wsum) / den
        extreme = np.sum(np.abs(z) >= abs(obs[i]))
        p[i] = (extreme + 1) / (n_perm + 1)
    return p


def classify(z: np.ndarray, p: np.ndarray) -> list[str]:
    out = []
    for zi, pi in zip(z, p, strict=True):
        if pi < 0.01:
            level = "99%"
        elif pi < 0.05:
            level = "95%"
        elif pi < 0.10:
            level = "90%"
        else:
            out.append("not significant")
            continue
        out.append(f"{'hot' if zi > 0 else 'cold'} spot ({level})")
    return out


def eb_rate(events: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Global empirical-Bayes smoothed rates (Marshall 1991), for small counts."""
    events, exposure = np.asarray(events, float), np.asarray(exposure, float)
    b = events.sum() / exposure.sum()
    r = events / exposure
    var = max((exposure * (r - b) ** 2).sum() / exposure.sum() - b / exposure.mean(), 0.0)
    shrink = var / (var + b / exposure)
    return b + shrink * (r - b)
