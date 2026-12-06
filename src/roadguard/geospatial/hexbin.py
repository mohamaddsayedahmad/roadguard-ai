"""Hexagonal binning of points in a metric CRS, for the dashboard's hex-grid map.

Binning happens here rather than in deck.gl so the counts are exact and testable (the
browser's GPU aggregation is not). Hexagons are pointy-top, with the given circumradius.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer

from roadguard.geospatial.districts import METRIC_CRS

_FWD = Transformer.from_crs(4326, METRIC_CRS, always_xy=True)
_INV = Transformer.from_crs(METRIC_CRS, 4326, always_xy=True)


def hex_index(x: np.ndarray, y: np.ndarray, size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Axial (q, r) of the pointy-top hexagon containing each metric point (cube rounding)."""
    q = (np.sqrt(3) / 3 * x - y / 3) / size_m
    r = (2 / 3 * y) / size_m
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)
    return rq.astype(int), rr.astype(int)


def hex_center(q: np.ndarray, r: np.ndarray, size_m: float) -> tuple[np.ndarray, np.ndarray]:
    return size_m * np.sqrt(3) * (q + r / 2), size_m * 1.5 * r


def hexbin(df: pd.DataFrame, values: list[str], size_m: float = 2500.0) -> pd.DataFrame:
    """Sum the value columns of lon/lat points into hexagons; returns one row per hexagon
    with its centre (lon, lat) and the number of input rows (`points`)."""
    if df.empty:
        return pd.DataFrame(columns=["q", "r", *values, "points", "lon", "lat"])
    x, y = _FWD.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    q, r = hex_index(np.asarray(x), np.asarray(y), size_m)
    g = df[values].assign(q=q, r=r, points=1)
    out = g.groupby(["q", "r"], as_index=False)[[*values, "points"]].sum()
    cx, cy = hex_center(out["q"].to_numpy(), out["r"].to_numpy(), size_m)
    out["lon"], out["lat"] = _INV.transform(cx, cy)
    return out
