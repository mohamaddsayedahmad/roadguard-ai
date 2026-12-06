"""Tari'ak probe-speed features per caza (ODbL-1.0, attribute tari2ak.com).

Tari'ak points come from app users, so their volume tracks app use, not traffic flow.
Features therefore describe *speeds*, not counts, and are of two kinds:

* static caza profile from points observed before ``profile_end`` (the training cut-off):
  median speed, 85th percentile speed, share of points above 80 km/h, and speed spread;
* previous-week speeds per caza (``*_prev_week``), filled with the caza's static value
  when the caza has too few points that week.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

MIN_POINTS_WEEK = 30
FAST_KMH = 80.0
MOVING_KMH = 5.0  # below this a point is treated as stopped and ignored

TRAFFIC_STATIC = ["speed_p50_kmh", "speed_p85_kmh", "share_over_80", "speed_iqr_kmh"]
TRAFFIC_PREV = ["speed_p50_prev_week", "share_over_80_prev_week"]


def points_by_caza(points: pd.DataFrame, districts: gpd.GeoDataFrame) -> pd.DataFrame:
    """QC-passed moving points with a caza code (``points`` from ``clean_velocities``)."""
    p = points[points["qc_ok"] & (points["speed_kmh"] >= MOVING_KMH)]
    gdf = gpd.GeoDataFrame(p[["observed_at", "speed_kmh"]],
                           geometry=gpd.points_from_xy(p["lon"], p["lat"]), crs=4326)
    j = gpd.sjoin(gdf, districts[["caza_code", "geometry"]], predicate="within")
    out = pd.DataFrame({"observed_at": j["observed_at"].dt.tz_convert("Asia/Beirut")
                        .dt.tz_localize(None),
                        "speed_kmh": j["speed_kmh"], "caza_code": j["caza_code"]})
    return out.reset_index(drop=True)


def _summ(s: pd.Series) -> pd.Series:
    return pd.Series({
        "speed_p50_kmh": s.median(),
        "speed_p85_kmh": s.quantile(0.85),
        "share_over_80": (s > FAST_KMH).mean(),
        "speed_iqr_kmh": s.quantile(0.75) - s.quantile(0.25),
        "n_points": float(len(s)),
    })


def static_profile(pts: pd.DataFrame, profile_end: str) -> pd.DataFrame:
    before = pts[pts["observed_at"] < pd.Timestamp(profile_end)]
    return before.groupby("caza_code")["speed_kmh"].apply(_summ).unstack().reset_index()


def weekly_prev(pts: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """Previous-week speeds per caza-week, falling back to the static profile."""
    p = pts.assign(week=pts["observed_at"].dt.to_period("W-SUN").dt.start_time)
    w = p.groupby(["caza_code", "week"])["speed_kmh"].agg(
        speed_p50="median", share_over_80=lambda s: (s > FAST_KMH).mean(), n="size")
    w = w[w["n"] >= MIN_POINTS_WEEK].reset_index()
    w["week"] = w["week"] + pd.Timedelta(weeks=1)
    w = w.rename(columns={"speed_p50": "speed_p50_prev_week",
                          "share_over_80": "share_over_80_prev_week"})
    return w[["caza_code", "week", *TRAFFIC_PREV]]


def add_traffic_features(panel: pd.DataFrame, static: pd.DataFrame,
                         prev: pd.DataFrame) -> pd.DataFrame:
    p = panel.merge(static[["caza_code", *TRAFFIC_STATIC]], on="caza_code", how="left")
    p = p.merge(prev, on=["caza_code", "week"], how="left")
    p["traffic_prev_week_observed"] = p["speed_p50_prev_week"].notna().astype(float)
    p["speed_p50_prev_week"] = p["speed_p50_prev_week"].fillna(p["speed_p50_kmh"])
    p["share_over_80_prev_week"] = p["share_over_80_prev_week"].fillna(p["share_over_80"])
    # A caza with no points at all before the cut-off gets the median caza profile.
    for c in TRAFFIC_STATIC + TRAFFIC_PREV:
        p[c] = p[c].fillna(np.nanmedian(static[c]) if c in static else p[c].median())
    return p
