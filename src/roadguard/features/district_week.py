"""District-by-week panel for Task A (accident risk forecasting).

Unit: caza (26 districts) x ISO week (Monday 00:00 Asia/Beirut). Target: number of
LOCR reports posted that week in that caza.

Leakage rule: every feature for week ``t`` uses only information available before
week ``t`` starts (counts from weeks ``< t``, the calendar, and static road network
features from a map snapshot taken before the modelling window).

Reporting volume: LOCR posts fall sharply after 2019. ``national_roll_mean_13`` (national
reports over the previous 13 weeks) tracks the current reporting level, and the optional
``reporting_regime`` flag (1 from the window's ``regime_break`` on, see
``roadguard.periods``) lets the model shift its baseline for the post-2020 period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from roadguard.ingestion.locr import CAZA_CODES

TARGET = "count"
HISTORY_FEATURES = [
    "lag_1", "lag_2", "lag_4", "roll_mean_4", "roll_mean_13", "roll_mean_52",
    "national_lag_1", "national_roll_mean_4", "national_roll_mean_13", "caza_share_hist",
]
REGIME_FEATURE = "reporting_regime"
CALENDAR_FEATURES = ["woy_sin", "woy_cos", "woy_sin2", "woy_cos2"]
ROAD_FEATURES = ["log_road_km_total", "road_density_km_per_km2", "major_road_share"]


def weekly_counts(reports: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Complete caza x week grid of report counts (zeros included)."""
    df = reports.dropna(subset=["caza_code", "posted_at"])
    week = df["posted_at"].dt.to_period("W-SUN").dt.start_time
    counts = df.groupby([df["caza_code"], week]).size()
    weeks = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="W-MON")
    idx = pd.MultiIndex.from_product([sorted(CAZA_CODES), weeks], names=["caza_code", "week"])
    counts.index.names = ["caza_code", "week"]
    return counts.reindex(idx, fill_value=0).rename(TARGET).reset_index()


def add_history_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Lagged and rolling counts. Everything is shifted by one week first."""
    p = panel.sort_values(["caza_code", "week"]).copy()
    g = p.groupby("caza_code")[TARGET]
    past = g.shift(1)
    p["lag_1"] = past
    p["lag_2"] = g.shift(2)
    p["lag_4"] = g.shift(4)
    by = p.assign(_past=past).groupby("caza_code")["_past"]
    p["roll_mean_4"] = by.transform(lambda s: s.rolling(4, min_periods=4).mean())
    p["roll_mean_13"] = by.transform(lambda s: s.rolling(13, min_periods=13).mean())
    p["roll_mean_52"] = by.transform(lambda s: s.rolling(52, min_periods=13).mean())
    p["hist_weeks"] = by.transform(lambda s: s.expanding().count())

    national = p.groupby("week")[TARGET].sum().sort_index()
    nat_past = national.shift(1)
    p["national_lag_1"] = p["week"].map(nat_past)
    p["national_roll_mean_4"] = p["week"].map(nat_past.rolling(4, min_periods=4).mean())
    p["national_roll_mean_13"] = p["week"].map(nat_past.rolling(13, min_periods=13).mean())
    caza_cum = by.transform(lambda s: s.expanding().sum())
    nat_cum = p["week"].map(nat_past.expanding().sum())
    p["caza_share_hist"] = caza_cum / nat_cum.where(nat_cum > 0)
    return p


def add_calendar_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    woy = p["week"].dt.isocalendar().week.astype(float)
    angle = 2 * np.pi * woy / 52.18
    p["woy_sin"], p["woy_cos"] = np.sin(angle), np.cos(angle)
    p["woy_sin2"], p["woy_cos2"] = np.sin(2 * angle), np.cos(2 * angle)
    return p


def add_road_features(panel: pd.DataFrame, roads_by_caza: pd.DataFrame) -> pd.DataFrame:
    r = roads_by_caza.copy()
    r["log_road_km_total"] = np.log1p(r["road_km_total"])
    cols = ["caza_code", "area_km2", "road_km_total", "road_km_major", *ROAD_FEATURES]
    return panel.merge(r[cols], on="caza_code", how="left", validate="many_to_one")


def build_panel(reports: pd.DataFrame, roads_by_caza: pd.DataFrame, start: str, end: str,
                min_history_weeks: int = 13, regime_break: str | None = None) -> pd.DataFrame:
    """Full feature panel; rows without ``min_history_weeks`` of history are dropped.

    Weeks run from the Monday ``start`` to the Monday ``end`` (both included).
    """
    p = weekly_counts(reports, start, end)
    p = add_history_features(p)
    p = add_calendar_features(p)
    p = add_road_features(p, roads_by_caza)
    p["caza"] = p["caza_code"].map(CAZA_CODES)
    p[REGIME_FEATURE] = (0.0 if regime_break is None
                         else (p["week"] >= pd.Timestamp(regime_break)).astype(float))
    p = p[p["hist_weeks"] >= min_history_weeks].reset_index(drop=True)
    return p


def feature_columns(regime: bool = False) -> list[str]:
    """Model features; ``regime`` adds the post-2020 reporting flag."""
    extra = [REGIME_FEATURE] if regime else []
    return HISTORY_FEATURES + CALENDAR_FEATURES + ROAD_FEATURES + extra
