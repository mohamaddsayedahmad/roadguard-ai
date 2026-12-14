"""Crash-level features for Task B: P(fatal | casualty crash, X).

Population: LOCR reports with at least one casualty (``injurednb_acc > 0`` or
``victimnb_acc > 0``). Label: ``fatal`` = at least one death. Reports with no casualty are
left out: in LOCR they mix property-damage crashes with reports that just do not state
the outcome, so they cannot stand for "no injury".

Features describe the crash, its time and place, never the report text itself (the text
states the outcome). Crash type and vehicle counts are the publisher's own fields.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

TYPE_TOKENS = {"Cars": "n_cars", "Bikes": "n_bikes", "Trucks": "n_trucks"}
CATEGORY_GROUPS = {
    "Vehicle-Pedestrian": "pedestrian", "Motorcycle-Pedestrian": "pedestrian",
    "Truck-Pedestrian": "pedestrian",
    "Vehicle-Motorcycle": "motorcycle", "Motorcycle-Motorcycle": "motorcycle",
    "Truck-Motorcycle": "truck_motorcycle", "Motorcycle-Barrier": "motorcycle",
    "Vehicle-Truck": "truck", "Truck-Truck": "truck", "Truck-Barrier": "truck",
    "Vehicle-Vehicle": "vehicle_vehicle", "Vehicle-Barrier": "single_vehicle",
    "Other": "other",
}
NUMERIC = [
    "hour_sin", "hour_cos", "is_night", "is_weekend", "month_sin", "month_cos",
    "n_cars", "n_bikes", "n_trucks", "has_barrier", "has_pedestrian", "type_not_detected",
    "mentions_highway", "mentions_road",
    "log_road_density", "major_road_share",
    "log_precip_mm_day", "rain_day", "t2m_c_day",
]
CATEGORICAL = ["category_group", "source_acc", "caza_code"]
# 1 for crashes posted after the window's regime break (2021 on): far fewer crashes are
# posted then and a larger share of them are fatal, a reporting change the model must see.
REGIME_FEATURE = "reporting_regime"


def numeric_features(regime: bool = False) -> list[str]:
    return NUMERIC + ([REGIME_FEATURE] if regime else [])


def parse_vehicle_types(type_acc: str | None) -> dict[str, float]:
    """'1-Bikes, 2-Cars' -> counts; 'Barriers', 'Human', 'not detected' -> flags."""
    out = {v: 0.0 for v in TYPE_TOKENS.values()}
    out.update(has_barrier=0.0, has_pedestrian=0.0, type_not_detected=0.0)
    if not isinstance(type_acc, str) or type_acc.strip() == "not detected":
        out["type_not_detected"] = 1.0
        return out
    for tok in (t.strip() for t in type_acc.split(",")):
        m = re.fullmatch(r"(\d+)-(\w+)", tok)
        if m and m.group(2) in TYPE_TOKENS:
            out[TYPE_TOKENS[m.group(2)]] += float(m.group(1))
        elif tok == "Barriers":
            out["has_barrier"] = 1.0
        elif tok == "Human":
            out["has_pedestrian"] = 1.0
    return out


def build_crashes(reports: pd.DataFrame, roads_by_caza: pd.DataFrame,
                  weather_daily: pd.DataFrame | None, start: str, end: str,
                  regime_break: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per casualty crash between ``start`` and ``end`` (post dates)."""
    df = reports[(reports["posted_at"] >= start) & (reports["posted_at"] < end)]
    df = df[(df["injurednb_acc"] > 0) | (df["victimnb_acc"] > 0)]
    df = df.drop_duplicates(subset="text_acc", keep="first").copy()
    df = df[df["caza_code"].notna()]
    df["fatal"] = (df["victimnb_acc"] > 0).astype(int)

    t = df["posted_at"]
    hour = t.dt.hour + t.dt.minute / 60
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["is_night"] = ((t.dt.hour >= 20) | (t.dt.hour < 6)).astype(float)
    df["is_weekend"] = t.dt.day_of_week.isin([5, 6]).astype(float)  # Saturday, Sunday
    df["month_sin"] = np.sin(2 * np.pi * t.dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * t.dt.month / 12)
    df[REGIME_FEATURE] = (0.0 if regime_break is None
                          else (t >= pd.Timestamp(regime_break)).astype(float))

    types = pd.DataFrame([parse_vehicle_types(v) for v in df["type_acc"]], index=df.index)
    df = df.join(types)
    df["category_group"] = df["category_acc"].map(CATEGORY_GROUPS).fillna("other")
    df["mentions_highway"] = df["mentions_highway"].astype(float)
    df["mentions_road"] = df["mentions_road"].astype(float)

    r = roads_by_caza.set_index("caza_code")
    df["log_road_density"] = np.log(df["caza_code"].map(r["road_density_km_per_km2"]))
    df["major_road_share"] = df["caza_code"].map(r["major_road_share"])

    if weather_daily is not None:
        w = weather_daily.rename(columns={"precip_mm": "precip_mm_day", "t2m_c": "t2m_c_day"})
        df["day"] = t.dt.normalize()
        df = df.merge(w[["caza_code", "day", "precip_mm_day", "t2m_c_day"]],
                      on=["caza_code", "day"], how="left")
        df["rain_day"] = (df["precip_mm_day"] >= 1.0).astype(float)
        df["log_precip_mm_day"] = np.log1p(df["precip_mm_day"])
    return df.reset_index(drop=True)
