"""Loader for the Tari'ak Lebanon traffic dataset (ODbL-1.0, attribute tari2ak.com).

Schema (datapackage.json): Date, Time (Asia/Beirut), "Coordinate (Lon, Lat)",
Course (deg, negative = invalid), Velocity, StreetID (OSM way id).

Velocity units: the README says m/s, but the published values are km/h. They top out at
exactly 120 with median 42 and 90th percentile 84; read as m/s, 29% of all points would
exceed 216 km/h. So no conversion is applied (checked 2026-12-06 on HF revision a237763).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COORD_COL = "Coordinate (Lon, Lat)"
TIMEZONE = "Asia/Beirut"
# Lebanon bounding box with a small margin (lon_min, lat_min, lon_max, lat_max)
LEBANON_BBOX = (35.0, 32.9, 36.7, 34.75)


def parse_coordinates(series: pd.Series) -> pd.DataFrame:
    """Split "(lon, lat)" or "lon,lat" strings into float columns lon, lat."""
    parts = series.astype(str).str.strip("() ").str.split(",", n=1, expand=True)
    return pd.DataFrame(
        {"lon": pd.to_numeric(parts[0], errors="coerce"),
         "lat": pd.to_numeric(parts[1], errors="coerce")},
        index=series.index,
    )


def clean_velocities(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw velocities frame. Does not drop rows silently: adds QC flags."""
    df = pd.DataFrame(index=raw.index)
    ts = pd.to_datetime(raw["Date"].astype(str) + " " + raw["Time"].astype(str), errors="coerce")
    df["observed_at"] = ts.dt.tz_localize(TIMEZONE, ambiguous="NaT", nonexistent="NaT")
    df[["lon", "lat"]] = parse_coordinates(raw[COORD_COL])
    course = pd.to_numeric(raw.get("Course"), errors="coerce")
    df["course_deg"] = course.where(course >= 0)
    df["speed_kmh"] = pd.to_numeric(raw["Velocity"], errors="coerce")  # already km/h
    street_col = "StreetID" if "StreetID" in raw else "Street ID"
    df["osm_way_id"] = raw[street_col].astype("string")

    lon_min, lat_min, lon_max, lat_max = LEBANON_BBOX
    df["qc_in_bbox"] = df["lon"].between(lon_min, lon_max) & df["lat"].between(lat_min, lat_max)
    df["qc_valid_time"] = df["observed_at"].notna()
    df["qc_plausible_speed"] = df["speed_kmh"].between(0, 250)
    df["qc_ok"] = df[["qc_in_bbox", "qc_valid_time", "qc_plausible_speed"]].all(axis=1)
    return df


def load_velocities(path: Path, nrows: int | None = None) -> pd.DataFrame:
    raw = pd.read_csv(path, nrows=nrows, skipinitialspace=True)
    # The published header has a tab inside "Coordinate	 (Lon, Lat)" and calls the street
    # column "OSM ID" (values like "way/262256295"); normalise both.
    raw.columns = [" ".join(str(c).split()) for c in raw.columns]
    raw = raw.rename(columns={"OSM ID": "StreetID"})
    if "StreetID" in raw:
        raw["StreetID"] = raw["StreetID"].astype(str).str.removeprefix("way/")
    return clean_velocities(raw)


def qc_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "pct_ok": float(np.round(df["qc_ok"].mean() * 100, 2)) if len(df) else 0.0,
        "first": str(df["observed_at"].min()),
        "last": str(df["observed_at"].max()),
        "unique_ways": int(df["osm_way_id"].nunique()),
    }
