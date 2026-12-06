"""ERA5-Land daily weather per caza, and weekly weather features.

Inputs are the per-caza zips from ``pipelines/fetch_era5.py``: hourly ``t2m`` (kelvin)
and hourly ``tp`` (metres, already per hour in the time-series product) at one land
grid point per caza, times in UTC.

Two kinds of weekly features, kept apart on purpose:

* ``*_prev_week``: observed in the week before the target week. Known when the forecast
  is issued, so usable in production.
* ``*_same_week``: observed during the target week. Stands in for a perfect weather
  forecast; it measures how much weather *could* add, not what a deployed model gets.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIN_DAY_MM = 1.0
DRY_SPELL_DAYS = 28


def read_point_zip(path: Path) -> pd.DataFrame:
    """Hourly frame (valid_time UTC, t2m, tp) from one time-series zip."""
    frames = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            df = pd.read_csv(io.BytesIO(zf.read(name)), parse_dates=["valid_time"])
            var = "t2m" if "t2m" in df else "tp"
            frames.append(df.set_index("valid_time")[[var]])
    return pd.concat(frames, axis=1).sort_index()


def daily_by_caza(paths: list[Path]) -> pd.DataFrame:
    """One row per caza and Beirut-local day: precip_mm (sum), t2m_c (mean)."""
    out = []
    for path in paths:
        code = Path(path).name.split("_")[1]
        h = read_point_zip(Path(path))
        local = h.index.tz_localize("UTC").tz_convert("Asia/Beirut").tz_localize(None)
        h.index = local.normalize()
        d = h.groupby(level=0).agg(precip_mm=("tp", lambda s: s.sum(min_count=20) * 1000),
                                   t2m_c=("t2m", lambda s: s.mean() - 273.15),
                                   hours=("t2m", "count"))
        d = d[d["hours"] >= 20].drop(columns="hours")
        out.append(d.rename_axis("day").reset_index().assign(caza_code=code))
    daily = pd.concat(out, ignore_index=True)
    return daily.sort_values(["caza_code", "day"]).reset_index(drop=True)


def weekly_weather(daily: pd.DataFrame) -> pd.DataFrame:
    """Weekly sums/means per caza plus same-week and previous-week feature columns."""
    d = daily.sort_values(["caza_code", "day"]).copy()
    d["rain_day"] = (d["precip_mm"] >= RAIN_DAY_MM).astype(float)
    # Dry spell: no rain day in the previous DRY_SPELL_DAYS days (known before the day).
    d["dry_before"] = d.groupby("caza_code")["rain_day"].transform(
        lambda s: s.shift(1).rolling(DRY_SPELL_DAYS, min_periods=DRY_SPELL_DAYS).sum() == 0)
    d["first_rain"] = (d["rain_day"] == 1) & d["dry_before"]
    d["week"] = d["day"].dt.to_period("W-SUN").dt.start_time
    w = d.groupby(["caza_code", "week"]).agg(
        precip_mm=("precip_mm", "sum"), rain_days=("rain_day", "sum"),
        t2m_c=("t2m_c", "mean"), first_rain=("first_rain", "max"), n_days=("day", "size"))
    w = w[w["n_days"] == 7].drop(columns="n_days").reset_index()
    w["first_rain"] = w["first_rain"].astype(float)
    w["log_precip_mm"] = np.log1p(w["precip_mm"])

    same = w.rename(columns={c: f"{c}_same_week" for c in
                             ("log_precip_mm", "rain_days", "t2m_c", "first_rain")})
    prev = w.copy()
    prev["week"] = prev["week"] + pd.Timedelta(weeks=1)
    prev = prev.rename(columns={c: f"{c}_prev_week" for c in
                                ("log_precip_mm", "rain_days", "t2m_c", "first_rain")})
    keep_same = ["caza_code", "week", *[c for c in same if c.endswith("_same_week")]]
    keep_prev = ["caza_code", "week", *[c for c in prev if c.endswith("_prev_week")]]
    return same[keep_same].merge(prev[keep_prev], on=["caza_code", "week"], how="outer")


WEATHER_PREV = ["log_precip_mm_prev_week", "rain_days_prev_week", "t2m_c_prev_week",
                "first_rain_prev_week"]
WEATHER_SAME = ["log_precip_mm_same_week", "rain_days_same_week", "t2m_c_same_week",
                "first_rain_same_week"]
