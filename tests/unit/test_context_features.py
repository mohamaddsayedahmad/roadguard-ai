"""Leakage checks for weekly weather and traffic features (toy inputs, not data)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("geopandas")

from roadguard.features.traffic import add_traffic_features, static_profile, weekly_prev  # noqa: E402
from roadguard.features.weather import weekly_weather  # noqa: E402


def test_weekly_weather_prev_week_is_shifted_and_first_rain():
    days = pd.date_range("2016-01-04", periods=7 * 6, freq="D")  # 6 Monday-start weeks
    precip = np.zeros(len(days))
    precip[35] = 10.0  # Monday of week 6, after 35 dry days
    daily = pd.DataFrame({"caza_code": "10", "day": days, "precip_mm": precip, "t2m_c": 15.0})
    w = weekly_weather(daily).set_index("week")
    wk6 = pd.Timestamp("2016-02-08")
    assert w.loc[wk6, "rain_days_same_week"] == 1
    assert w.loc[wk6, "first_rain_same_week"] == 1
    assert w.loc[pd.Timestamp("2016-02-01"), "rain_days_same_week"] == 0
    # The rain shows up in the previous-week columns only for the week after.
    assert w.loc[wk6, "rain_days_prev_week"] == 0
    assert w.loc[wk6 + pd.Timedelta(weeks=1), "rain_days_prev_week"] == 1


def test_traffic_profile_ignores_points_after_cutoff():
    t = pd.to_datetime(["2017-06-05 08:00"] * 40 + ["2018-03-05 08:00"] * 40)
    pts = pd.DataFrame({"observed_at": t, "caza_code": "10",
                        "speed_kmh": [50.0] * 40 + [120.0] * 40})
    static = static_profile(pts, "2018-01-01")
    assert static.loc[0, "speed_p50_kmh"] == 50.0
    prev = weekly_prev(pts, static)
    # Points from the week of 2018-03-05 become features for the week of 2018-03-12.
    assert prev["week"].tolist() == [pd.Timestamp("2017-06-12"), pd.Timestamp("2018-03-12")]
    panel = pd.DataFrame({"caza_code": "10", "week": pd.to_datetime(["2018-03-05",
                                                                     "2018-03-12"])})
    out = add_traffic_features(panel, static, prev)
    assert out["speed_p50_prev_week"].tolist() == [50.0, 120.0]  # first falls back to profile
    assert out["traffic_prev_week_observed"].tolist() == [0.0, 1.0]
