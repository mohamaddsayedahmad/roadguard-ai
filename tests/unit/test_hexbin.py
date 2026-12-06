"""Hexagonal binning used by the dashboard's command map."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyproj")
from roadguard.geospatial.hexbin import hex_center, hex_index, hexbin  # noqa: E402


def test_centres_map_back_to_their_own_hexagon():
    q = np.array([0, 1, -3, 7, -2])
    r = np.array([0, -1, 4, 2, -5])
    x, y = hex_center(q, r, 2500)
    q2, r2 = hex_index(x, y, 2500)
    assert (q2 == q).all() and (r2 == r).all()


def test_points_go_to_the_nearest_centre():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-50_000, 50_000, (2, 2000))
    q, r = hex_index(x, y, 2500)
    cx, cy = hex_center(q, r, 2500)
    # Inside a hexagon no point is farther from its centre than the circumradius.
    assert np.hypot(x - cx, y - cy).max() <= 2500 + 1e-6


def test_hexbin_sums_values_and_keeps_totals():
    df = pd.DataFrame({"lon": [35.50, 35.5001, 35.90, 36.20],
                       "lat": [33.89, 33.8901, 34.40, 34.00],
                       "reports": [3, 2, 5, 1], "fatal": [0, 1, 0, 0]})
    out = hexbin(df, ["reports", "fatal"])
    assert out["reports"].sum() == 11 and out["fatal"].sum() == 1
    assert out["points"].sum() == 4 and len(out) == 3
    # The two points 10 m apart share a hexagon: 3 + 2 reports, 2 points.
    pair = out[out["points"] == 2].iloc[0]
    assert pair["reports"] == 5 and pair["fatal"] == 1
    assert out["lon"].between(35, 37).all() and out["lat"].between(33, 35).all()


def test_hexbin_empty():
    out = hexbin(pd.DataFrame(columns=["lon", "lat", "reports"]), ["reports"])
    assert out.empty and "lon" in out.columns
