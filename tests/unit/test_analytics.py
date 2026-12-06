"""Hot-spot statistics and junction counting (toy inputs, not data)."""

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, box  # noqa: E402

from roadguard.analytics.hotspots import eb_rate, gi_star, gi_star_pvalues, queen_weights  # noqa: E402
from roadguard.geospatial.road_network import junction_points  # noqa: E402


def grid(n: int = 5):
    cells = [box(x * 0.1, y * 0.1, (x + 1) * 0.1, (y + 1) * 0.1)
             for y in range(n) for x in range(n)]
    return gpd.GeoDataFrame(geometry=cells, crs=4326)


def test_queen_weights_count_corners():
    w = queen_weights(grid(3))
    assert w[4].sum() == 8  # centre cell touches all others
    assert w[0].sum() == 3  # corner cell: two edges and one corner


def test_gi_star_flags_a_high_cluster():
    g = grid(5)
    w = queen_weights(g)
    x = np.ones(25)
    x[[0, 1, 5, 6]] = 10.0  # high values in one corner
    z = gi_star(x, w)
    p = gi_star_pvalues(x, w, n_perm=999)
    assert z[0] > 2 and p[0] < 0.05
    assert z[24] < 0


def test_junctions_need_three_road_ends():
    lines = gpd.GeoSeries([
        LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)]),  # continuation at (1,0)
        LineString([(2, 0), (2, 1)]), LineString([(2, -1), (2, 0)]),  # T at (2,0)
        LineString([(5, -1), (5, 0), (5, 1)]), LineString([(4, 0), (5, 0)]),  # T on a through road
    ], crs=4326)
    j = junction_points(lines)
    assert sorted(zip(j["x"], j["y"], strict=True)) == [(2.0, 0.0), (5.0, 0.0)]


def test_eb_rate_shrinks_small_districts_more():
    # Raw rates 1.0, 1.0 and 0.5; the overall rate is 151 / 201.
    r = eb_rate(np.array([100, 1, 50]), np.array([100, 1, 100]))
    overall = 151 / 201
    assert abs(r[1] - overall) < abs(r[0] - overall)
