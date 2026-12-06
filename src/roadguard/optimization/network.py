"""Drive-time road graph from OSM lines, for emergency-response travel times.

Assumptions (stated in the report):
* Ambulance speeds by road class are fixed (``SPEED_KMH``), times a congestion factor.
  No live traffic. Ambulances are allowed both directions on one-way streets.
* Nodes are line vertices; lines that share a vertex are connected. Vertices are matched
  at 1e-7 degrees (about 1 cm).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from roadguard.geospatial.districts import METRIC_CRS

SPEED_KMH = {
    "motorway": 90, "motorway_link": 50, "trunk": 70, "trunk_link": 45,
    "primary": 55, "primary_link": 40, "secondary": 45, "secondary_link": 35,
    "tertiary": 40, "tertiary_link": 30, "unclassified": 30, "residential": 25,
    "living_street": 15, "service": 15, "road": 25,
}


class RoadGraph:
    def __init__(self, roads: gpd.GeoDataFrame, speed_factor: float = 1.0):
        r = roads[roads["fclass"].isin(SPEED_KMH)].to_crs(METRIC_CRS)
        r = r.explode(index_parts=False, ignore_index=True)
        coords, line = shapely.get_coordinates(r.geometry.to_numpy(), return_index=True)
        key = np.round(coords, 2)  # metres: 1 cm matching
        codes, uniq = pd.factorize(pd.MultiIndex.from_arrays([key[:, 0], key[:, 1]]))
        same = line[1:] == line[:-1]
        a, b = codes[:-1][same], codes[1:][same]
        seg = np.hypot(*(coords[1:][same] - coords[:-1][same]).T)
        speed = r["fclass"].map(SPEED_KMH).to_numpy(float)[line[:-1][same]] * speed_factor
        minutes = seg / 1000 / speed * 60
        n = len(uniq)
        g = coo_matrix((np.r_[minutes, minutes], (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        g = csr_matrix(g)
        g.sum_duplicates()
        _, labels = connected_components(g, directed=False)
        keep = labels == np.bincount(labels).argmax()
        self.xy = np.column_stack([uniq.get_level_values(0), uniq.get_level_values(1)])
        self.graph = g
        self.main = np.flatnonzero(keep)
        self._tree = cKDTree(self.xy[self.main])

    @property
    def n_nodes(self) -> int:
        return len(self.main)

    def snap(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest node of the main component, and the straight-line distance in metres."""
        pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(METRIC_CRS)
        d, i = self._tree.query(np.column_stack([pts.x, pts.y]))
        return self.main[i], d

    def times(self, sources: np.ndarray, targets: np.ndarray, limit: float = 240.0,
              chunk: int = 40) -> np.ndarray:
        """Minutes from each source node to each target node (inf beyond ``limit``)."""
        out = np.empty((len(sources), len(targets)))
        for s in range(0, len(sources), chunk):
            d = dijkstra(self.graph, directed=False, indices=sources[s:s + chunk], limit=limit)
            out[s:s + chunk] = d[:, targets]
        return out
