"""District road-network characteristics beyond length: road class mix, junctions,
speed-limit tags and structures.

Geofabrik free shapefiles keep only some OSM tags (fclass, maxspeed, oneway, bridge,
tunnel). Street lighting (``lit``) is not among them, so it is not measured here.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from roadguard.geospatial.districts import DRIVABLE, METRIC_CRS, assign_caza

CLASS_GROUPS = {
    "motorway_trunk": {"motorway", "trunk", "motorway_link", "trunk_link"},
    "primary": {"primary", "primary_link"},
    "secondary_tertiary": {"secondary", "tertiary", "secondary_link", "tertiary_link"},
    "local": {"residential", "unclassified", "living_street", "service", "road"},
}


def junction_points(lines: gpd.GeoSeries, decimals: int = 7) -> pd.DataFrame:
    """Nodes where three or more road ends meet.

    Each vertex counts 1 for a line that ends there and 2 for a line passing through it,
    so a plain continuation of one road into the next (degree 2) is not a junction.
    """
    coords, idx = shapely.get_coordinates(lines.to_numpy(), return_index=True)
    df = pd.DataFrame({"x": coords[:, 0].round(decimals), "y": coords[:, 1].round(decimals),
                       "line": idx})
    df = df.drop_duplicates()  # a closed ring repeats its first vertex
    pos = df.groupby("line").cumcount()
    size = df.groupby("line")["line"].transform("size")
    df["deg"] = np.where((pos == 0) | (pos == size - 1), 1, 2)
    nodes = df.groupby(["x", "y"])["deg"].sum().reset_index()
    return nodes[nodes["deg"] >= 3].reset_index(drop=True)


def parse_maxspeed(v) -> float:
    """Geofabrik stores maxspeed as an integer km/h, 0 when untagged."""
    try:
        s = float(v)
    except (TypeError, ValueError):
        return np.nan
    return s if s > 0 else np.nan


def network_features_by_caza(roads: gpd.GeoDataFrame,
                             districts: gpd.GeoDataFrame) -> pd.DataFrame:
    r = roads[roads["fclass"].isin(DRIVABLE)].copy()
    r["caza_code"] = assign_caza(r, districts)
    r = r[r["caza_code"].notna()]
    r["km"] = r.to_crs(METRIC_CRS).length / 1000
    group = {c: g for g, cs in CLASS_GROUPS.items() for c in cs}
    r["group"] = r["fclass"].map(group)
    r["maxspeed_kmh"] = r["maxspeed"].map(parse_maxspeed)
    r["is_bridge_tunnel"] = (r["bridge"].eq("T") | r["tunnel"].eq("T")).astype(float)
    r["is_oneway"] = r["oneway"].isin(["F", "T"]).astype(float)

    out = districts.set_index("caza_code")[["caza", "area_km2"]].copy()
    km = r.pivot_table(index="caza_code", columns="group", values="km", aggfunc="sum",
                       fill_value=0.0)
    out["road_km"] = r.groupby("caza_code")["km"].sum()
    for g in CLASS_GROUPS:
        out[f"share_{g}"] = km.get(g, 0.0) / out["road_km"]

    j = junction_points(r.geometry)
    jg = gpd.GeoDataFrame(j, geometry=gpd.points_from_xy(j["x"], j["y"]), crs=4326)
    jg["caza_code"] = assign_caza(jg, districts)
    out["junctions"] = jg.groupby("caza_code").size()
    out["junctions"] = out["junctions"].fillna(0)
    out["junctions_per_road_km"] = out["junctions"] / out["road_km"]
    out["junctions_per_km2"] = out["junctions"] / out["area_km2"]

    tagged = r[r["maxspeed_kmh"].notna()]
    out["maxspeed_tagged_share"] = tagged.groupby("caza_code")["km"].sum() / out["road_km"]
    w = tagged.assign(wk=tagged["maxspeed_kmh"] * tagged["km"]).groupby("caza_code")
    out["maxspeed_mean_kmh"] = w["wk"].sum() / w["km"].sum()
    out["maxspeed_tagged_share"] = out["maxspeed_tagged_share"].fillna(0.0)
    for col in ("is_bridge_tunnel", "is_oneway"):
        s = r.assign(v=r[col] * r["km"]).groupby("caza_code")["v"].sum() / out["road_km"]
        out[col.replace("is_", "share_")] = s
    out["road_density_km_per_km2"] = out["road_km"] / out["area_km2"]
    return out.reset_index()
