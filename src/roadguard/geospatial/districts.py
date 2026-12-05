"""District (caza) boundaries and district-level road-network summaries.

Metric work uses EPSG:32636 (UTM 36N), as in ``database/schema.sql``.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from roadguard.ingestion.locr import CAZA_CODES, GEOBOUNDARIES_TO_CAZA

METRIC_CRS = 32636

# OSM highway classes grouped for features. Links count with their parent class.
MAJOR = {"motorway", "trunk", "primary", "motorway_link", "trunk_link", "primary_link"}
SECONDARY = {"secondary", "tertiary", "secondary_link", "tertiary_link"}
LOCAL = {"residential", "unclassified", "living_street", "service", "road"}
DRIVABLE = MAJOR | SECONDARY | LOCAL


def load_districts(path: Path) -> gpd.GeoDataFrame:
    """geoBoundaries LBN ADM2 -> one row per caza with code, name and area."""
    g = gpd.read_file(path).to_crs(4326)
    unknown = set(g["shapeName"]) - GEOBOUNDARIES_TO_CAZA.keys()
    if unknown:
        raise ValueError(f"Unmapped district names: {sorted(unknown)}")
    g["caza_code"] = g["shapeName"].map(GEOBOUNDARIES_TO_CAZA)
    g["caza"] = g["caza_code"].map(CAZA_CODES)
    g["area_km2"] = g.to_crs(METRIC_CRS).area / 1e6
    return g[["caza_code", "caza", "shapeName", "area_km2", "geometry"]]


def load_osm_roads(zip_path: Path) -> gpd.GeoDataFrame:
    """Roads layer of a Geofabrik free-shapefile zip, as single LineStrings."""
    roads = gpd.read_file(f"zip://{Path(zip_path).as_posix()}!gis_osm_roads_free_1.shp")
    roads = roads.to_crs(4326).explode(index_parts=False, ignore_index=True)
    roads = roads[roads.geometry.geom_type == "LineString"].copy()
    roads["osm_id"] = pd.to_numeric(roads["osm_id"], errors="coerce").astype("Int64")
    return roads


def assign_caza(gdf: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> pd.Series:
    """Caza code of each geometry's representative point (None outside Lebanon)."""
    pts = gpd.GeoDataFrame(geometry=gdf.geometry.representative_point(), crs=gdf.crs)
    joined = gpd.sjoin(pts, districts[["caza_code", "geometry"]], how="left",
                       predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined["caza_code"].reindex(gdf.index)


def road_features_by_caza(roads: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> pd.DataFrame:
    """Static road-network features per caza from drivable OSM roads."""
    r = roads[roads["fclass"].isin(DRIVABLE)].copy()
    r["caza_code"] = assign_caza(r, districts)
    r["km"] = r.to_crs(METRIC_CRS).length / 1000
    r["group"] = r["fclass"].map(
        lambda c: "major" if c in MAJOR else "secondary" if c in SECONDARY else "local")
    km = r.pivot_table(index="caza_code", columns="group", values="km", aggfunc="sum",
                       fill_value=0.0)
    for col in ("major", "secondary", "local"):
        if col not in km:
            km[col] = 0.0
    out = districts.set_index("caza_code")[["caza", "area_km2"]].join(km, how="left").fillna(0.0)
    out = out.rename(columns={"major": "road_km_major", "secondary": "road_km_secondary",
                              "local": "road_km_local"})
    out["road_km_total"] = out[["road_km_major", "road_km_secondary", "road_km_local"]].sum(axis=1)
    out["road_density_km_per_km2"] = out["road_km_total"] / out["area_km2"]
    out["major_road_share"] = out["road_km_major"] / out["road_km_total"].where(
        out["road_km_total"] > 0)
    return out.reset_index()
