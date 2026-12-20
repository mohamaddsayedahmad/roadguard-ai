"""Map layers and dispatch scenarios for the dashboard (models/layers/).

    python pipelines/export_dashboard_layers.py

Run after export_models.py and optimize_response.py. Writes:

* places.parquet: LOCR crash reports per gazetteer place and year, 2016-2019 (exact
  duplicate texts removed), with casualty and fatal counts. Points are place centroids,
  not crash locations.
* severity_test.parquet: the crashes of the served severity model's test period (Jul 2023 -
  Jul 2024 by default) with its probability and per-factor contributions (log-odds), for
  the explainer.
* routes.json: for the busiest severity-weighted crash place of each caza, the drive-time
  route on the OSM 2026 road graph from the nearest base of each plan, and on to the
  nearest hospital. Times use the same fixed speeds as the location study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

from roadguard.config import REPO_ROOT
from roadguard.ingestion.download import latest_download
from roadguard.ingestion.ems import parse_overpass
from roadguard.ingestion.locr import CAZA_CODES, enrich, read_locr_zip
from roadguard.periods import load_window
from roadguard.serving.severity import FEATURE_GROUPS, contributions, model_columns
from roadguard.serving.store import ArtifactStore, models_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_severity  # noqa: E402

START, END = "2016-01-01", "2020-01-01"  # crash places layer: 2016-2019
SNAP_LIMIT_M = 2000
ROUTE_LIMIT_MIN = 180.0


def export_places(out: Path) -> dict:
    accidents, locations = read_locr_zip(Path(latest_download("locr")["path"]))
    df = enrich(accidents, locations)
    df = df[(df["posted_at"] >= START) & (df["posted_at"] < END)]
    df = df.drop_duplicates(subset="text_acc", keep="first")
    df = df.dropna(subset=["lon_loc", "lat_loc", "caza_code"])
    df["year"] = df["posted_at"].dt.year
    df["casualty"] = ((df["injurednb_acc"] > 0) | (df["victimnb_acc"] > 0)).astype(int)
    df["fatal"] = (df["victimnb_acc"] > 0).astype(int)
    places = (df.groupby(["id_loc", "year"])
              .agg(name=("name_loc", "first"), caza_code=("caza_code", "first"),
                   lon=("lon_loc", "first"), lat=("lat_loc", "first"),
                   reports=("fatal", "size"), casualty=("casualty", "sum"),
                   fatal=("fatal", "sum"))
              .reset_index())
    places["caza"] = places["caza_code"].map(CAZA_CODES)
    places.to_parquet(out / "places.parquet", index=False)
    return {"places": int(places["id_loc"].nunique()), "reports": int(places["reports"].sum())}


def export_severity(out: Path, store: ArtifactStore) -> dict:
    """The served model's test-period crashes (2019 for the classic window)."""
    meta = store.metadata("severity")
    window = load_window(meta.get("window", {}).get("name", "classic"))
    crashes = train_severity.load(window)
    test = crashes[window.masks(crashes["posted_at"])["test"]].reset_index(drop=True)
    model = store.severity_model
    x = test[model_columns(store)]
    p = model.predict_proba(x)[:, 1]
    rows = [contributions(model, x.iloc[[i]]) for i in range(len(x))]
    contrib = pd.DataFrame(rows).add_prefix("c_")
    keep = ["posted_at", "caza_code", "category_group", "source_acc", "fatal", "n_cars",
            "n_bikes", "n_trucks", "has_pedestrian", "mentions_road", "mentions_highway",
            "precip_mm_day", "t2m_c_day"]
    table = test[[c for c in keep if c in test.columns]].copy()
    table["hour"] = test["posted_at"].dt.hour
    table["month"] = test["posted_at"].dt.month
    table["caza"] = table["caza_code"].map(CAZA_CODES)
    table["p_fatal"] = p
    table = pd.concat([table, contrib], axis=1)
    table.to_parquet(out / "severity_test.parquet", index=False)
    return {"test_crashes": int(len(table)), "test_label": window.label("test"),
            "groups": list(FEATURE_GROUPS)}


def route_coords(pred: np.ndarray, target: int, to_lonlat: Transformer, xy: np.ndarray):
    path = [target]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = path[::-1]  # source ... target
    lon, lat = to_lonlat.transform(xy[path, 0], xy[path, 1])
    km = float(np.hypot(*np.diff(xy[path], axis=0).T).sum() / 1000) if len(path) > 1 else 0.0
    return [[round(a, 5), round(b, 5)] for a, b in zip(lon, lat, strict=True)], km


def export_routes(out: Path, store: ArtifactStore) -> dict:
    from roadguard.geospatial.districts import load_osm_roads
    from roadguard.optimization.network import RoadGraph

    roads = load_osm_roads(Path(latest_download("osm_lebanon_2026")["path"]))
    g = RoadGraph(roads)
    to_lonlat = Transformer.from_crs(32636, 4326, always_xy=True)
    _, hospitals = parse_overpass(Path(latest_download("osm_ems_overpass")["path"]))
    hospitals["node"], hospitals["snap_m"] = g.snap(hospitals["lon"].to_numpy(),
                                                    hospitals["lat"].to_numpy())
    hospitals = hospitals[hospitals["snap_m"] < SNAP_LIMIT_M].reset_index(drop=True)

    plans = store.response_plans
    cands = pd.DataFrame(plans["candidates"])
    cands["node"], _ = g.snap(cands["lon"].to_numpy(), cands["lat"].to_numpy())
    demand = store.response_demand
    picks = demand.loc[demand.groupby("caza_code")["severity_weight"].idxmax()]
    picks = picks.sort_values("severity_weight", ascending=False)
    picks["node"], picks["snap_m"] = g.snap(picks["lon"].to_numpy(), picks["lat"].to_numpy())

    scenarios = []
    for _, place in picks.iterrows():
        dist, pred = dijkstra(g.graph, directed=False, indices=int(place["node"]),
                              return_predecessors=True, limit=ROUTE_LIMIT_MIN)
        h_t = dist[hospitals["node"].to_numpy()]
        h = int(np.argmin(h_t))
        hosp_coords, hosp_km = route_coords(pred, int(hospitals.loc[h, "node"]), to_lonlat,
                                            g.xy)
        entry = {"id_loc": int(place["id_loc"]), "name": str(place["name"]),
                 "caza_code": str(place["caza_code"]), "caza": str(place["caza"]),
                 "lon": float(place["lon"]), "lat": float(place["lat"]),
                 "crashes": int(place["crashes"]),
                 "severity_weight": float(place["severity_weight"]),
                 "hospital": {"name": str(hospitals.loc[h, "name"]) or "Hospital (unnamed)",
                              "lon": float(hospitals.loc[h, "lon"]),
                              "lat": float(hospitals.loc[h, "lat"]),
                              # path runs hospital -> scene; flip to scene -> hospital
                              "route": hosp_coords[::-1], "km": round(hosp_km, 2),
                              "minutes": round(float(h_t[h]), 2)},
                 "plans": {}}
        for pid, plan in plans["plans"].items():
            sites = cands.iloc[plan["sites"]]
            t = dist[sites["node"].to_numpy()]
            if not np.isfinite(t).any():
                continue
            k = int(np.argmin(t))
            site = sites.iloc[k]
            coords, km = route_coords(pred, int(site["node"]), to_lonlat, g.xy)
            entry["plans"][pid] = {
                "base": {"name": site["name"] or "", "provider": site["provider"],
                         "lon": float(site["lon"]), "lat": float(site["lat"])},
                "route": coords[::-1], "km": round(km, 2), "minutes": round(float(t[k]), 2)}
        scenarios.append(entry)
    (out / "routes.json").write_text(json.dumps({"scenarios": scenarios}, ensure_ascii=False),
                                     encoding="utf-8")
    return {"scenarios": len(scenarios), "hospitals": int(len(hospitals)),
            "graph_nodes": int(g.n_nodes)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-routes", action="store_true",
                    help="keep the existing routes.json (building the road graph is slow)")
    args = ap.parse_args(argv)
    out = models_dir() / "layers"
    out.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore()
    counts = {"places": export_places(out), "severity": export_severity(out, store)}
    if not args.skip_routes or not (out / "routes.json").exists():
        counts["routes"] = export_routes(out, store)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, cwd=REPO_ROOT).stdout.strip() or "nogit"
    meta = {"name": "layers", "version": f"{datetime.now(UTC):%Y%m%d}-{sha}",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "description": "Map layers and dispatch scenarios for the dashboard",
            "window": [START, END], "counts": counts,
            "notes": "Points are LOCR gazetteer place centroids, not crash locations. "
                     "Routes use fixed speeds by road class on OSM 2026-11-01.",
            "data": {s: latest_download(s)["sha256"][:16]
                     for s in ("locr", "osm_lebanon_2026", "osm_ems_overpass")}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
