"""Fetch ambulance, civil-defence and hospital locations in Lebanon from OSM (Overpass).

    python pipelines/fetch_ems_stations.py

Saves the raw Overpass JSON under data/raw/osm_ems_overpass/ (dated, never overwritten)
and records it in data/raw/MANIFEST.json. Only stations that OSM contributors have mapped
are returned; the response report says how many of each provider were found.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime

import requests

from roadguard.config import REPO_ROOT, data_config
from roadguard.ingestion.download import record_in_manifest

URL = "https://overpass-api.de/api/interpreter"
QUERY = """
[out:json][timeout:180];
area["ISO3166-1"="LB"][admin_level=2]->.lb;
(
  nwr["emergency"="ambulance_station"](area.lb);
  nwr["amenity"="ambulance_station"](area.lb);
  nwr["amenity"="fire_station"](area.lb);
  nwr["name"~"Red Cross|Croix-Rouge|الصليب الأحمر|Civil Defen|الدفاع المدني",i](area.lb);
  nwr["operator"~"Red Cross|Croix-Rouge|الصليب الأحمر|Civil Defen|الدفاع المدني",i](area.lb);
  nwr["amenity"="hospital"](area.lb);
);
out center tags;
"""


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    paths = data_config()["paths"]
    raw = REPO_ROOT / paths["raw"] / "osm_ems_overpass"
    dest = raw / f"overpass_ems_{datetime.now(UTC):%Y%m%d}.json"
    if dest.exists():
        raise FileExistsError(f"{dest} exists; raw data is immutable.")
    raw.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        r = requests.post(URL, data={"data": QUERY}, timeout=300,
                          headers={"User-Agent": "roadguard-ai research pipeline"})
        if r.status_code == 200:
            break
        time.sleep(10 * 2 ** attempt)
    r.raise_for_status()
    data = r.json()
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    entry = record_in_manifest(REPO_ROOT / paths["manifest"], "osm_ems_overpass", dest, URL)
    print(len(data["elements"]), "elements;", entry["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
