"""Emergency stations and hospitals from the raw Overpass JSON (fetch_ems_stations.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RED_CROSS = re.compile(r"red cross|croix-rouge|الصليب الأحمر", re.I)
CIVIL_DEFENCE = re.compile(r"civil defen[cs]e|defense civil|الدفاع المدني|دفاع مدني|defaa al mdani",
                           re.I)
# Mapped objects that are not dispatch bases.
NOT_A_BASE = re.compile(r"club|clinic|fire_extinguisher", re.I)


def _point(e: dict) -> tuple[float, float] | None:
    if "lon" in e:
        return e["lon"], e["lat"]
    if "center" in e:
        return e["center"]["lon"], e["center"]["lat"]
    return None


def parse_overpass(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bases, hospitals). Bases are ambulance, civil-defence and fire stations."""
    elements = json.loads(Path(path).read_text(encoding="utf-8"))["elements"]
    bases, hospitals = [], []
    for e in elements:
        t, pt = e.get("tags", {}), _point(e)
        if pt is None:
            continue
        text = " ".join(str(t.get(k, "")) for k in ("name", "name:en", "operator"))
        row = {"osm_type": e["type"], "osm_id": e["id"], "lon": pt[0], "lat": pt[1],
               "name": t.get("name:en") or t.get("name") or ""}
        if t.get("amenity") == "hospital":
            row["emergency"] = t.get("emergency", "")
            hospitals.append(row)
            continue
        kind = " ".join([t.get("amenity", ""), t.get("emergency", ""), t.get("name", "")])
        if NOT_A_BASE.search(kind) or t.get("amenity") == "clinic":
            continue
        if RED_CROSS.search(text):
            provider = "red_cross"
        elif CIVIL_DEFENCE.search(text):
            provider = "civil_defence"
        elif t.get("amenity") == "fire_station" or t.get("emergency") == "ambulance_station":
            provider = "fire_or_other_ems"
        else:
            continue
        row["provider"] = provider
        bases.append(row)
    b = pd.DataFrame(bases).drop_duplicates(subset=["lon", "lat"]).reset_index(drop=True)
    h = pd.DataFrame(hospitals)
    h = h[h["emergency"] != "no"].reset_index(drop=True)
    return b, h
