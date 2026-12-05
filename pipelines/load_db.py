"""Load processed real data into PostGIS (schema ``roadguard``).

    python pipelines/load_db.py            # uses DATABASE_URL from the environment or .env

Loads, each as one ingestion run linked to the raw file's SHA-256:

* data_sources        every source in configs/data.yaml
* road_segments       OSM roads, 2016-01-01 snapshot, with caza
* accidents           LOCR reports (place-centroid location, post time)
* accident_aggregates CAS/ISF national monthly totals

Re-running replaces the rows of these sources, so the load is repeatable.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import psycopg

from roadguard.config import REPO_ROOT
from roadguard.geospatial.districts import DRIVABLE, assign_caza, load_districts, load_osm_roads
from roadguard.ingestion.cas import tidy_monthly
from roadguard.ingestion.download import latest_download
from roadguard.ingestion.locr import CAZA_CODES, enrich, read_locr_zip
from roadguard.ingestion.registry import load_sources

OSM_SNAPSHOT = date(2016, 1, 1)


def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    env = REPO_ROOT / ".env"
    if not url and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("DATABASE_URL="):
                url = line.split("=", 1)[1].strip()
    if not url:
        raise SystemExit("Set DATABASE_URL (see .env.example).")
    return url


def start_run(cur, source: str) -> tuple[int, dict]:
    entry = latest_download(source)
    cur.execute("""INSERT INTO ingestion_runs (source_key, raw_path, raw_sha256, code_version)
                   VALUES (%s, %s, %s, %s) RETURNING run_id""",
                (source, Path(entry["path"]).name, entry["sha256"], "load_db.py"))
    return cur.fetchone()[0], entry


def finish_run(cur, run_id: int, rows: int) -> None:
    cur.execute("UPDATE ingestion_runs SET rows_loaded = %s, finished_at = now() WHERE run_id = %s",
                (rows, run_id))


def load_sources_table(cur) -> int:
    rows = 0
    for s in load_sources().values():
        cur.execute(
            """INSERT INTO data_sources (source_key, title, owner, license, url, role,
                                         is_synthetic, verified_on)
               VALUES (%s, %s, %s, %s, %s, %s, false, %s)
               ON CONFLICT (source_key) DO UPDATE SET title = EXCLUDED.title,
                 owner = EXCLUDED.owner, license = EXCLUDED.license, url = EXCLUDED.url,
                 role = EXCLUDED.role, verified_on = EXCLUDED.verified_on""",
            (s.key, s.title, s.owner, s.license, s.url, s.role, s.verified_on))
        rows += 1
    return rows


def copy_rows(cur, table: str, columns: list[str], rows) -> int:
    n = 0
    with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as cp:
        for r in rows:
            cp.write_row(r)
            n += 1
    return n


def load_roads(cur, districts) -> int:
    run_id, entry = start_run(cur, "osm_lebanon_2016")
    roads = load_osm_roads(Path(entry["path"]))
    roads = roads[roads["fclass"].isin(DRIVABLE)].reset_index(drop=True)
    roads["caza_code"] = assign_caza(roads, districts)
    roads["part"] = roads.groupby("osm_id").cumcount()
    cur.execute("DELETE FROM road_segments WHERE osm_snapshot = %s", (OSM_SNAPSHOT,))
    cur.execute("""CREATE TEMP TABLE _roads (segment_id text, osm_way_id bigint, wkt text,
                   road_type text, name text, maxspeed_kmh real, oneway boolean, caza text)
                   ON COMMIT DROP""")
    oneway = {"F": True, "T": True, "B": False}
    rows = (
        (f"osm2016-{r.osm_id}-{r.part}", int(r.osm_id), r.geometry.wkt, r.fclass,
         r.name if isinstance(r.name, str) and r.name else None,
         float(r.maxspeed) if pd.notna(r.maxspeed) and r.maxspeed > 0 else None,
         oneway.get(r.oneway), CAZA_CODES.get(r.caza_code))
        for r in roads.itertuples()
    )
    n = copy_rows(cur, "_roads", ["segment_id", "osm_way_id", "wkt", "road_type", "name",
                                  "maxspeed_kmh", "oneway", "caza"], rows)
    cur.execute("""INSERT INTO road_segments (segment_id, osm_way_id, geometry, road_type, name,
                     maxspeed_kmh, oneway, caza, osm_snapshot, ingestion_run)
                   SELECT segment_id, osm_way_id, ST_GeomFromText(wkt, 4326), road_type, name,
                     maxspeed_kmh, oneway, caza, %s, %s FROM _roads""", (OSM_SNAPSHOT, run_id))
    finish_run(cur, run_id, n)
    return n


def load_locr(cur) -> int:
    run_id, entry = start_run(cur, "locr")
    accidents, locations = read_locr_zip(Path(entry["path"]))
    df = enrich(accidents, locations)
    cur.execute("DELETE FROM accidents WHERE source_key = 'locr'")
    # Post time, localised to Beirut; the crash day is usually the post day.
    posted = df["posted_at"].dt.tz_localize("Asia/Beirut", ambiguous="NaT",
                                            nonexistent="shift_forward")
    rows = (
        (f"locr-{r.id_acc}", "locr", str(r.id_acc),
         None if pd.isna(t) else t.to_pydatetime(), "day" if pd.notna(t) else "unknown",
         f"SRID=4326;POINT({r.lon_loc} {r.lat_loc})" if pd.notna(r.lat_loc) else None,
         "locality" if pd.notna(r.lat_loc) else "unknown",
         r.name_loc, r.category_acc,
         "fatal" if r.victimnb_acc > 0 else "unknown",
         int(r.injurednb_acc), int(r.victimnb_acc), False, run_id)
        for r, t in zip(df.itertuples(), posted, strict=True)
    )
    n = copy_rows(cur, "accidents", [
        "accident_id", "source_key", "source_record_id", "occurred_at", "time_precision",
        "location", "location_precision", "location_text", "crash_type", "severity",
        "injuries", "fatalities", "is_synthetic", "ingestion_run"], rows)
    finish_run(cur, run_id, n)
    return n


def load_cas(cur) -> int:
    run_id, entry = start_run(cur, "cas_car_accidents")
    m = tidy_monthly(Path(entry["path"]))
    cur.execute("DELETE FROM accident_aggregates WHERE source_key = 'cas_car_accidents'")
    rows = (("cas_car_accidents", "national", "Lebanon", r.period_start.date(), "month",
             int(r.accidents), int(r.injuries), int(r.fatalities)) for r in m.itertuples())
    n = copy_rows(cur, "accident_aggregates", [
        "source_key", "area_level", "area_name", "period_start", "period_grain", "accidents",
        "injuries", "fatalities"], rows)
    finish_run(cur, run_id, n)
    return n


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))
    with psycopg.connect(database_url()) as conn, conn.cursor() as cur:
        cur.execute("SET search_path = roadguard, public")
        counts = {
            "data_sources": load_sources_table(cur),
            "road_segments": load_roads(cur, districts),
            "accidents": load_locr(cur),
            "accident_aggregates": load_cas(cur),
        }
        conn.commit()
    for k, v in counts.items():
        print(f"{k:<20} {v:>8,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
