"""Applies database/schema.sql to a real PostGIS instance (set DATABASE_URL)."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
SCHEMA = Path(__file__).resolve().parents[2] / "database" / "schema.sql"


@pytest.fixture
def conn():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(url, autocommit=True) as c:
        yield c


def test_schema_applies_twice_and_enforces_rules(conn):
    sql = SCHEMA.read_text()
    conn.execute(sql)
    conn.execute(sql)  # idempotent
    conn.execute("SET search_path = roadguard, public")
    conn.execute("""INSERT INTO data_sources (source_key, title, role, is_synthetic)
                    VALUES ('test_syn', 'SYNTHETIC', 'accident_events', true)
                    ON CONFLICT DO NOTHING""")
    conn.execute("""INSERT INTO accidents (accident_id, source_key, location, is_synthetic)
                    VALUES ('SYN-T1', 'test_syn', ST_SetSRID(ST_Point(35.5, 33.9), 4326), true)
                    ON CONFLICT DO NOTHING""")
    n = conn.execute(
        "SELECT count(*) FROM research_accidents WHERE accident_id='SYN-T1'"
    ).fetchone()
    assert n[0] == 0
    conn.execute("""INSERT INTO road_segments (segment_id, geometry, osm_snapshot) VALUES
                    ('T1', ST_SetSRID(
                        ST_MakeLine(ST_Point(35.50, 33.89), ST_Point(35.51, 33.89)), 4326),
                     '2026-12-05') ON CONFLICT DO NOTHING""")
    length = conn.execute("SELECT length_m FROM road_segments WHERE segment_id='T1'").fetchone()[0]
    assert 900 < length < 960  # 0.01 deg lon at 33.9N is about 925 m
    conn.execute("DELETE FROM road_segments WHERE segment_id='T1'")
    conn.execute("DELETE FROM accidents WHERE accident_id='SYN-T1'")
    conn.execute("DELETE FROM data_sources WHERE source_key='test_syn'")
