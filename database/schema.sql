-- RoadGuard AI database schema (PostgreSQL 16 + PostGIS 3.4)
-- Geometries are stored in EPSG:4326. Metric calculations use EPSG:32636 (UTM 36N),
-- which covers Lebanon. Raw files stay immutable on disk; these tables hold processed data.
-- Idempotent: safe to run more than once.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS roadguard;
SET search_path = roadguard, public;

-- Provenance -----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS data_sources (
    source_key      TEXT PRIMARY KEY,               -- matches configs/data.yaml
    title           TEXT NOT NULL,
    owner           TEXT,
    license         TEXT,
    url             TEXT,
    role            TEXT NOT NULL,
    is_synthetic    BOOLEAN NOT NULL DEFAULT FALSE,
    verified_on     DATE
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id          BIGSERIAL PRIMARY KEY,
    source_key      TEXT NOT NULL REFERENCES data_sources(source_key),
    raw_path        TEXT NOT NULL,
    raw_sha256      CHAR(64) NOT NULL,
    rows_loaded     BIGINT,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    code_version    TEXT
);

-- Road network ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS road_segments (
    segment_id      TEXT PRIMARY KEY,
    osm_way_id      BIGINT,
    geometry        geometry(LineString, 4326) NOT NULL,
    road_type       TEXT,                           -- OSM highway=*
    name            TEXT,
    maxspeed_kmh    REAL,
    oneway          BOOLEAN,
    length_m        DOUBLE PRECISION
        GENERATED ALWAYS AS (ST_Length(ST_Transform(geometry, 32636))) STORED,
    caza            TEXT,                           -- district, for spatial hold-out
    mohafaza        TEXT,                           -- governorate
    osm_snapshot    DATE NOT NULL,
    ingestion_run   BIGINT REFERENCES ingestion_runs(run_id)
);
CREATE INDEX IF NOT EXISTS road_segments_geom_gix ON road_segments USING GIST (geometry);
CREATE INDEX IF NOT EXISTS road_segments_osm_idx ON road_segments (osm_way_id);

-- Accidents: individual events only. National aggregates go in accident_aggregates.
CREATE TABLE IF NOT EXISTS accidents (
    accident_id         TEXT PRIMARY KEY,
    source_key          TEXT NOT NULL REFERENCES data_sources(source_key),
    source_record_id    TEXT,
    occurred_at         TIMESTAMPTZ,
    time_precision      TEXT NOT NULL DEFAULT 'unknown'
        CHECK (time_precision IN ('exact', 'hour', 'day', 'month', 'unknown')),
    location            geometry(Point, 4326),
    location_precision  TEXT NOT NULL DEFAULT 'unknown'
        CHECK (location_precision IN ('gps', 'address', 'locality', 'caza', 'mohafaza', 'unknown')),
    location_text       TEXT,
    segment_id          TEXT REFERENCES road_segments(segment_id),
    snap_distance_m     REAL,
    crash_type          TEXT,
    severity            TEXT
        CHECK (severity IN ('property_damage', 'minor_injury', 'serious_injury', 'fatal', 'unknown')),
    injuries            INTEGER CHECK (injuries >= 0),
    fatalities          INTEGER CHECK (fatalities >= 0),
    is_synthetic        BOOLEAN NOT NULL DEFAULT FALSE,
    ingestion_run       BIGINT REFERENCES ingestion_runs(run_id),
    UNIQUE (source_key, source_record_id)
);
CREATE INDEX IF NOT EXISTS accidents_location_gix ON accidents USING GIST (location);
CREATE INDEX IF NOT EXISTS accidents_time_idx ON accidents (occurred_at);
CREATE INDEX IF NOT EXISTS accidents_segment_idx ON accidents (segment_id);

CREATE TABLE IF NOT EXISTS accident_aggregates (
    source_key      TEXT NOT NULL REFERENCES data_sources(source_key),
    area_level      TEXT NOT NULL CHECK (area_level IN ('national', 'mohafaza', 'caza')),
    area_name       TEXT NOT NULL,
    period_start    DATE NOT NULL,
    period_grain    TEXT NOT NULL CHECK (period_grain IN ('month', 'year')),
    accidents       INTEGER,
    injuries        INTEGER,
    fatalities      INTEGER,
    PRIMARY KEY (source_key, area_level, area_name, period_start, period_grain)
);

-- Environment -------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS weather_observations (
    obs_id          BIGSERIAL PRIMARY KEY,
    source_key      TEXT NOT NULL REFERENCES data_sources(source_key),
    station_or_cell TEXT NOT NULL,
    location        geometry(Point, 4326),
    observed_at     TIMESTAMPTZ NOT NULL,
    grain           TEXT NOT NULL CHECK (grain IN ('hour', 'day', 'month', 'year')),
    temperature_c   REAL,
    precipitation_mm REAL,
    humidity_pct    REAL,
    wind_speed_ms   REAL,
    UNIQUE (source_key, station_or_cell, observed_at, grain)
);
CREATE INDEX IF NOT EXISTS weather_location_gix ON weather_observations USING GIST (location);
CREATE INDEX IF NOT EXISTS weather_time_idx ON weather_observations (observed_at);

CREATE TABLE IF NOT EXISTS traffic_observations (
    segment_id      TEXT NOT NULL REFERENCES road_segments(segment_id),
    window_start    TIMESTAMPTZ NOT NULL,
    window_minutes  INTEGER NOT NULL CHECK (window_minutes > 0),
    source_key      TEXT NOT NULL REFERENCES data_sources(source_key),
    average_speed_kmh REAL,
    speed_std_kmh   REAL,
    sample_count    INTEGER NOT NULL CHECK (sample_count >= 0),
    PRIMARY KEY (segment_id, window_start, window_minutes, source_key)
);

-- Models and predictions ---------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_registry (
    model_version   TEXT PRIMARY KEY,
    task            TEXT NOT NULL CHECK (task IN ('risk', 'severity', 'hotspot', 'dispatch')),
    algorithm       TEXT NOT NULL,
    mlflow_run_id   TEXT,
    metrics         JSONB NOT NULL DEFAULT '{}'::jsonb,
    training_date   TIMESTAMPTZ NOT NULL DEFAULT now(),
    train_data_hash TEXT,
    is_research_grade BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS risk_predictions (
    prediction_id   BIGSERIAL PRIMARY KEY,
    segment_id      TEXT NOT NULL REFERENCES road_segments(segment_id),
    model_version   TEXT NOT NULL REFERENCES model_registry(model_version),
    prediction_time TIMESTAMPTZ NOT NULL,       -- when the forecast was issued
    window_start    TIMESTAMPTZ NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL CHECK (window_end > window_start),
    probability     REAL CHECK (probability BETWEEN 0 AND 1),
    expected_count  REAL CHECK (expected_count >= 0),
    interval_low    REAL,
    interval_high   REAL,
    CHECK (prediction_time <= window_start)    -- no forecasting the past
);
CREATE INDEX IF NOT EXISTS risk_predictions_seg_time_idx ON risk_predictions (segment_id, window_start);

-- Emergency response --------------------------------------------------------------
CREATE TABLE IF NOT EXISTS emergency_stations (
    station_id      TEXT PRIMARY KEY,
    name            TEXT,
    location        geometry(Point, 4326) NOT NULL,
    service_type    TEXT NOT NULL CHECK (service_type IN ('ambulance', 'civil_defense', 'fire', 'police', 'hospital')),
    operator        TEXT,
    source_key      TEXT REFERENCES data_sources(source_key),
    verified        BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS emergency_stations_gix ON emergency_stations USING GIST (location);

CREATE TABLE IF NOT EXISTS emergency_units (
    unit_id         TEXT PRIMARY KEY,
    station_id      TEXT NOT NULL REFERENCES emergency_stations(station_id),
    unit_type       TEXT,
    availability    TEXT NOT NULL DEFAULT 'available'
        CHECK (availability IN ('available', 'dispatched', 'out_of_service')),
    is_simulated    BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS dispatch_events (
    dispatch_id     BIGSERIAL PRIMARY KEY,
    incident_id     TEXT NOT NULL,
    incident_location geometry(Point, 4326) NOT NULL,
    priority        SMALLINT,
    assigned_unit   TEXT REFERENCES emergency_units(unit_id),
    strategy        TEXT NOT NULL,              -- nearest, shortest_time, risk_aware, optimized
    route           geometry(LineString, 4326),
    estimated_time_s REAL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_simulated    BOOLEAN NOT NULL DEFAULT TRUE
);

-- Audit -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS prediction_audit (
    audit_id        BIGSERIAL PRIMARY KEY,
    endpoint        TEXT NOT NULL,
    request         JSONB NOT NULL,
    response        JSONB,
    model_version   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Research views exclude synthetic rows by construction.
CREATE OR REPLACE VIEW research_accidents AS
    SELECT * FROM accidents WHERE NOT is_synthetic;
