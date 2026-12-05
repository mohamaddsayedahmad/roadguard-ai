# Data dictionary

Two layers: **raw source fields** (as published, immutable) and **database tables**
(`database/schema.sql`). Units and time zones are stated for every field.

## Raw sources

### Tari'ak `velocities.csv` (from `datapackage.json`)
| Field | Type | Unit / format | Notes |
|---|---|---|---|
| Date | date | YYYY-MM-DD, Asia/Beirut | |
| Time | time | HH:MM:SS, Asia/Beirut | Combine with Date, localize to Asia/Beirut, store UTC |
| Coordinate (Lon, Lat) | geopoint | "(lon, lat)" | **Longitude first** |
| Course | number | degrees from north, clockwise | Negative = invalid; may be missing |
| Velocity | number | **m/s** | Multiply by 3.6 for km/h |
| StreetID | string | OSM way id | Map-matched by the publisher (2014-2019 OSM) |

### Tari'ak `streets.geojson`
GeoJSON features for the OSM ways referenced by `StreetID`. Properties to profile in Week 1.

### LOCR `locr-dataset.zip`
**Schema not published.** Fields reported in the 2020 papers: date, hour, day of week,
crash type, injury severity (none / minor / serious), number of fatalities, road type,
location (text, reduced to spatial clusters in the paper). Fill this table after profiling.

| Field | Type | Notes |
|---|---|---|
| _to fill after download_ | | |

### CAS Car Accidents 2007-2019 (Excel)
National totals per month and per year: accidents, injuries, fatalities. Exact sheet
layout to be recorded after download (`roadguard.ingestion.cas.describe_workbook`).

### CAS Weather statistics (Excel)
Per station (Beirut airport, Beirut Golf, Zahle, Tripoli), monthly/yearly: min/max/mean
temperature, rainfall (mm), rainy days, humidity, wind direction and power.

### ERA5-Land hourly (variables to request)
| CDS variable | Unit | Use |
|---|---|---|
| 2m_temperature | K | temp_c = value - 273.15 |
| total_precipitation | m (accumulated) | precip_mm; de-accumulate per hour |
| 2m_dewpoint_temperature | K | derive relative humidity |
| 10m_u/v_component_of_wind | m/s | wind_speed_ms |

### OSM (Geofabrik PBF)
`highway`, `name`, `maxspeed`, `oneway`, `lanes`, `surface`, `lit`, `junction`, node
coordinates; plus `amenity=hospital`, `emergency=ambulance_station`, `amenity=fire_station`.

## Database tables (schema `roadguard`)
| Table | Grain | Key columns | Notes |
|---|---|---|---|
| data_sources | source | source_key | Mirrors `configs/data.yaml`, with `is_synthetic` |
| ingestion_runs | load | run_id, raw_sha256 | Links processed rows to the exact raw file |
| road_segments | OSM way piece | segment_id, geometry (LineString 4326), road_type, length_m (generated, UTM 36N) | `caza` for spatial hold-out; `osm_snapshot` pins the version |
| accidents | **individual event** | accident_id, occurred_at, time_precision, location, location_precision, severity, is_synthetic | Precision columns make coarse LOCR data explicit |
| accident_aggregates | area x period | source_key, area_level, period_start, period_grain | CAS totals live here, never in `accidents` |
| weather_observations | station/cell x time | observed_at, grain, temperature_c, precipitation_mm, humidity_pct, wind_speed_ms | |
| traffic_observations | segment x window | average_speed_kmh, speed_std_kmh, sample_count | Aggregated from Tari'ak points |
| model_registry | model version | task, metrics (JSONB), is_research_grade | |
| risk_predictions | segment x window | probability, expected_count, interval_low/high | CHECK: prediction_time <= window_start |
| emergency_stations | station | location, service_type, verified | |
| emergency_units | unit | availability, is_simulated | |
| dispatch_events | simulated dispatch | strategy, route, estimated_time_s, is_simulated | |
| prediction_audit | API call | request, response, model_version | |
| research_accidents (view) | | | `accidents` without synthetic rows |

## Severity categories
`property_damage`, `minor_injury`, `serious_injury`, `fatal`, `unknown`. Map each source's
labels explicitly and document the mapping; if a source only has fatal / not fatal, keep
it binary rather than inventing finer classes.
