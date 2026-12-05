# Week 1 engineering log (started 2026-12-05)

## Done
- Repository scaffold following the blueprint structure; MIT license for code.
- Data source registry (`configs/data.yaml`) and inventory (`docs/data_inventory.md`), checked against each source's page.
- PostGIS schema with provenance tables, precision columns, synthetic flags and spatial indexes. Tested against PostgreSQL 16 + PostGIS 3.
- Raw download helper that refuses to overwrite and records SHA-256 checksums.
- Tari'ak loader with unit conversion and QC flags (tested on hand-written rows).
- Synthetic data generator with a guard that blocks synthetic rows from research data.
- FastAPI skeleton, Streamlit skeleton, GitHub Actions CI (lint, unit tests, schema test on PostGIS).

## Findings
- LOCR has a public dataset zip, but no published schema and coarse locations.
- Tari'ak on Hugging Face is gated (accept conditions); ODbL share-alike.
- The CAS direct storage link denied anonymous access; use the Open Data Lebanon page.

## Next (rest of Week 1)
- Download and profile the LOCR zip: rows, date range, fields, location precision, severity.
- Accept Tari'ak conditions, download, run `qc_summary`.
- Download the Lebanon OSM PBF; count segments by highway class.
- Download CAS car accidents; plot monthly totals 2007-2019.
- Email the GEOAI group (CNRS) about collaboration and finer location fields.
