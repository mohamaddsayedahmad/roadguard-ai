# Contributing

## Workflow
1. Branch from `main` (`feat/...`, `fix/...`, `data/...`, `exp/...`).
2. Run `make lint test` before pushing.
3. Open a pull request; CI must pass.

## Data rules (non-negotiable)
- **Never fabricate accident records.** Synthetic data is only for software tests,
  lives in `data/synthetic/` or is generated inside tests, and every row carries
  `is_synthetic = true`. Synthetic data must never enter `data/processed/` or any
  research result.
- Raw data in `data/raw/` is immutable. Record a SHA-256 checksum for every
  download (the ingestion pipeline does this) and track files with DVC, not Git.
- Every new source needs an entry in `configs/data.yaml` and `docs/data_inventory.md`
  with provenance, license and access conditions.
- National aggregates (CAS) are not individual accident records. Do not join them
  to road segments as if they were.

## Experiments
- Every feature must be computable from information available at prediction time.
- Use temporal and spatial splits, never random record-level splits, for headline results.
- Log runs to MLflow and record failures in `docs/engineering_log/`.
