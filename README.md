# RoadGuard AI

**Road-safety risk intelligence and emergency-response research for Lebanon.**
Geospatial machine learning · predictive analytics · explainable AI · emergency optimisation.

> Status: **Phase 1, Week 1** (research and data foundations). No model results yet.
> Outputs of this project are research decision-support estimates, not guarantees of
> future accidents and not instructions for emergency dispatch.

## Research question
Can geospatial, temporal, environmental and road-network features, combined with machine
learning, identify high-risk road segments in Lebanon and improve emergency-response
decisions, when evaluated on held-out time periods and held-out regions?

The project keeps three problems separate:

| Task | Predicts | Unit | Primary metric |
|---|---|---|---|
| A. Risk forecasting | accident count / occurrence in a future window | road segment (or coarser, if data require) | Poisson deviance, PR-AUC |
| B. Severity | P(severity given an accident occurred) | accident | macro F1 |
| C. Dispatch | best unit and route for an incident | incident | simulated response time |

## Data
| Priority | Source | Access | Licence |
|---|---|---|---|
| P0 | [LOCR](https://github.com/geoaigroup/locr-public) (CNRS) social-media crash events, 2015+ | public zip | GPL-3.0 repo; cite papers |
| P0 | [Tari'ak](https://huggingface.co/datasets/tari2ak/lebanon-traffic-dataset) speeds, 6M points, 2014-2019 | gated (accept terms) | ODbL-1.0 |
| P0 | OpenStreetMap Lebanon (Geofabrik) | public | ODbL-1.0 |
| P1 | CAS car accidents 2007-2019 (national aggregates) | Open Data Lebanon | not stated |
| P1 | ERA5-Land hourly; CAS station weather | CDS account; Open Data Lebanon | CC-BY 4.0; not stated |

Full details, limitations and what they mean for the plan: [docs/data_inventory.md](docs/data_inventory.md).

**Data rule:** accident records are never fabricated. Synthetic data exist only for
software tests, carry `is_synthetic = true`, and a guard blocks them from research data.

## Quick start
**On Windows, follow [docs/getting_started_windows.md](docs/getting_started_windows.md)**: step by step, with what works today and what is still a placeholder.

```bash
git clone <repo-url> roadguard-ai && cd roadguard-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"
cp .env.example .env
make test                 # unit tests
make db-up                # PostGIS in Docker; schema loads on first start
make api                  # http://localhost:8000/docs
python pipelines/ingest.py --list
```
Full stack: `pip install -e ".[dev,api,geo,db,ml,dashboard,weather]"`.

## Repository layout
```
configs/      data source registry, features, models, deployment
data/         raw (immutable), interim, processed, external, synthetic (git-ignored)
src/roadguard ingestion, preprocessing, features, geospatial, models, evaluation, ...
api/          FastAPI service
dashboard/    Streamlit app
database/     PostGIS schema and migrations
pipelines/    ingest, preprocess, train, evaluate
tests/        unit, integration (PostGIS), model
docs/         architecture, data inventory, data dictionary, methodology, limitations
```

## Documentation
[Getting started (Windows)](docs/getting_started_windows.md) · [Architecture](docs/architecture.md) · [Data inventory](docs/data_inventory.md) ·
[Data dictionary](docs/data_dictionary.md) · [Methodology](docs/methodology.md) ·
[Limitations](docs/limitations.md) · [API](docs/api.md) · [Engineering log](docs/engineering_log/)

## Licence and attribution
Code: MIT. Data keep their own licences. Map data (c) OpenStreetMap contributors (ODbL).
Traffic data from tari2ak.com (ODbL). Crash data from the Lebanese Observatory for Crashes
on Road, GEOAI group, CNRS Lebanon.
