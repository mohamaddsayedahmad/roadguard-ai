# RoadGuard AI

**Road-safety risk intelligence and emergency-response research for Lebanon.**
Geospatial machine learning · predictive analytics · explainable AI · emergency optimisation.

> Status: **working research prototype.** District-week risk forecasts (Task A), crash
> severity (Task B), hot-spot analytics and ambulance base optimisation run end to end on
> LOCR data (risk and severity: 2016-2019 and 2021-2024, 2020 left out; analytics and
> response: 2016-2019), served by a FastAPI service and a Streamlit dashboard.
> Outputs of this project are research decision-support estimates, not guarantees of
> future accidents and not instructions for emergency dispatch.

![RoadGuard command map: crash reports binned into hexagons, top risk zones and the 2016-2019 timeline](docs/images/dashboard/overview.png)

![Dispatch replay: simulated ambulance route from the nearest base to the crash place and on to hospital](docs/images/dashboard/dispatch.png)

## Research question
Can geospatial, temporal, environmental and road-network features, combined with machine
learning, identify high-risk road segments in Lebanon and improve emergency-response
decisions, when evaluated on held-out time periods and held-out regions?

The project keeps three problems separate:

| Task | Predicts | Unit (as built) | Primary metric | 2019 test result |
|---|---|---|---|---|
| A. Risk forecasting | crash reports in the coming week | caza (26 districts) x week | Poisson deviance | NB GLM 1.24 vs historical mean 1.32 |
| B. Severity | P(fatal given a casualty crash) | one crash | PR-AUC, Brier, calibration | PR-AUC 0.20 vs base rate 0.08; ECE 0.014 |
| C. Response | where ambulances should wait; simulated response | demand place, base | severity-weighted demand within 15 min drive | 68% from current bases vs 93% with the same 31 moved |

Road segments were the first choice for Task A, but LOCR gives a place and district for
each report, not a crash point, so forecasts are per district. See
[docs/limitations.md](docs/limitations.md).

## Data
| Priority | Source | Access | Licence |
|---|---|---|---|
| P0 | [LOCR](https://github.com/geoaigroup/locr-public) (CNRS) social-media crash events, 2015+ | public zip | GPL-3.0 repo; cite papers |
| P0 | [Tari'ak](https://huggingface.co/datasets/tari2ak/lebanon-traffic-dataset) speeds, 6M points, 2014/15 to Oct 2019 | gated (accept terms) | ODbL-1.0 |
| P0 | OpenStreetMap Lebanon (Geofabrik) | public | ODbL-1.0 |
| P1 | CAS car accidents 2007-2019 (national aggregates) | Open Data Lebanon | not stated |
| P1 | ERA5-Land hourly; CAS station weather | CDS account; Open Data Lebanon | CC-BY 4.0; not stated |

Full details, limitations and what they mean for the plan: [docs/data_inventory.md](docs/data_inventory.md).

**Data rule:** accident records are never fabricated. Synthetic data exist only for
software tests, carry `is_synthetic = true`, and a guard blocks them from research data.

## Quick start
**On Windows, follow [docs/getting_started_windows.md](docs/getting_started_windows.md)**: step by step, from download to dashboard.
For every dashboard page, API example, retraining and troubleshooting, see the **[user guide](docs/user_guide.md)**.

```bash
git clone <repo-url> roadguard-ai && cd roadguard-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,api,geo,ml,dashboard]"
cp .env.example .env
make test                 # unit tests (no data needed)
# download the raw data and run the pipelines: see the guide, steps 5 and 6
make export-models        # model artifacts for the app (models/, not committed)
make response             # ambulance base plans (models/response)
make layers               # map layers and dispatch routes for the dashboard (models/layers)
make api                  # http://localhost:8000/docs
make dashboard            # http://localhost:8501
```
Full stack: `pip install -e ".[dev,api,geo,db,ml,dashboard,weather]"`. API reference:
[docs/api.md](docs/api.md).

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

## Results
**[Final research report](docs/final_report.md)** ([PDF](docs/final_report.pdf)): data, methods, evaluation on 2019, on held-out regions and on the latest year (Jul 2023 - Jul 2024), limitations and future work. **[Pilot proposal](docs/pilot_pitch.md)** ([PDF](docs/pilot_pitch.pdf)) for the Lebanese Red Cross, Civil Defence or a municipality.

## Documentation
[User guide](docs/user_guide.md) · [Getting started (Windows)](docs/getting_started_windows.md) · [Architecture](docs/architecture.md) · [Data inventory](docs/data_inventory.md) ·
[Data dictionary](docs/data_dictionary.md) · [Methodology](docs/methodology.md) ·
[Limitations](docs/limitations.md) · [API](docs/api.md) · [Engineering log](docs/engineering_log/)

## Licence and attribution
Code: MIT. Data keep their own licences. Map data (c) OpenStreetMap contributors (ODbL).
Traffic data from tari2ak.com (ODbL). Crash data from the Lebanese Observatory for Crashes
on Road, GEOAI group, CNRS Lebanon.
