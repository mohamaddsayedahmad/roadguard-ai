# Try RoadGuard AI on Windows

This walks through the whole platform: data, models, the API and the dashboard.
Commands are for **PowerShell**. `make` is not needed on Windows; each step gives the plain
command.

![Dashboard overview](images/dashboard/overview.png)

## What works now

| Part | Status |
|---|---|
| Unit tests (57) and database schema test | Work |
| PostGIS database with all tables from blueprint 4.1 | Works; `load_db.py` loads roads, LOCR and CAS |
| Data downloads (`pipelines/ingest.py`) | Work; raw files are checksummed and never overwritten |
| Task A risk (caza-week forecasts), Task B severity, analytics, response optimisation | Work; each writes a report under `reports\` |
| Model artifacts for the app (`models\`) | Built on your PC by two scripts (step 7); never committed |
| API: risk, severity, districts, explanations, dispatch, model versions | Works once the artifacts exist; otherwise answers **503** with the command to run |
| Dashboard: overview, risk forecast, hot spots, severity what-if, ambulance coverage, model cards | Works once the artifacts exist |
| `preprocess.py`, `train.py`, `evaluate.py` | Old placeholders; the named pipelines below replace them |

All results are research estimates on 2016-2024 data (2020 left out) at district (caza)
level. They are not predictions of individual crashes and not dispatch instructions.

## 0. Install once
- **Python 3.12 or newer**: <https://www.python.org/downloads/> (tick "Add python.exe to PATH").
- **Git**: <https://git-scm.com/download/win>
- **Docker Desktop** (only for the database): <https://www.docker.com/products/docker-desktop/>.
  Start it and wait until it says "Engine running".

Check in a new PowerShell window:
```powershell
python --version
git --version
docker --version
```

## 1. Get the code
```powershell
cd $HOME\Documents
git clone https://github.com/mohamaddsayedahmad/roadguard-ai.git
cd roadguard-ai
```
The repository is private, so Git will ask you to sign in to GitHub the first time.

## 2. Create the Python environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,api,db,dashboard,geo,ml]"
copy .env.example .env
```
If PowerShell refuses to run `Activate.ps1`, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Every new PowerShell window needs `cd $HOME\Documents\roadguard-ai` and
`.\.venv\Scripts\Activate.ps1` again.

This guide starts every tool as `python -m <tool>`. On PCs with Smart App Control (Windows
Application Control), launchers such as `pytest.exe` and `streamlit.exe` inside `.venv` can
be blocked with "Access is denied"; `python -m` runs the same tool through Python.

## 3. Run the tests
```powershell
python -m pytest -m "not integration"
```
Expected: `51 passed, 6 skipped, 1 deselected`. The API tests use small toy models built on
the fly, so they pass before any data is downloaded. The six skipped tests open each
dashboard page with your real models; they run once you have built them in step 7
(then: `57 passed, 1 deselected`).

## 4. Start the database (optional)
The API and dashboard don't need it. It holds the cleaned roads, crash reports and CAS
counts for SQL work.
```powershell
docker compose up -d db
docker compose ps
```
Wait until the `db` status says `healthy` (about 20 seconds the first time; it downloads the
PostGIS image). The schema loads automatically on the first start.

See the tables:
```powershell
docker compose exec db psql -U roadguard -d roadguard -c "\dt roadguard.*"
```

Run the schema test against it (password from `.env`, default `change-me`):
```powershell
$env:DATABASE_URL = "postgresql://roadguard:change-me@localhost:5432/roadguard"
python -m pytest -m integration
```
Expected: `1 passed`.

## 5. Download the data
Each download is refused if it already exists: raw data is never overwritten. Files land in
`data\raw\<source>\` and their checksums go into `data\raw\MANIFEST.json`. Git ignores them.
```powershell
python pipelines/ingest.py --list
python pipelines/ingest.py --source locr
python pipelines/ingest.py --source cas_car_accidents
python pipelines/ingest.py --source osm_lebanon_2016
python pipelines/ingest.py --source geoboundaries_lbn_adm2
python pipelines/ingest.py --source osm_lebanon_2026
python pipelines/fetch_ems_stations.py
```

Two sources need your own free accounts:
- **ERA5-Land weather (Copernicus), needed for severity and analytics:** accept the
  ERA5-Land licence on the CDS site and save your key in `%USERPROFILE%\.cdsapirc` (two lines:
  `url: https://cds.climate.copernicus.eu/api` and `key: <your key>`). Then
  `python pipelines/fetch_era5.py` (one CSV time series per caza; about an hour).
- **Tari'ak traffic speeds (Hugging Face), optional:** accept the dataset's conditions on its
  Hugging Face page, then sign in once with `.venv\Scripts\hf.exe auth login` (paste the
  token there, never into a file in this repo). Then
  `python pipelines/ingest.py --source tariak`.

Keep keys and tokens out of the repository and out of chat messages.

## 6. Build the datasets, train the models and write the reports
Run these in order. Each line says what it writes.
```powershell
python pipelines/profile_locr.py          # reports/research/locr_profile.md
python pipelines/build_district_week.py   # data/processed/district_week.parquet
python pipelines/train_risk_baselines.py  # reports/experiments/risk_baselines_district_week.md
python pipelines/train_severity.py        # reports/experiments/severity_fatal_vs_injury.md
python pipelines/analytics_districts.py   # reports/research/analytics_districts.md
python pipelines/evaluate_spatial_holdout.py  # reports/experiments/risk_spatial_holdout.md
```
Optional, with Tari'ak downloaded:
```powershell
python pipelines/build_context_features.py  # weather and traffic features per caza-week
python pipelines/train_risk_context.py      # reports/experiments/risk_context_features.md
```
Optional, with the database running: `python pipelines/load_db.py` loads roads, LOCR and
CAS into PostGIS (it reads `.env`).

## 7. Build the model artifacts for the app
```powershell
python pipelines/export_models.py      # models\risk, models\severity, models\analytics
python pipelines/optimize_response.py  # models\response and reports/experiments/response_bases.md
python pipelines/export_dashboard_layers.py  # models\layers: crash places, 2019 severity, dispatch routes
```
`export_models.py` refits the risk and severity models. `optimize_response.py` builds the drive-time graph
for all of Lebanon and solves the location models; it takes several minutes. `export_dashboard_layers.py`
runs after both: it writes the crash places for the hexagon map, the 2019 severity explanations and one
pre-computed ambulance route per district for the dispatch replay.

Each folder under `models\` has a `metadata.json` with the version (`date-gitcommit`),
training window, test metrics and checksums of the raw files used. To keep artifacts
somewhere else, set `$env:ROADGUARD_MODELS_DIR = "D:\roadguard-models"` before running the
scripts, the API and the dashboard.

To redraw the figures of the final report and print it and the pilot proposal to PDF
(uses Chrome or Edge, already on most PCs):
```powershell
python pipelines/report_figures.py     # reports\figures\final\
python pipelines/build_report_pdf.py   # docs\final_report.pdf, docs\pilot_pitch.pdf
```

## 8. Start the API
```powershell
python -m uvicorn api.main:app --reload
```
Open <http://localhost:8000/docs>: click an endpoint, then "Try it out", then "Execute".

| Method | Path | What it returns |
|---|---|---|
| GET | `/health`, `/sources` | Status, disclaimer and the data-source registry |
| GET | `/models` | Each exported model with its version, training window and test metrics |
| GET | `/risk-map?week=2019-06-10` | Expected crash reports for all 26 cazas that week, with 80% intervals and rank |
| POST | `/predict/risk` | The same for one caza and week |
| POST | `/predict/severity` | Probability a casualty crash is fatal, with what pushed it up or down |
| GET | `/districts`, `/districts/{caza_code}` | District polygons (GeoJSON) with rates, hot spots and road network |
| GET | `/explain/risk`, `/explain/severity` | Model drivers: rate ratios (Task A) and SHAP summary (Task B) |
| GET | `/dispatch/plans`, `/dispatch/plans/{plan_id}` | Ambulance base plans and their drive-time coverage |
| POST | `/dispatch/simulate` | One simulated year of crash calls for a plan |

Full field lists and examples: [docs/api.md](api.md). Stop the API with `Ctrl+C`.

## 9. Start the dashboard
In a second PowerShell window (activate the environment first):
```powershell
python -m streamlit run dashboard/app.py
```
It opens <http://localhost:8501>. The pages:

| Page | What you can do |
|---|---|
| Command map | Hexagon, point or district map of crash reports, casualties or fatal crashes by year (2D or 3D), top risk zones and the monthly timeline |
| Ask RoadGuard | Suggested or typed questions answered from the models, with the table, a map and how each number was computed (rule-based, no language model) |
| Risk forecast | Pick a week; map, ranked table, and each district's history against the forecast (2019 is out of sample) |
| Hot spots and roads | Report rate, fatal share, Gi* hot spots and road-network layers; what goes with higher rates |
| Model explainer | Feature importances and SHAP beeswarm, performance, single 2019 predictions as waterfalls, feature dependence |
| Dispatch replay | One simulated call: the ambulance drives from the nearest base to the crash place, then to hospital, with ETAs and a severity estimate |
| Ambulance coverage | Compare current and optimised bases on a map, with a traffic slider and a dispatch simulation |
| Models and data | Pipeline diagram, version, data sources, test metrics and known limits of each model |

The maps load their background tiles (CARTO, OpenStreetMap) and the dispatch replay loads deck.gl
from the internet, so they need a connection; the numbers do not. The first dispatch replay can take
half a minute to appear on a slow line.

![Command map](images/dashboard/overview.png)
![Dispatch replay](images/dashboard/dispatch.png)
![Ask RoadGuard](images/dashboard/assistant.png)
![Risk forecast](images/dashboard/risk.png)

More screenshots: [model explainer](images/dashboard/severity.png),
[ambulance coverage](images/dashboard/response.png), [hot spots](images/dashboard/hotspots.png),
[models and data](images/dashboard/models.png).

## 10. Stop everything
`Ctrl+C` in the API and dashboard windows, then:
```powershell
docker compose down        # stops the database, keeps its data
docker compose down -v     # also deletes the database volume
```

## Troubleshooting
- **"Access is denied" or "Permission denied" when starting `pytest`, `streamlit` or
  another tool**: Windows Application Control blocked the `.exe` launcher in `.venv\Scripts`.
  Use `python -m pytest`, `python -m streamlit`, `python -m uvicorn` as in this guide.
- **The API answers 503, or the dashboard says a model is missing**: the artifacts under
  `models\` haven't been built. The message names the script; run step 7.
- **The API answers 404 for `/risk-map?week=...`**: the week is outside the panel
  (2016-04 to 2019-12). Any date works; it is moved to the Monday of its week.
- **A pipeline stops with "No <source> download in ...MANIFEST.json"**: download that source
  first; the message gives the command (step 5).
- **Port 5432 already in use** (`Bind for 0.0.0.0:5432 failed: port is already allocated`):
  a local PostgreSQL is running. Stop it, or set `POSTGRES_PORT=5433` in `.env`, use port
  5433 in `DATABASE_URL`, and run `docker compose up -d db` again.
- **`docker` not found**: Docker Desktop isn't running, or the PowerShell window was opened
  before it was installed.
- **Schema changed but the tables didn't**: the schema only loads into a fresh database. Run
  `docker compose down -v` and then `docker compose up -d db`.
- **Port 8501 or 8000 already in use**: another dashboard or API is still running. Close that
  window, or add `--server.port 8502` (dashboard) or `--port 8001` (API).
