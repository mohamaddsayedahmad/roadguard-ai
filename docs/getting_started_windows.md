# Try RoadGuard AI on Windows

This walks through everything that works today (Week 1). Commands are for **PowerShell**.
`make` is not needed on Windows; each step gives the plain command.

## What works now, and what doesn't yet

| Part | Status |
|---|---|
| Unit tests (24) and database schema test | Work |
| PostGIS database with all tables from blueprint 4.1 | Works (empty: no data loaded yet) |
| API `GET /health`, `GET /sources` | Work |
| API `/predict/risk`, `/predict/severity`, `/risk-map`, `/roads`, `/explain`, `/dispatch/simulate`, `/models` | Placeholders: answer **501 Not implemented** until the models exist |
| Dashboard | Shows the data-source inventory only. Maps and models come later |
| `python pipelines/ingest.py --list` | Works |
| `python pipelines/ingest.py --source osm_lebanon` or `--source locr` | Downloads real raw data into `data\raw\` |
| `preprocess.py`, `train.py`, `evaluate.py` | Placeholders |

## 0. Install once
- **Python 3.12 or newer**: <https://www.python.org/downloads/> (tick "Add python.exe to PATH").
- **Git**: <https://git-scm.com/download/win>
- **Docker Desktop** (for the database): <https://www.docker.com/products/docker-desktop/>. Start it and wait until it says "Engine running".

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

Every new PowerShell window needs `cd $HOME\Documents\roadguard-ai` and `.\.venv\Scripts\Activate.ps1` again.

## 3. Run the tests
```powershell
pytest -m "not integration"
```
Expected: `24 passed, 1 deselected`.

## 4. Start the database
```powershell
docker compose up -d db
docker compose ps
```
Wait until the `db` status says `healthy` (about 20 seconds the first time; it downloads the PostGIS image). The schema loads automatically on the first start.

See the tables:
```powershell
docker compose exec db psql -U roadguard -d roadguard -c "\dt roadguard.*"
```
You should see 13 tables, such as `accidents`, `road_segments` and `risk_predictions`. They are empty for now.

Run the schema test against it (password from `.env`, default `change-me`):
```powershell
$env:DATABASE_URL = "postgresql://roadguard:change-me@localhost:5432/roadguard"
pytest -m integration
```
Expected: `1 passed`.

## 5. Start the API
```powershell
uvicorn api.main:app --reload
```
Open:
- <http://localhost:8000/docs>: interactive API page. Click an endpoint, then "Try it out", then "Execute".
- <http://localhost:8000/health>: status and disclaimer.
- <http://localhost:8000/sources>: the data-source registry.

Try `POST /predict/risk` on the docs page: it answers 501, which is expected for now.
Stop the API with `Ctrl+C`.

## 6. Start the dashboard
In a second PowerShell window (activate the environment first):
```powershell
streamlit run dashboard/app.py
```
It opens <http://localhost:8501> with the disclaimer and the data inventory table.

## 7. Try a real download (optional)
```powershell
python pipelines/ingest.py --list
python pipelines/ingest.py --source locr
```
The file lands in `data\raw\locr\`, and its checksum goes into `data\raw\MANIFEST.json`.
Running the same download twice is refused on purpose: raw data is never overwritten.
These files are ignored by Git, so they never get pushed.

## 8. Build the district-week dataset and train the first baselines
Download the inputs once (each is refused if it already exists):
```powershell
python pipelines/ingest.py --source locr
python pipelines/ingest.py --source cas_car_accidents
python pipelines/ingest.py --source osm_lebanon_2016
python pipelines/ingest.py --source geoboundaries_lbn_adm2
```
Then:
```powershell
python pipelines/profile_locr.py          # reports/research/locr_profile.md
python pipelines/build_district_week.py   # data/processed/district_week.parquet
python pipelines/train_risk_baselines.py  # reports/experiments/risk_baselines_district_week.md
python pipelines/load_db.py               # loads roads, LOCR and CAS into PostGIS (uses .env)
```

### Weather and traffic (needs your own accounts)
- **Tari'ak (Hugging Face):** accept the dataset's conditions on its Hugging Face page, then
  sign in once in PowerShell with `.venv\Scripts\hf.exe auth login` (paste the token there,
  never into a file in this repo). Then `python pipelines/ingest.py --source tariak`.
- **ERA5-Land (Copernicus):** accept the ERA5-Land licence on the CDS site and save your key
  in `%USERPROFILE%\.cdsapirc` (two lines: `url: https://cds.climate.copernicus.eu/api` and
  `key: <your key>`). Then `python pipelines/fetch_era5.py` (one CSV time series per caza;
  about an hour).

```powershell
python pipelines/build_context_features.py  # weather and traffic features per caza-week
python pipelines/train_risk_context.py      # reports/experiments/risk_context_features.md
```

## 9. Stop everything
```powershell
docker compose down        # stops the database, keeps its data
docker compose down -v     # also deletes the database volume
```

## Troubleshooting
- **Port 5432 already in use** (`Bind for 0.0.0.0:5432 failed: port is already allocated`): a local PostgreSQL is running. Stop it, or set `POSTGRES_PORT=5433` in `.env`, use port 5433 in `DATABASE_URL`, and run `docker compose up -d db` again.
- **`docker` not found**: Docker Desktop isn't running, or the PowerShell window was opened before it was installed.
- **Schema changed but the tables didn't**: the schema only loads into a fresh database. Run `docker compose down -v` and then `docker compose up -d db`.
