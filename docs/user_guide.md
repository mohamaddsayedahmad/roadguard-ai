# RoadGuard AI user guide

A complete, step-by-step guide to installing, running and using RoadGuard AI on a Windows PC.
It assumes no prior experience with the tools. If you only want the short version, see
[getting_started_windows.md](getting_started_windows.md).

**What RoadGuard does, in one paragraph.** RoadGuard answers three separate questions about
road crashes in Lebanon, using LOCR crash reports. LOCR runs from February 2015 to July 2024;
the risk and severity models use 2016-2019 and 2021 to July 2024, leaving out 2020 (COVID),
and district analytics and ambulance planning use 2016-2019 (see
[section 10.3](#103-training-years-and-the-2020-gap)):

| Product | Question | Model | Where you see it |
|---|---|---|---|
| RoadGuard Intelligence (Task A) | How many crash reports should each district expect next week? | Negative binomial count model | *Risk forecast* page, `/risk-map`, `/predict/risk` |
| RoadGuard Analytics (Task B + hot spots) | If a crash hurts someone, how likely is it that someone dies, and why? Which districts are hot spots? | Logistic regression, Getis-Ord Gi* | *Model explainer*, *Hot spots and roads*, `/predict/severity`, `/districts` |
| RoadGuard Response (Task C) | Where should ambulances wait, and how fast can they reach crashes? | Location optimisation + dispatch simulation | *Ambulance coverage*, *Dispatch replay*, `/dispatch/...` |

Everything is a **research estimate** at district (caza) level. It does not predict
individual crashes and it is not a dispatch instruction.

---

## Contents

1. [How the pieces fit together](#1-how-the-pieces-fit-together)
2. [First-time setup](#2-first-time-setup)
3. [Download the data](#3-download-the-data)
4. [Build datasets, models and dashboard layers](#4-build-datasets-models-and-dashboard-layers)
5. [Everyday use: start and stop](#5-everyday-use-start-and-stop)
6. [Dashboard walkthrough, page by page](#6-dashboard-walkthrough-page-by-page)
7. [Using the API](#7-using-the-api)
8. [The database (optional)](#8-the-database-optional)
9. [Running the tests](#9-running-the-tests)
10. [Retraining and adding new data](#10-retraining-and-adding-new-data)
11. [Troubleshooting on Windows](#11-troubleshooting-on-windows)
12. [Glossary](#12-glossary)

---

## 1. How the pieces fit together

```
data\raw  ->  pipelines\*.py  ->  models\   ->  API (port 8000)
                              \->  reports\  \->  dashboard (port 8501)
```

- **`data\raw\`**: files exactly as downloaded. Never edited, never overwritten. Each file
  is recorded with its checksum in `data\raw\MANIFEST.json`.
- **`pipelines\`**: Python scripts you run one at a time. Each reads raw or processed data
  and writes a table, a report or a model.
- **`models\`**: the trained models and pre-computed map layers the app reads
  (`risk`, `severity`, `analytics`, `response`, `layers`). Built on your PC, not in Git.
- **`reports\`**: Markdown and JSON results of every experiment.
- **API** (FastAPI): serves the models as web endpoints, for other programs.
- **Dashboard** (Streamlit): the visual app you click through.

The API and the dashboard are independent. Each reads `models\` directly, so you can run
either one alone. Neither needs the database.

---

## 2. First-time setup

You only do this once per PC. Commands are for **PowerShell** (Start menu, type
"PowerShell"). This guide uses the folder `C:\Users\<you>\Desktop\roadguard-ai`; change the
path if yours is elsewhere.

### 2.1 Install the tools

| Tool | Why | Link |
|---|---|---|
| Python 3.12 or newer | Runs everything. Tick **"Add python.exe to PATH"** in the installer | <https://www.python.org/downloads/> |
| Git | Gets the code and updates | <https://git-scm.com/download/win> |
| Docker Desktop | Only for the optional database | <https://www.docker.com/products/docker-desktop/> |
| Chrome or Edge | Viewing the app; also used to print the report PDFs | already on most PCs |

Open a **new** PowerShell window and check:
```powershell
python --version     # Python 3.12.x or newer
git --version
docker --version     # only if you installed Docker
```

### 2.2 Get the code

If you have not cloned it yet:
```powershell
cd $HOME\Desktop
git clone https://github.com/mohamaddsayedahmad/roadguard-ai.git
cd roadguard-ai
```
The repository is private: Git asks you to sign in to GitHub the first time.

If you already have it, update to the latest version:
```powershell
cd $HOME\Desktop\roadguard-ai
git checkout main
git pull
```

### 2.3 Create the virtual environment (`.venv`)

A virtual environment keeps RoadGuard's Python packages separate from the rest of your PC.
```powershell
cd $HOME\Desktop\roadguard-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
Your prompt now starts with `(.venv)`. That means the environment is active.

If PowerShell says *"running scripts is disabled on this system"*, run this once, then
activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2.4 Install the packages

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev,api,db,dashboard,geo,ml]"
```
This takes a few minutes. What the groups in brackets mean:

| Group | Installs | Needed for |
|---|---|---|
| `dev` | pytest, ruff | tests, lint |
| `api` | FastAPI, uvicorn | the API |
| `db` | PostgreSQL drivers | loading the database |
| `dashboard` | Streamlit, Plotly, pydeck | the dashboard |
| `geo` | GeoPandas, OSMnx, networkx | maps, road network, ambulance routing |
| `ml` | scikit-learn, statsmodels, SHAP | training the models |
| `weather` | cdsapi | downloading ERA5 weather (add it if you will run `fetch_era5.py`) |

To install everything: `python -m pip install -e ".[dev,api,geo,db,ml,dashboard,weather]"`.

### 2.5 Create your settings file

```powershell
copy .env.example .env
```
`.env` holds the database password and similar settings. It is ignored by Git; never
commit it and never paste its contents into chat. The defaults work as they are.

### 2.6 The one rule for Windows: always use `python -m`

On this PC, Windows Smart App Control blocks the small `.exe` launchers inside `.venv\Scripts`
(you see *"Access is denied"* when typing `streamlit` or `pytest`). Always start tools
through Python instead:

| Don't type | Type |
|---|---|
| `streamlit run dashboard/app.py` | `python -m streamlit run dashboard/app.py` |
| `uvicorn api.main:app` | `python -m uvicorn api.main:app` |
| `pytest` | `python -m pytest` |
| `pip install ...` | `python -m pip install ...` |

`make` is not needed on Windows. Every `make` target in the README has a plain command in
this guide.

---

## 3. Download the data

Skip this section if `data\raw\` already has the sources (check with
`python pipelines/ingest.py --list` and look in `data\raw\`).

Each download goes to `data\raw\<source>\`, and its checksum is written to
`data\raw\MANIFEST.json`. A download is refused if the file already exists, so you cannot
overwrite raw data by mistake.

```powershell
python pipelines/ingest.py --list                       # every source and its status
python pipelines/ingest.py --source locr                # LOCR crash reports (main data)
python pipelines/ingest.py --source cas_car_accidents   # national ISF crash totals
python pipelines/ingest.py --source osm_lebanon_2016    # road network as of 2016
python pipelines/ingest.py --source geoboundaries_lbn_adm2  # the 26 district outlines
python pipelines/ingest.py --source osm_lebanon_2026    # current roads, for ambulance routing
python pipelines/fetch_ems_stations.py                  # ambulance, Red Cross, civil-defence and hospital points from OSM
```

Two sources need free accounts of your own:

**ERA5-Land weather (needed for severity and analytics).**
1. Create an account at the Copernicus Climate Data Store and accept the ERA5-Land licence.
2. Create the file `%USERPROFILE%\.cdsapirc` (for example `C:\Users\moeys\.cdsapirc`) with
   two lines:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <your key>
   ```
3. `python -m pip install -e ".[weather]"` then `python pipelines/fetch_era5.py`.
   It writes one weather series per district and takes about an hour.

**Tari'ak traffic speeds (optional, for the context experiment).**
1. Accept the dataset's conditions on its Hugging Face page.
2. Sign in once: `python -c "from huggingface_hub import login; login()"` and paste your
   token at the prompt, never into a file in the repo.
3. `python pipelines/ingest.py --source tariak` (about 550 MB).

---

## 4. Build datasets, models and dashboard layers

Run these in order, from the repo folder with `.venv` active. If you have already built
everything once and the dashboard opens without a red "missing artifacts" box, you can
skip to [section 5](#5-everyday-use-start-and-stop).

### 4.1 Datasets and research reports

| # | Command | Writes | Time |
|---|---|---|---|
| 1 | `python pipelines/profile_locr.py` | `reports\research\locr_profile.md` (what is in LOCR) | < 1 min |
| 2 | `python pipelines/build_district_week.py` | `data\processed\district_week.parquet` (26 districts x every week, April 2016 to July 2024) | 1-2 min |
| 3 | `python pipelines/train_risk_baselines.py` | `reports\experiments\risk_baselines_district_week.md` (Task A comparison) | 1-2 min |
| 4 | `python pipelines/train_severity.py` | `reports\experiments\severity_fatal_vs_injury.md` (Task B) | 2-5 min |
| 4b | `python pipelines/train_risk_baselines.py --window classic` and `python pipelines/train_severity.py --window classic` | the same reports for 2016-2019 only (`..._classic.md`); `analytics_districts.py` needs the severity one | 3-6 min |
| 4c | `python pipelines/compare_windows.py` | `reports\experiments\window_comparison.md` (old vs new training years on the same test year) | 2-4 min |
| 5 | `python pipelines/analytics_districts.py` | `reports\research\analytics_districts.md` (hot spots, road factors) | 2-5 min |
| 6 | `python pipelines/evaluate_spatial_holdout.py` | `reports\experiments\risk_spatial_holdout.md` (held-out regions) | 1-2 min |

Optional, only with Tari'ak downloaded:
```powershell
python pipelines/build_context_features.py   # weather and traffic per district-week
python pipelines/train_risk_context.py       # reports\experiments\risk_context_features.md
```

### 4.2 Model artifacts for the app (required for the API and dashboard)

```powershell
python pipelines/export_models.py            # models\risk, models\severity, models\analytics
python pipelines/optimize_response.py        # models\response (several minutes: builds the drive-time graph for all of Lebanon)
python pipelines/export_dashboard_layers.py  # models\layers: crash places, test-year explanations, one dispatch route per district
```
The order matters: `export_dashboard_layers.py` reads the outputs of the two scripts above it.

**After every `git pull` that changes the dashboard or models, run these three again.** The
dashboard redesign (command map, dispatch replay, model explainer, Ask RoadGuard) is merged
into `main` and needs `models\layers`, which only `export_dashboard_layers.py` writes.

Each folder in `models\` has a `metadata.json` with the version (`YYYYMMDD-<git commit>`),
training window, test metrics and checksums of the raw files used. To keep models
elsewhere, set the folder before running the scripts, the API and the dashboard:
```powershell
$env:ROADGUARD_MODELS_DIR = "D:\roadguard-models"
```

### 4.3 Optional: report figures and PDFs

```powershell
python pipelines/report_figures.py     # reports\figures\final\
python pipelines/build_report_pdf.py   # docs\final_report.pdf and docs\pilot_pitch.pdf (uses Chrome or Edge)
```

---

## 5. Everyday use: start and stop

Every time you open a new PowerShell window:
```powershell
cd $HOME\Desktop\roadguard-ai
.\.venv\Scripts\Activate.ps1
```

### Start the dashboard
```powershell
python -m streamlit run dashboard/app.py
```
Open <http://localhost:8501> in your browser. (It runs "headless", so it may not open the
browser for you.)

### Start the API (in a second window)
```powershell
python -m uvicorn api.main:app --reload
```
Open <http://localhost:8000/docs>. `--reload` restarts the API automatically when you edit
its code; leave it out for a demo.

### Stop
Press `Ctrl+C` in each window. If you started the database: `docker compose down`.

### Use a different port
If 8501 or 8000 is busy:
```powershell
python -m streamlit run dashboard/app.py --server.port 8502
python -m uvicorn api.main:app --port 8001
```

### Show it to someone on the same Wi-Fi
```powershell
python -m streamlit run dashboard/app.py --server.address 0.0.0.0
```
Then they open `http://<your PC's IP>:8501` (find the IP with `ipconfig`, "IPv4 Address").
Windows Firewall will ask to allow Python; allow it on **private** networks only.

---

## 6. Dashboard walkthrough, page by page

The left sidebar lists eight pages in four groups. Every page starts with a grey caveat
box: it says what the numbers can and cannot be used for. Maps need an internet
connection for their background tiles; the numbers do not.

If a page shows a red box saying *"This page needs model artifacts that are not on this
machine yet"*, run the commands it shows (they are the ones in [section 4.2](#42-model-artifacts-for-the-app-required-for-the-api-and-dashboard)).

### 6.1 Command map (Command center)

![Command map](images/dashboard/overview.png)

The home page: where reported crashes concentrate.

**Controls (top row)**

| Control | Options | What it changes |
|---|---|---|
| Year | 2016-2019, 2016, 2017, 2018, 2019 | Which year's reports are counted. "2016-2019" adds all four |
| View | Hexagons, Points, Districts | **Hexagons**: reports summed into 2.5 km hexagons. **Points**: one circle per town or neighbourhood. **Districts**: each of the 26 cazas coloured by its rate per 100 km of road per year |
| Show | Reports, Casualty, Fatal | **Reports**: every crash report. **Casualty**: someone was hurt or killed. **Fatal**: someone was killed |
| 3D | on / off | Raises hexagons and districts as columns (height = value). Turn it off for a flat map |

**Map interaction.** Drag to pan, scroll to zoom, right-drag (or Ctrl+drag) to tilt and
rotate in 3D. Hover a hexagon, point or district for its numbers.

**Number tiles**

| Tile | Meaning |
|---|---|
| Crash reports | LOCR reports in the selected year(s), exact duplicate texts removed |
| Casualty crashes | Reports where at least one person was injured or killed |
| Fatal crashes | Reports where at least one person died |
| Places with reports | Distinct towns/neighbourhoods named in at least one report |
| Demand within 15 min | Share of severity-weighted crash demand within a 15-minute drive of an ambulance station mapped in OpenStreetMap, at free-flow speed |

**Right panel.** *Top risk zones*: the 10 places with the most reports (or casualty or
fatal crashes, depending on "Show"). *Forecast*: the five districts with the highest
expected crash reports in the last week with data (July 2024), with the 80% range.

**Timeline (bottom).** Crash reports per month for all districts. The shaded band is the
year you selected.

**Remember:** a point is the centre of the town named in a report, not the exact crash
site, and reports come from news and traffic accounts, so rural areas are under-counted.

### 6.2 Ask RoadGuard (Command center)

![Ask RoadGuard](images/dashboard/assistant.png)

A question box that answers from the models. It is **rule-based**: your question is matched
to one of eight fixed analyses by keywords and district names. No language model is used,
and nothing leaves your PC.

**How to use it**
- Click a **suggested question** button, or type in the box at the bottom and press Enter.
- Name a district to get its full profile: *"Tell me about Baalbek"*, *"Tripoli"*,
  *"next week in Zahle"*.
- Each answer shows a short text, a table, a small map with the district(s) highlighted,
  and **"How this was computed"** (click to expand the steps).
- **Clear conversation** empties the history.
- You can share a question as a link: `http://localhost:8501/assistant?q=Tell me about Tyre`.

**What it understands**

| Analysis | Example question | Keywords that trigger it |
|---|---|---|
| Crash rate | Which districts have the most crash reports per km of road? | per km, rate, dangerous, busiest, hot spot |
| Fatal share | Where are casualty crashes most often fatal? | fatal, deadly, death, kill, severe |
| Places | Which towns had the most crash reports in 2019? | town, village, place, location |
| Forecast | Which districts are expected to have the most crashes next week? | next week, forecast, expected, predict |
| Ambulance coverage | Which districts are hardest for ambulances to reach in 15 minutes? | reach, coverage, ambulance, response time |
| Severity drivers | What makes a crash more likely to be fatal? | why, factor, cause, explain |
| Relocating bases | How much would relocating ambulance bases help? | relocate, move, optimise, new base |
| District profile | Tell me about Baalbek | any of the 26 district names |

If nothing matches, it shows the list of questions it can answer.

### 6.3 Risk forecast (Intelligence, Task A)

![Risk forecast](images/dashboard/risk.png)

Expected crash reports per district for one week, using only information available the
week before.

**Controls**

| Control | What it does |
|---|---|
| Week slider | Any Monday from April 2016 to July 2024. The caption under it says **Out-of-sample** (17 July 2023 on, and 2020: the model never trained on them) or **In-sample** (the other weeks: the model was trained on them, shown for context) |
| District (lower section) | Picks the district for the history chart |

**Map**: each district coloured by expected reports that week. Hover for the expected
value, the chance of at least one report, and what was actually observed.

**Ranked table**

| Column | Meaning |
|---|---|
| Rank | 1 = highest expected reports that week |
| Expected | Model's average expectation of crash reports (can be fractional) |
| 80% low / 80% high | 8 weeks in 10, the real count should fall in this range |
| P(at least 1) | Probability of one or more reports in that district that week |
| Observed | What LOCR actually recorded that week |

**"One district over time" chart**: grey bars = observed weekly reports, red line = model
expectation, blue shading = the test period (July 2023 - July 2024), grey shading = 2020,
left out of training, dotted blue line = the week you picked. Counts drop sharply after 2019
because far fewer crashes were posted, not because roads got safer.

**Score tiles (test period, July 2023 - July 2024)**

| Tile | Meaning |
|---|---|
| Poisson deviance | Main error measure for counts. Lower is better. The green/red difference compares it with simply using each district's historical average |
| Mean absolute error | On average, how many reports the forecast was off by |
| PR-AUC for any crash that week | How well the model ranks district-weeks that had at least one report above those that had none (1.0 = perfect) |

### 6.4 Hot spots and roads (Analytics)

![Hot spots](images/dashboard/hotspots.png)

Which districts stand out, and which road features go with more or deadlier crashes.

**Map layer** (radio buttons)

| Layer | Meaning |
|---|---|
| Crash reports per 100 road km per year | Report rate using road length as exposure, smoothed toward the national rate where crashes are few ("EB" = empirical Bayes) |
| Hot spots: crash report rate (Gi*) | Getis-Ord Gi* test: **hot** = a district and its neighbours are higher than chance would give; **cold** = lower; with 90/95/99% confidence |
| Fatal share of casualty crashes | Of the crashes that hurt someone, the share where someone died (smoothed) |
| Hot spots: fatal share (Gi*) | Same test on fatal share |
| Junctions per road km (OSM 2016) | Road-network complexity |

**"What the test finds"** lists hot and cold districts for each measure. With only 26
districts, read 90% results as tentative.

**"Crash reports vs road network" table**: rate ratios from a negative binomial model.
A rate ratio of 1.30 means one standard deviation more of that road characteristic goes with
30% more crash reports per km; the 95% CI is the uncertainty range. If the CI includes
1.00, the effect is not clear.

**"Road characteristics against crash outcomes" scatter**: pick a road characteristic (x)
and an outcome (y). Each bubble is a district, sized by casualty crashes. The title gives
Spearman's rho (-1 to +1, the strength of the rank relationship) and its p-value (below
0.05 is conventionally "significant"). These are district-level patterns, not facts about
individual roads.

**District table** (expander at the bottom): every number per district, sortable by
clicking a column header.

### 6.5 Model explainer (Analytics, Task B)

![Model explainer](images/dashboard/severity.png)

Given that a crash injured someone, how likely is it that someone died, and why. All
results are on the casualty crashes of July 2023 - July 2024, which the model never saw during
training.

It has four tabs.

**Tab 1: Feature importances**
- *Left chart*: how much each factor group moves the served logistic model's
  prediction on average (mean absolute contribution, in log-odds).
- *Right chart*: a cross-check from a different model (gradient boosting) explained with
  SHAP. If both agree on the top factors, that is reassuring.
- *Summary beeswarm*: each dot is one test-period crash for one factor. Right of zero pushes toward
  "fatal", left pushes toward "injury only". Red dots are crashes that were actually fatal.

**Tab 2: Model performance**

| Tile | Meaning |
|---|---|
| PR-AUC | Main score for rare outcomes. Random guessing scores the base rate (shown as "chance") |
| ROC-AUC | Chance the model ranks a random fatal crash above a random non-fatal one (0.5 = random, 1 = perfect) |
| Calibration error (ECE) | How far predicted probabilities are from observed rates. Closer to 0 is better |
| Fatal crashes in riskiest 10% | If you only looked at the 10% of crashes the model rates riskiest, the share of fatal crashes you would find |

*Calibration chart*: if the red line follows the dashed diagonal, "predicted 20%" really
means about 20% were fatal. *Gain chart*: how fast fatal crashes are found when checking the
riskiest first, against random order (dashed).

**Tab 3: Individual predictions**

Choose at the top:
- **A real test-period crash**: pick "Highest predicted risk", "Fatal crashes" or "All
  crashes", then a crash from the list. The card shows what the report said and the real
  outcome.
- **A what-if scenario**: set district, crash type, hour posted, day, month, rain (mm),
  number of cars, motorcycles and trucks, and the toggles Pedestrian / Hit a barrier / On a
  highway. The prediction updates as you change anything.

Outputs: *Predicted chance of a fatal outcome*, *Compared with an average casualty crash*
(e.g. 3.2x), and a **waterfall chart**: it starts at the average crash, each bar adds one
factor's contribution (red raises the risk, blue lowers it), and ends at this crash.

**Tab 4: Feature dependence**

Pick a factor. Each dot is a test-period crash, placed by the factor's value (x) and how much it
moved the prediction (y), coloured by crash type. It shows, for example, at which hours the
time of day pushes risk up.

Note: "hour" is when the report was posted, not exactly when the crash happened.

### 6.6 Dispatch replay (Response)

![Dispatch replay](images/dashboard/dispatch.png)

An animated replay of one simulated ambulance call: base to crash to hospital.

**Controls**

| Control | What it does |
|---|---|
| Quick scenarios | Four buttons: the districts where relocating bases saves the most drive time |
| Crash place | One place per district: its busiest severity-weighted LOCR place |
| Base plan | Which set of ambulance bases to dispatch from (see the plan table in 6.7) |
| Traffic | free-flow (100% speed), busy (85%), congested (70%) |
| Crash type, Hour (right panel) | Inputs to the severity estimate |

**Tiles**

| Tile | Meaning |
|---|---|
| Response time (call to scene) | 2-minute dispatch delay + drive. Under it: the same with current OSM bases, for comparison |
| Drive to scene | Drive time and km on the road graph |
| Scene to hospital | Drive to the nearest hospital by drive time |
| Call to hospital arrival | Dispatch + drive + time on scene + transport |

The map animates the ambulance along its route. A yellow caveat appears if OSM maps no
station near that district (a gap in the map data, not necessarily in reality).

**Right panel**: the chance a casualty crash like this is fatal, its band (LOW, TYPICAL,
ELEVATED, HIGH), the main factors, the assigned hospital and the dispatched unit.

**"Same call under each base plan"** table compares all plans for this place.

The first replay can take up to half a minute on a slow connection (it loads the map
library from the internet).

### 6.7 Ambulance coverage (Response, Task C)

![Ambulance coverage](images/dashboard/response.png)

How much serious-crash demand ambulances can reach, now and under a planned set of bases.

**Controls**

| Control | Options |
|---|---|
| Base plan | See below |
| Traffic | free-flow, busy, congested |

| Plan | Bases | Meaning |
|---|---|---|
| Current (stations mapped in OSM) | 31 | Ambulance, Red Cross and civil-defence stations on OpenStreetMap |
| Same number of bases, relocated (p-median) | 31 | Same count, placed to minimise average drive time to demand |
| Same number, relocated (max 15-min coverage) | 31 | Same count, placed to cover as much demand as possible within 15 minutes |
| Current + new bases up to 47 (LRC centre count) | 47 | Keep current bases, add 16 new ones |
| 47 bases placed from scratch (p-median) | 47 | Ideal layout with 47 bases |

**Tiles**: number of bases; share of demand within 8 and within 15 minutes; average drive
to the scene. The small green/red numbers compare with the current bases.

**Map**: each dot is a crash place, sized by severity-weighted demand and coloured by
minutes to the nearest base (green = close, red = far). Blue = plan bases that already
exist, white = new or moved bases, grey = current bases (when another plan is selected).

**Bar chart**: demand within 15 minutes for each district, current (grey) vs selected plan
(red).

**Simulate a year of crash calls**

| Input | Meaning |
|---|---|
| Crash calls per year | Default = ISF injury crashes per year, 2016-2018 |
| Ambulances per base | 1 to 5 |
| Replications | How many times to repeat the random year (more = steadier average, slower) |

Click **Run simulation**. For the current plan and your chosen plan you get: median
response time, 90th percentile (9 calls in 10 are faster than this), share within 15
minutes, share of calls that had to wait for a free ambulance, and how busy units were.

**Remember:** "current" means stations mapped in OSM (31), while the Lebanese Red Cross
alone reports 47 centres. Drive times use fixed speeds per road type, not live traffic.

### 6.8 Models and data (About)

![Models and data](images/dashboard/models.png)

The pipeline diagram (data, preprocessing, modelling, evaluation, deployment); one card per
model with its version, export date and test metrics; the data-source registry (title,
role, status, licence, coverage); and the list of known limits. Use this page when someone
asks "where does this come from?".

---

## 7. Using the API

Start it with `python -m uvicorn api.main:app --reload`, then open
<http://localhost:8000/docs>.

### 7.1 Using the /docs page (no code needed)

1. Click an endpoint to open it (for example `POST /predict/risk`).
2. Click **Try it out**.
3. Edit the example request in the box.
4. Click **Execute**.
5. Scroll down to **Response body**. "Code 200" means success.

There is also <http://localhost:8000/redoc> for a read-only reference.

### 7.2 Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Status, version, disclaimer |
| GET | `/sources` | Data-source registry |
| GET | `/models` | Each model's version, training window, test metrics, data checksums |
| GET | `/risk-map?week=2019-06-10` | Task A forecast for all 26 districts in one week (latest week if omitted) |
| POST | `/predict/risk` | Task A forecast for one district and week |
| POST | `/predict/severity` | Task B: chance a casualty crash is fatal, with its drivers |
| GET | `/districts` | District polygons (GeoJSON) with rates, hot-spot classes, road network |
| GET | `/districts/{caza_code}` | One district's row |
| GET | `/explain/risk` | Task A rate ratios per standard deviation, with 95% CI |
| GET | `/explain/severity` | Task B SHAP summary on 2019 |
| GET | `/dispatch/plans` | Ambulance base plans and their coverage |
| GET | `/dispatch/plans/{plan_id}?speed_factor=0.85` | One plan's bases and coverage by district |
| POST | `/dispatch/simulate` | One simulated year of crash calls for a plan |

### 7.3 District codes

| Code | District | Code | District | Code | District |
|---|---|---|---|---|---|
| 10 | Beirut | 33 | Zgharta | 55 | Rashaya |
| 21 | Baabda | 34 | Batroun | 61 | Saida |
| 22 | Matn | 35 | Akkar | 62 | Tyre |
| 23 | Chouf | 36 | Bcharre | 63 | Jezzine |
| 24 | Aley | 37 | Minieh-Danniyeh | 71 | Nabatieh |
| 25 | Keserwan | 51 | Zahle | 72 | Bint Jbeil |
| 26 | Jbeil | 52 | West Bekaa | 73 | Marjayoun |
| 31 | Tripoli | 53 | Baalbek | 74 | Hasbaya |
| 32 | Koura | 54 | Hermel | | |

### 7.4 Example requests from PowerShell

`Invoke-RestMethod` is built into PowerShell. (`curl` in PowerShell is a different command;
use `curl.exe` if you want real curl.)

**Is it running?**
```powershell
Invoke-RestMethod http://localhost:8000/health
```

**Risk forecast for Beirut, week of 10 June 2019**
```powershell
$body = @{ caza_code = "10"; week = "2019-06-10" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict/risk `
  -ContentType "application/json" -Body $body
```
Response fields: `expected_reports` (average expectation), `p_at_least_one`,
`interval80_low` / `interval80_high` (80% range), `observed_reports` (what LOCR recorded),
`out_of_sample` (true from 17 July 2023 and for 2020), `risk_rank` (1 = highest that week).
Any date works; it is moved to the Monday of its week. Weeks must be between April 2016 and
mid-July 2024.

**All districts for one week, highest first**
```powershell
(Invoke-RestMethod "http://localhost:8000/risk-map?week=2019-06-10").districts |
  Sort-Object risk_rank | Format-Table caza, expected_reports, interval80_low, interval80_high
```

**Severity what-if: a truck and a motorcycle in Baalbek at 4 am on a Saturday in August**
```powershell
$body = @{
  caza_code = "53"; crash_type = "truck_motorcycle"; hour = 4; day_of_week = 5; month = 8
  n_cars = 0; n_bikes = 1; n_trucks = 1; pedestrian = $false; barrier = $false
  on_highway = $false; precip_mm = 0.0; temperature_c = 20.0
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict/severity `
  -ContentType "application/json" -Body $body
```
- `crash_type`: `vehicle_vehicle`, `single_vehicle`, `pedestrian`, `motorcycle`, `truck`,
  `truck_motorcycle`, `other`.
- `day_of_week`: 0 = Monday ... 6 = Sunday. `hour`: 0-23.
- Response: `p_fatal` (probability), `base_rate` (the average it compares with: the fatal share of casualty crashes in
  the recent reporting period, 2021 to mid-2023, about 16%),
  `relative_to_average`, `band` (`high` at 2x average or more, `elevated` at 1.25x, `low` at
  0.6x or less, else `typical`), `contributions` (log-odds per factor; positive raises risk).

**Compare ambulance plans in heavy traffic**
```powershell
Invoke-RestMethod "http://localhost:8000/dispatch/plans/relocate_pmedian?speed_factor=0.7"
```
`plan_id`: `current`, `relocate_pmedian`, `relocate_max_coverage`, `expand_to_lrc`,
`redesign_pmedian`. `speed_factor`: 1 = free-flow, 0.85 = busy, 0.7 = congested.

**Simulate a year of calls**
```powershell
$body = @{ plan = "relocate_pmedian"; calls_per_year = 3766; units_per_base = 1
           reps = 3; seed = 0; speed_factor = 1.0 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/dispatch/simulate `
  -ContentType "application/json" -Body $body
```
Limits: at most 50,000 calls, 5 units per base, 5 replications.

**Save a GeoJSON of the districts for QGIS**
```powershell
Invoke-RestMethod http://localhost:8000/districts | ConvertTo-Json -Depth 20 |
  Out-File districts.geojson -Encoding utf8
```

### 7.5 From Python
```python
import requests
r = requests.post("http://localhost:8000/predict/risk",
                  json={"caza_code": "53", "week": "2019-11-04"})
print(r.json())
```

### 7.6 Error codes

| Code | Meaning | Fix |
|---|---|---|
| 404 | Week outside 2016-04-04 to 2024-07-15, or unknown district in the path | Use a date in that range or a code from 7.3 |
| 422 | Request failed validation (wrong code, hour 25, too many calls) | The body says which field is wrong |
| 503 | A model artifact is missing | The body names the script; run section 4.2 |

---

## 8. The database (optional)

The API and dashboard do not need it. It is for SQL work on the cleaned roads, crash
reports and CAS totals (PostGIS, schema `roadguard`).

```powershell
docker compose up -d db          # start (first time downloads the image)
docker compose ps                # wait until db shows "healthy"
python pipelines/load_db.py      # load roads, LOCR and CAS (reads .env)
docker compose exec db psql -U roadguard -d roadguard -c "\dt roadguard.*"   # list tables
```
Open an SQL prompt with `docker compose exec db psql -U roadguard -d roadguard`, then for
example:
```sql
SELECT count(*) FROM roadguard.research_accidents;   -- excludes any synthetic test rows
\q
```
Stop with `docker compose down` (keeps the data) or `docker compose down -v` (deletes it).
You can also connect with pgAdmin or DBeaver: host `localhost`, port `5432`, user
`roadguard`, password from `.env`, database `roadguard`.

---

## 9. Running the tests

```powershell
python -m pytest -m "not integration"
```
- Without built models, the dashboard page tests are **skipped** (they need your real
  `models\`). Once section 4.2 is done, they run too. Any **failed** is a real problem;
  *skipped* is not.
- API tests build tiny toy models from random numbers, so they pass without data.

Useful variants:
```powershell
python -m pytest tests/unit/test_api.py -q        # one file
python -m pytest -k severity -q                   # tests whose name contains "severity"
python -m pytest -x                               # stop at the first failure
```

Database test (needs section 8 running):
```powershell
$env:DATABASE_URL = "postgresql://roadguard:change-me@localhost:5432/roadguard"
python -m pytest -m integration
```

Code style check: `python -m ruff check src api dashboard pipelines tests`.

The same tests run on GitHub for every pull request (`.github/workflows/ci.yml`).

---

## 10. Retraining and adding new data

### 10.1 Retrain on the same data

Retraining is just re-running the pipelines. The order:
```powershell
python pipelines/build_district_week.py
python pipelines/train_risk_baselines.py
python pipelines/train_risk_baselines.py --window classic
python pipelines/train_severity.py
python pipelines/train_severity.py --window classic
python pipelines/compare_windows.py
python pipelines/analytics_districts.py
python pipelines/evaluate_spatial_holdout.py
python pipelines/export_models.py
python pipelines/optimize_response.py
python pipelines/export_dashboard_layers.py
```
The two `--window classic` runs are needed because district analytics and the region
hold-out still use 2016-2019 and read the `..._classic` reports (`analytics_districts.py`
stops if the classic severity report is missing). `compare_windows.py` only refreshes the old-vs-new table in section 10.3; skip it
if you are short of time. `optimize_response.py` is only needed when the roads, stations or
ambulance settings change; add `--skip-routes` to `export_dashboard_layers.py` to reuse the
existing dispatch routes.

Then restart the API and dashboard (Ctrl+C and start again), because they load the models
once and keep them in memory. Check the new version on the *Models and data* page or at
`/models`. Commit the changed reports under `reports\` if the numbers changed; `models\` and
`data\` are never committed.

To keep the old models, rename the folder first (`Rename-Item models models_old`), or point
`ROADGUARD_MODELS_DIR` somewhere new.

### 10.2 A new LOCR release (if the LOCR team replies with newer data)

Raw data is never overwritten, so the new file needs a new name.

**If they publish a new zip at the same link:**
```powershell
Rename-Item data\raw\locr\locr-dataset.zip locr-dataset_2026-07.zip
python pipelines/ingest.py --source locr
```
Pipelines always use the **most recent** entry for a source in `MANIFEST.json`, so the new
download is picked up automatically. (The old entry still points to the old name; that is
fine, it is only history.)

**If they send you a file by email or link:** put it in `data\raw\locr\` with a dated name
(e.g. `locr-dataset_2026-12.zip`) and record it in the manifest:
```powershell
python -c "from pathlib import Path; from roadguard.ingestion.download import record_in_manifest as r; print(r(Path('data/raw/MANIFEST.json').resolve(), 'locr', Path('data/raw/locr/locr-dataset_2026-12.zip').resolve(), 'email from LOCR team, 2026-12'))"
```
The file must have the same layout as the public LOCR zip. Run
`python pipelines/profile_locr.py` first: its report shows the date range and any columns
that changed.

### 10.3 Training years and the 2020 gap

LOCR covers 7 February 2015 to 22 July 2024. The years used for training and testing are
set in one place, the `windows:` section of `configs/model.yaml`, and every script that
trains or exports a model takes `--window NAME`:

| Window | Training years | Left out | Test period | Used by |
|---|---|---|---|---|
| `extended` (default) | 2016-2019 and 2021 to mid-July 2023 | 2020 (COVID) | 17 Jul 2023 - 21 Jul 2024 | Task A and B models, the app |
| `classic` | 2016-2018 | none | 2019 | district analytics, ambulance planning, region hold-out |

**Why the post-2019 years need care.** Far fewer crashes were posted after 2019 (about 3,800
LOCR reports in 2019, 1,200 in 2021, 300 in 2023, 700 in the first half of 2024), and the
ones that were posted are more often fatal (8% of casualty crashes in 2016-2019, 12-20% in
2021-2024). Both are reporting changes, not safer or deadlier roads. The models handle it
three ways:

- a `reporting_regime` feature, 1 from 2021 on, in both models;
- `national_roll_mean_13`, national reports over the past 13 weeks, in the risk model;
- `balance_regimes: true`: training weights give 2016-2019 and 2021-2024 equal total weight,
  so the few recent rows are not drowned out by the old ones.

2020 stays out of training and scoring, but its weekly counts still feed the lag features
of early 2021 (a forecaster in January 2021 would have known them). 2021 was also disrupted
(lockdown January-February 2021, fuel shortage in the summer); `compare_windows.py` shows
what leaving it out does.

**Old vs new on the same test year** (`reports\experiments\window_comparison.md`,
17 July 2023 - 21 July 2024):

| Training data | Risk: deviance (lower better) | Risk: MAE | Risk: PR-AUC | Severity: PR-AUC (higher better) | Severity: Brier (lower better) | Severity: mean predicted fatal (13.2% observed) |
|---|---|---|---|---|---|---|
| 2016-2018 (the old served models) | 1.377 | 0.795 | 0.655 | 0.245 | 0.1131 | 7.7% |
| 2016-2019 | 1.370 | 0.783 | 0.658 | 0.218 | 0.1138 | 8.0% |
| 2016-2019 + 2021-Jul 2023, flag + balanced weights (**new default**) | 1.369 | 0.674 | 0.705 | 0.340 | 0.1013 | 12.9% |
| same, 2021 also left out | 1.294 | 0.664 | 0.693 | 0.370 | 0.1001 | 17.4% |
| 2021-Jul 2023 only | 1.273 | 0.629 | 0.728 | 0.384 | 0.0979 | 11.6% |

Severity gains clearly from the new years (the bootstrap intervals exclude zero). For risk
the main error score (deviance) barely moves and its interval includes zero, while MAE,
PR-AUC and Brier improve. Training on 2021-2023 alone scores best on this one test year;
the report discusses why the default still keeps 2016-2019.

**To change the years**, edit `configs/model.yaml` (for example add `[2021-01-01, 2022-01-01]`
under `exclude`, or move `test` when newer LOCR data arrives), then rerun:
```powershell
python pipelines/build_district_week.py
python pipelines/train_risk_baselines.py
python pipelines/train_severity.py
python pipelines/compare_windows.py
python pipelines/export_models.py
python pipelines/export_dashboard_layers.py
```
The severity model needs ERA5-Land weather for every training day. If `train_severity.py`
stops with "No ERA5-Land weather for ...", fetch the missing years first:
```powershell
python pipelines/fetch_era5.py --start 2021-01-01 --end 2024-07-31
```
To go back to the old models: add `--window classic` to the commands above.

### 10.4 Ministry of Interior / ISF records

Police records will arrive in their own format (Excel or CSV, Arabic columns, district
names spelled differently). The pipelines cannot read them yet. When the file arrives:

1. Save it untouched as `data\raw\isf_records\<name>_<date>.xlsx` and record it in the
   manifest as in 10.2 (source name `isf_records`).
2. Add a source entry for it in `configs/data.yaml` (title, owner, licence/terms of the data
   sharing agreement, coverage).
3. A loader is needed in `src\roadguard\ingestion\` that maps its columns to the same fields
   LOCR uses (date, caza code, casualties, fatalities, crash type). District names map to
   codes with the table in 7.3.
4. Then it can join the district-week panel and the severity data, and be used to check how
   complete LOCR is.

Ask in the project for this loader when you have a sample of the file; it takes a few rows
to write it correctly. Keep the original file out of Git and out of chat if the agreement
says it is confidential.

### 10.5 Real ambulance station list (from the Red Cross or Civil Defence)

The "current" plan uses stations mapped in OpenStreetMap. A real list (name, latitude,
longitude, provider) would replace it in `pipelines/fetch_ems_stations.py` /
`src\roadguard\ingestion\ems.py`. After that, run `optimize_response.py` and
`export_dashboard_layers.py` again.

---

## 11. Troubleshooting on Windows

| Problem | Cause | Fix |
|---|---|---|
| `Access is denied` when running `streamlit`, `pytest`, `uvicorn`, `pip` | Smart App Control blocks `.exe` launchers in `.venv\Scripts` | Use `python -m streamlit`, `python -m pytest`, `python -m uvicorn`, `python -m pip` |
| `running scripts is disabled on this system` when activating | PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `ModuleNotFoundError: No module named 'roadguard'` (or `streamlit`, `fastapi`, ...) | The `.venv` is not active, or packages not installed | `.\.venv\Scripts\Activate.ps1`, then `python -m pip install -e ".[dev,api,db,dashboard,geo,ml]"` |
| `python` opens the Microsoft Store | Python not on PATH | Re-run the Python installer, tick "Add python.exe to PATH"; or turn off the "App execution aliases" for python in Windows Settings |
| Dashboard page shows red "needs model artifacts" box | `models\` incomplete (often after `git pull`) | Run the commands it shows (section 4.2) |
| API answers 503 | Same as above | Section 4.2 |
| API answers 404 for a week | Week outside 2016-04 to 2024-07 | Use a date in range |
| Pipeline stops with `No <source> download in ...MANIFEST.json` | That source was never downloaded | The message gives the `ingest.py` command |
| `FileExistsError ... raw data is immutable` | You tried to download a source that is already there | Nothing to do; or rename the old file first (section 10.2) |
| `Port 8501 is already in use` / `[Errno 10048]` on 8000 | An old dashboard or API is still running | Close that window, or use `--server.port 8502` / `--port 8001`. To find it: `Get-NetTCPConnection -LocalPort 8501` |
| Map is blank or grey | No internet (background tiles and deck.gl load online) | Connect; numbers and tables still work offline |
| Dispatch replay stays empty | Map library still loading on a slow line | Wait up to 30 seconds; refresh the page |
| Dashboard shows old numbers after retraining | Models are cached in memory | Stop with Ctrl+C and start again; or the menu (top right) > "Clear cache" and rerun |
| `docker` not found | Docker Desktop not running, or PowerShell opened before installing | Start Docker Desktop, wait for "Engine running", open a new window |
| `port is already allocated` on 5432 | A local PostgreSQL is running | Stop it, or set `POSTGRES_PORT=5433` in `.env` and use 5433 in `DATABASE_URL` |
| Schema changed but tables didn't | Schema only loads on a fresh database | `docker compose down -v` then `docker compose up -d db` |
| `optimize_response.py` seems stuck | It builds the drive-time graph for all of Lebanon | Normal: several minutes. Leave it running |
| `git pull` says local changes would be overwritten | You edited a tracked file | `git stash`, `git pull`, then `git stash pop` |
| Long paths error during install | Windows 260-character path limit | Keep the repo in a short path such as `C:\Users\<you>\Desktop\roadguard-ai` |
| Arabic text shows as `???` in PowerShell | Console encoding | `chcp 65001` before running, or read the output files in VS Code |

If something else fails, copy the **last 20 lines** of the error (not your `.env` or tokens)
into the project chat.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Caza | District. Lebanon has 26; RoadGuard works at this level |
| LOCR | Lebanese Observatory for Crashes on Road (CNRS GEOAI group): crash reports collected from news and traffic-alert posts |
| CAS / ISF | Central Administration of Statistics / Internal Security Forces: official national crash totals |
| OSM | OpenStreetMap, the source of roads, stations and hospitals |
| ERA5-Land | Copernicus hourly weather reanalysis |
| Casualty crash | A crash where at least one person was injured or killed |
| Out-of-sample | Data the model never saw while training (July 2023 - July 2024 here, and 2020). The honest test |
| 80% interval | Range that should contain the real value 8 times in 10 |
| Poisson deviance | Error measure for counts; lower is better |
| PR-AUC | Ranking score for rare outcomes; compare with the base rate |
| ROC-AUC | Ranking score; 0.5 is random, 1 is perfect |
| Calibration / ECE | Whether predicted probabilities match observed rates; ECE closer to 0 is better |
| Log-odds | The scale the logistic model adds factors on; positive = more likely fatal |
| SHAP | A method that splits a prediction into per-feature contributions |
| Getis-Ord Gi* | Test for clusters of high (hot) or low (cold) values among neighbouring districts |
| Empirical Bayes (EB) | Smoothing small-number rates toward the national average |
| Rate ratio (IRR) | Multiplier on the crash rate for one standard deviation more of a feature |
| p-median | Places bases to minimise average drive time to demand |
| Maximal coverage | Places bases to cover as much demand as possible within a time limit |
| Severity-weighted demand | Crash places weighted more when their crashes are more often fatal |
| Speed factor | Multiplier on road speeds: 1 free-flow, 0.85 busy, 0.7 congested |
| Artifact | A saved, versioned model or data layer in `models\` |
