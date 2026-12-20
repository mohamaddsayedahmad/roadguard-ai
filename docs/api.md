# API

Run `python -m uvicorn api.main:app --reload` (or `make api`), then open
<http://localhost:8000/docs> for the interactive page. The models must be exported first:

```powershell
python pipelines/export_models.py      # risk, severity, analytics
python pipelines/optimize_response.py  # response (ambulance bases)
```

Artifacts are read from `models/` (or from `ROADGUARD_MODELS_DIR`), loaded once and cached.
Every prediction carries the `model_version` it came from (`YYYYMMDD-<git commit>`).

All outputs are research estimates on LOCR crash reports, 2016-2024 (2020 left out), at
caza (district) level. They are not predictions of individual crashes and not dispatch instructions.

## Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | Status, version and disclaimer |
| GET | `/sources` | Data-source registry |
| GET | `/models` | Each model's version, training window, test metrics and data checksums |
| GET | `/risk-map?week=` | Task A forecast for all 26 cazas in one week (latest week if omitted) |
| POST | `/predict/risk` | Task A forecast for one caza and week |
| POST | `/predict/severity` | Task B: P(fatal \| casualty crash) and its drivers |
| GET | `/districts` | District polygons (GeoJSON) with rates, hot-spot classes and road network |
| GET | `/districts/{caza_code}` | One district's row of the same table |
| GET | `/explain/risk` | Task A incidence-rate ratios per standard deviation, with 95% CI |
| GET | `/explain/severity` | Task B SHAP summary on the 2019 test crashes |
| GET | `/dispatch/plans` | Ambulance base plans and their drive-time coverage |
| GET | `/dispatch/plans/{plan_id}?speed_factor=` | A plan's bases and coverage by caza |
| POST | `/dispatch/simulate` | One simulated year of crash calls for a plan |

## Errors

| Code | When | Body |
|---|---|---|
| 404 | Week outside 2016-04-04 to 2019-12-23, or unknown caza in a path | `{"detail": "No data for the week of 2024-01-01; available weeks run from ..."}` |
| 422 | Request fails validation (unknown caza code, hour 25, too many calls, ...) | FastAPI validation list |
| 503 | A model artifact is missing | `{"detail": "... Run: python pipelines/export_models.py", "artifact": "risk"}` |

## Task A: risk

`POST /predict/risk`
```json
{"caza_code": "10", "week": "2019-06-10"}
```
Any date works; it is moved to the Monday of its week. Response:
```json
{"caza_code": "10", "caza": "Beirut", "week": "2019-06-10",
 "expected_reports": 17.01, "p_at_least_one": 0.99997,
 "interval80_low": 9.0, "interval80_high": 26.0,
 "observed_reports": 10, "out_of_sample": true, "risk_rank": 1}
```
`expected_reports` is the negative binomial mean of LOCR crash reports, an indicator of
reported crashes rather than all crashes. The 80% interval comes from the fitted
negative binomial distribution. The model is trained on weeks before 2019, so every 2019
week is `out_of_sample`.

## Task B: severity

`POST /predict/severity`
```json
{"caza_code": "53", "crash_type": "truck_motorcycle", "hour": 4, "day_of_week": 5,
 "month": 8, "n_cars": 0, "n_bikes": 1, "n_trucks": 1,
 "pedestrian": false, "barrier": false, "on_highway": false,
 "precip_mm": 0.0, "temperature_c": 20.0}
```
`crash_type` is one of `vehicle_vehicle`, `single_vehicle`, `pedestrian`, `motorcycle`,
`truck`, `truck_motorcycle`, `other`. `day_of_week` is 0 = Monday. Response:
```json
{"p_fatal": 0.606, "base_rate": 0.085, "relative_to_average": 7.16, "band": "high",
 "contributions": {"district": 1.07, "post time of day": 0.58, "vehicles involved": 0.57,
                   "crash type": 0.43, "month": 0.26, "...": "..."},
 "model_version": "20261206-5ca2938"}
```
`contributions` are on the log-odds scale, relative to an average 2016-2018 casualty crash
(positive pushes the probability up). `band`: high at twice the base rate or more,
elevated at 1.25 times, low at 0.6 times or less, otherwise typical.

## Response: ambulance bases

| `plan_id` | Plan | Bases | Within 15 min (severity-weighted) |
|---|---|---|---|
| `current` | Bases mapped in OSM | 31 | 68% |
| `relocate_pmedian` | Same number, p-median sites | 31 | 93% |
| `relocate_max_coverage` | Same number, maximal 15-minute coverage | 31 | 97% |
| `expand_to_lrc` | Current bases plus 16 new ones | 47 | 95% |
| `redesign_pmedian` | 47 bases, p-median sites | 47 | 96% |

`speed_factor` scales road speeds (1 = free flow, 0.7 = heavy traffic).

`POST /dispatch/simulate`
```json
{"plan": "relocate_pmedian", "calls_per_year": 3766, "units_per_base": 1, "reps": 3,
 "seed": 0, "speed_factor": 1.0}
```
`calls_per_year` defaults to the CAS (ISF) annual crash volume, 2016-2018. The response
gives `mean`, `min` and `max` over the replications of `median_min`, `p90_min`,
`within_8_min`, `within_15_min`, `queued_share` and `mean_utilisation`. Limits: at most
50,000 calls, 5 units per base and 5 replications.

## Tests

`tests/unit/test_api.py` builds a complete toy `models/` tree from random numbers (no real
data) and checks every endpoint, the schemas and the 404, 422 and 503 paths.
