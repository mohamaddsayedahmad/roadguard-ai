"""API tests against small toy artifacts (random numbers made here, not data).

The fixture writes a complete models/ tree to a temporary folder: a negative binomial
risk model on a toy panel, a logistic severity model on toy crashes, toy districts and a
toy response plan set. The tests check wiring, schemas and error handling, not accuracy.
"""

import json

import numpy as np
import pandas as pd
import pytest

for _mod in ("fastapi", "joblib", "pyarrow", "scipy", "sklearn", "statsmodels"):
    pytest.importorskip(_mod)
import joblib  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.deps import store  # noqa: E402
from api.main import app  # noqa: E402
from roadguard.features.district_week import TARGET, feature_columns  # noqa: E402
from roadguard.features.severity import CATEGORICAL, NUMERIC, build_crashes  # noqa: E402
from roadguard.models.risk.baselines import NegativeBinomialGLM  # noqa: E402
from roadguard.serving.store import ArtifactStore  # noqa: E402

CAZAS = ["10", "53"]


def meta(root, name, **extra):
    (root / name / "metadata.json").write_text(
        json.dumps({"name": name, "version": "test-1", **extra}), encoding="utf-8")


def toy_risk(root, rng):
    (root / "risk").mkdir()
    weeks = pd.date_range("2017-01-02", periods=150, freq="W-MON")
    panel = pd.DataFrame([(c, w) for c in CAZAS for w in weeks], columns=["caza_code", "week"])
    for f in feature_columns():
        panel[f] = rng.uniform(0, 3, size=len(panel))
    panel[TARGET] = rng.poisson(3, size=len(panel))
    model = NegativeBinomialGLM(feature_columns()).fit(panel[panel["week"] < "2019-01-01"])
    joblib.dump(model, root / "risk" / "model.joblib")
    panel.to_parquet(root / "risk" / "panel.parquet", index=False)
    meta(root, "risk", train_end="2019-01-01")


def toy_severity(root, rng):
    from pipelines.train_severity import logistic

    (root / "severity").mkdir()
    n = 400
    reports = pd.DataFrame({
        "posted_at": pd.Timestamp("2017-01-01") + pd.to_timedelta(
            rng.integers(0, 700 * 24, n), unit="h"),
        "injurednb_acc": 1, "victimnb_acc": rng.binomial(1, 0.2, n),
        "text_acc": [f"t{i}" for i in range(n)], "caza_code": rng.choice(CAZAS, n),
        "type_acc": rng.choice(["1-Cars", "1-Bikes, 1-Trucks", "Human"], n),
        "category_acc": rng.choice(["Vehicle-Vehicle", "Vehicle-Pedestrian",
                                    "Truck-Motorcycle"], n),
        "mentions_highway": rng.random(n) < 0.2, "mentions_road": rng.random(n) < 0.6,
        "source_acc": rng.choice(["a", "b"], n),
    })
    roads = pd.DataFrame({"caza_code": CAZAS, "road_density_km_per_km2": [20.0, 1.0],
                          "major_road_share": [0.3, 0.1]})
    days = pd.date_range("2016-12-31", "2019-01-02", freq="D")
    weather = pd.DataFrame([(c, d) for c in CAZAS for d in days], columns=["caza_code", "day"])
    weather["precip_mm"], weather["t2m_c"] = 0.0, 18.0
    crashes = build_crashes(reports, roads, weather, "2016-01-01", "2020-01-01")
    model = logistic(0.1).fit(crashes[NUMERIC + CATEGORICAL], crashes["fatal"])
    z = model.named_steps["pre"].transform(crashes[NUMERIC + CATEGORICAL])
    model.train_design_mean_ = np.asarray(z.toarray() if hasattr(z, "toarray") else z).mean(0)
    joblib.dump(model, root / "severity" / "model.joblib")
    roads.to_csv(root / "severity" / "caza_roads.csv", index=False)
    meta(root, "severity", base_rate=float(crashes["fatal"].mean()), typical_source="a",
         typical_mentions_road=True)


def toy_analytics(root):
    (root / "analytics").mkdir()
    feats = [{"type": "Feature", "properties": {"caza_code": c, "caza": c},
              "geometry": {"type": "Polygon", "coordinates": [[[35 + i, 33], [35.5 + i, 33],
                                                               [35.5 + i, 34], [35 + i, 33]]]}}
             for i, c in enumerate(CAZAS)]
    (root / "analytics" / "districts.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    pd.DataFrame({"caza_code": CAZAS, "caza": ["Beirut", "Baalbek"],
                  "fatal_share_eb": [0.03, np.nan]}).to_csv(root / "analytics" / "districts.csv",
                                                            index=False)
    (root / "analytics" / "report.json").write_text(json.dumps({
        "risk_model_irr": {"lag_1": {"irr_per_sd": 1.1, "ci95": [1.0, 1.2]}},
        "severity_shap": {"mean_abs_shap": {"caza_code": 0.4}}}), encoding="utf-8")
    meta(root, "analytics")


def toy_response(root, rng):
    (root / "response").mkdir()
    n_cand, n_dem = 4, 6
    np.savez(root / "response" / "matrices.npz",
             base_to_demand=rng.uniform(1, 30, (n_cand, n_dem)),
             demand_to_hospital=rng.uniform(1, 10, n_dem),
             nearest_hospital=np.zeros(n_dem, dtype=int),
             hospital_to_candidate=rng.uniform(1, 10, (1, n_cand)),
             hour_profile=np.ones(24))
    cands = [{"lon": 35.5, "lat": 33.9, "name": "", "provider": "red_cross"}] * n_cand
    plans = {"current": {"label": "current", "sites": [0, 1], "coverage": {}},
             "relocate_pmedian": {"label": "moved", "sites": [2, 3], "coverage": {}}}
    (root / "response" / "plans.json").write_text(json.dumps({"candidates": cands,
                                                              "plans": plans}))
    pd.DataFrame({"id_loc": range(n_dem), "name": "p", "caza_code": "10", "caza": "Beirut",
                  "lon": 35.5, "lat": 33.9, "crashes": 1, "risk_weight": 1.0,
                  "severity_weight": rng.uniform(0.1, 1, n_dem)}).to_parquet(
        root / "response" / "demand.parquet", index=False)
    meta(root, "response")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    rng = np.random.default_rng(0)
    toy_risk(root, rng)
    toy_severity(root, rng)
    toy_analytics(root)
    toy_response(root, rng)
    s = ArtifactStore(root)
    app.dependency_overrides[store] = lambda: s
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_has_disclaimer(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert "not guarantees" in r.json()["disclaimer"]


def test_sources_lists_registry(client):
    keys = {s["key"] for s in client.get("/sources").json()}
    assert {"locr", "tariak", "osm_lebanon"} <= keys


def test_models_lists_versions(client):
    models = {m["name"]: m for m in client.get("/models").json()}
    assert set(models) == {"risk", "severity", "analytics", "response"}
    assert all(m["available"] and m["version"] == "test-1" for m in models.values())


def test_risk_map_and_single_forecast(client):
    r = client.get("/risk-map", params={"week": "2019-06-12"})
    assert r.status_code == 200
    body = r.json()
    assert body["week"] == "2019-06-10" and body["out_of_sample"] is True
    assert sorted(d["risk_rank"] for d in body["districts"]) == [1, 2]
    one = client.post("/predict/risk", json={"caza_code": "10", "week": "2019-06-12"}).json()
    assert one["interval80_low"] <= one["expected_reports"] <= one["interval80_high"] + 1
    assert 0 <= one["p_at_least_one"] <= 1


def test_risk_unknown_week_is_404(client):
    r = client.post("/predict/risk", json={"caza_code": "10", "week": "2024-01-01"})
    assert r.status_code == 404
    assert "available weeks" in r.json()["detail"]


def test_risk_rejects_unknown_caza(client):
    r = client.post("/predict/risk", json={"caza_code": "99", "week": "2019-06-12"})
    assert r.status_code == 422


def test_severity_prediction_and_validation(client):
    req = {"caza_code": "53", "crash_type": "truck_motorcycle", "hour": 4, "day_of_week": 5,
           "month": 8, "n_cars": 0, "n_bikes": 1, "n_trucks": 1}
    r = client.post("/predict/severity", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < body["p_fatal"] < 1
    assert body["band"] in {"low", "typical", "elevated", "high"}
    assert "crash type" in body["contributions"]
    bad = client.post("/predict/severity", json={**req, "hour": 25})
    assert bad.status_code == 422


def test_districts_geojson_has_no_nan(client):
    gj = client.get("/districts").json()
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 2
    assert gj["features"][1]["properties"]["fatal_share_eb"] is None
    assert client.get("/districts/99").status_code == 404


def test_explanations(client):
    assert "lag_1" in client.get("/explain/risk").json()["rate_ratio_per_sd"]
    assert "mean_abs_shap" in client.get("/explain/severity").json()


def test_dispatch_plans_detail_and_simulation(client):
    plans = client.get("/dispatch/plans").json()["plans"]
    assert [p["id"] for p in plans] == ["current", "relocate_pmedian"]
    detail = client.get("/dispatch/plans/current").json()
    assert detail["coverage"]["bases"] == 2 and len(detail["bases"]) == 2
    sim = client.post("/dispatch/simulate", json={"plan": "relocate_pmedian",
                                                  "calls_per_year": 200, "reps": 1})
    assert sim.status_code == 200, sim.text
    assert 0 <= sim.json()["mean"]["within_15_min"] <= 1
    too_many = client.post("/dispatch/simulate", json={"calls_per_year": 10**6})
    assert too_many.status_code == 422


def test_missing_artifacts_give_503(tmp_path):
    app.dependency_overrides[store] = lambda: ArtifactStore(tmp_path)
    try:
        r = TestClient(app).get("/risk-map")
        assert r.status_code == 503
        assert "export_models.py" in r.json()["detail"]
    finally:
        app.dependency_overrides.clear()
