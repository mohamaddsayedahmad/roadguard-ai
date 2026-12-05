from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_has_disclaimer():
    r = client.get("/health")
    assert r.status_code == 200
    assert "not guarantees" in r.json()["disclaimer"]


def test_sources_lists_registry():
    keys = {s["key"] for s in client.get("/sources").json()}
    assert {"locr", "tariak", "osm_lebanon"} <= keys


def test_planned_endpoints_return_501():
    assert client.post("/predict/risk").status_code == 501
    assert client.get("/risk-map").status_code == 501
