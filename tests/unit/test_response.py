"""Location models, dispatch simulation and station parsing (toy inputs, not data)."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from roadguard.optimization.dispatch import DispatchParams, simulate  # noqa: E402
from roadguard.optimization.location import mclp, p_median  # noqa: E402


def line_costs():
    # Candidates and demand on a line at positions 0..9; cost = distance.
    pos = np.arange(10.0)
    return np.abs(pos[:, None] - pos[None, :])


def test_p_median_picks_the_middle_and_respects_fixed():
    c = line_costs()
    w = np.ones(10)
    assert p_median(c, w, 1).tolist() in ([4], [5])
    two = p_median(c, w, 2, fixed=np.array([0]))
    assert 0 in two and len(two) == 2


def test_mclp_maximises_covered_weight():
    c = line_costs()
    w = np.array([5, 5, 5, 0, 0, 0, 0, 0, 1, 1.0])
    sites = mclp(c <= 1, w, 1)
    assert sites.tolist() == [1]
    sites = mclp(c <= 1, w, 2, fixed=np.array([9]))
    assert sites.tolist() == [1, 9]


def test_simulation_queues_when_the_only_unit_is_busy():
    t = np.array([0.0, 1.0])
    where = np.array([0, 0])
    out = simulate(t, where, base_to_demand=np.array([[5.0]]),
                   demand_to_hospital=np.array([10.0]), nearest_hospital=np.array([0]),
                   hospital_to_base=np.array([[10.0]]),
                   params=DispatchParams(dispatch_delay_min=2, on_scene_min=15,
                                         handover_min=15))
    # First call: 2 + 5 = 7 min. The unit is back at 7 + 15 + 10 + 15 + 10 = 57.
    assert out["response_min"][0] == pytest.approx(7.0)
    assert out["response_min"][1] == pytest.approx(57 + 7 - 1)
    assert out["waited"].tolist() == [False, True]


def test_parse_overpass_classifies_providers(tmp_path):
    from roadguard.ingestion.ems import parse_overpass

    els = [
        {"type": "node", "id": 1, "lat": 33.9, "lon": 35.5,
         "tags": {"emergency": "ambulance_station", "name": "الصليب الأحمر اللبناني"}},
        {"type": "node", "id": 2, "lat": 33.8, "lon": 35.6,
         "tags": {"amenity": "fire_station", "name": "الدفاع المدني"}},
        {"type": "way", "id": 3, "center": {"lat": 34.0, "lon": 35.7},
         "tags": {"amenity": "hospital", "name": "H"}},
        {"type": "node", "id": 4, "lat": 34.1, "lon": 35.8,
         "tags": {"name": "Lebanese Red Cross Club"}},
    ]
    p = tmp_path / "o.json"
    p.write_text(json.dumps({"elements": els}), encoding="utf-8")
    bases, hospitals = parse_overpass(p)
    assert bases["provider"].tolist() == ["red_cross", "civil_defence"]
    assert hospitals["osm_id"].tolist() == [3]
