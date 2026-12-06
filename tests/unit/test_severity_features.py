"""Crash-level severity features (toy inputs that mimic LOCR fields, not data)."""

import pandas as pd

from roadguard.features.severity import build_crashes, parse_vehicle_types


def test_parse_vehicle_types():
    v = parse_vehicle_types("1-Bikes, 2-Cars")
    assert (v["n_bikes"], v["n_cars"], v["n_trucks"]) == (1.0, 2.0, 0.0)
    assert parse_vehicle_types("Barriers, 1-Cars")["has_barrier"] == 1.0
    assert parse_vehicle_types("Human")["has_pedestrian"] == 1.0
    assert parse_vehicle_types("not detected")["type_not_detected"] == 1.0


def test_build_crashes_population_and_label():
    reports = pd.DataFrame({
        "posted_at": pd.to_datetime(["2016-03-01 10:00", "2016-03-02 22:00",
                                     "2016-03-03 08:00", "2016-03-04 09:00",
                                     "2021-01-01 10:00"]),
        "injurednb_acc": [1, 0, 0, 2, 1],
        "victimnb_acc": [0, 1, 0, 0, 0],
        "text_acc": ["a", "b", "c", "a", "e"],  # 4th repeats the 1st text
        "caza_code": ["10"] * 5,
        "type_acc": ["1-Cars", "Human", "1-Cars", "1-Cars", "1-Cars"],
        "category_acc": ["Vehicle-Vehicle", "Vehicle-Pedestrian", "Other", "Other", "Other"],
        "mentions_highway": [False, True, False, False, False],
        "mentions_road": [True, True, False, False, False],
    })
    roads = pd.DataFrame({"caza_code": ["10"], "road_density_km_per_km2": [20.0],
                          "major_road_share": [0.3]})
    out = build_crashes(reports, roads, None, "2016-01-01", "2020-01-01")
    # No-casualty report, duplicate text and out-of-window report are dropped.
    assert out["text_acc"].tolist() == ["a", "b"]
    assert out["fatal"].tolist() == [0, 1]
    assert out.loc[1, "category_group"] == "pedestrian"
    assert out.loc[1, "is_night"] == 1.0
