"""Task B serving: probability that a casualty crash is fatal, with an explanation.

The served model is the L2 logistic regression from ``pipelines/train_severity.py``
(training years from the window in configs/model.yaml; metadata.json says which). It is
linear in log-odds, so each input's contribution is exact: coefficient x standardised
value, measured against an average crash of the latest reporting regime in training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from roadguard.features.severity import (
    CATEGORICAL,
    CATEGORY_GROUPS,
    NUMERIC,
    REGIME_FEATURE,
    build_crashes,
)
from roadguard.ingestion.locr import CAZA_CODES
from roadguard.serving.store import ArtifactStore

# One LOCR category label per group, to rebuild a report-like row.
GROUP_TO_CATEGORY = {}
for _cat, _grp in CATEGORY_GROUPS.items():
    GROUP_TO_CATEGORY.setdefault(_grp, _cat)
CATEGORY_LABELS = {
    "vehicle_vehicle": "Vehicle with vehicle", "single_vehicle": "Vehicle with barrier",
    "pedestrian": "Pedestrian hit", "motorcycle": "Motorcycle (not truck)",
    "truck": "Truck involved", "truck_motorcycle": "Truck with motorcycle", "other": "Other",
}
FEATURE_GROUPS = {
    "post time of day": ["hour_sin", "hour_cos", "is_night"],
    "weekend": ["is_weekend"],
    "month": ["month_sin", "month_cos"],
    "vehicles involved": ["n_cars", "n_bikes", "n_trucks", "has_barrier", "has_pedestrian",
                          "type_not_detected"],
    "crash type": ["category_group"],
    "district": ["caza_code", "log_road_density", "major_road_share"],
    "road words in report": ["mentions_highway", "mentions_road"],
    "weather that day": ["log_precip_mm_day", "rain_day", "t2m_c_day"],
    "reporting outlet": ["source_acc"],
    "reporting period": [REGIME_FEATURE],
}


@dataclass
class CrashScenario:
    caza_code: str
    category_group: str
    hour: int
    day_of_week: int  # 0 = Monday
    month: int
    n_cars: int = 1
    n_bikes: int = 0
    n_trucks: int = 0
    pedestrian: bool = False
    barrier: bool = False
    on_highway: bool = False
    precip_mm: float = 0.0
    temperature_c: float = 20.0


class InvalidScenarioError(ValueError):
    pass


def _type_string(s: CrashScenario) -> str:
    parts = [f"{n}-{k}" for n, k in ((s.n_cars, "Cars"), (s.n_bikes, "Bikes"),
                                     (s.n_trucks, "Trucks")) if n > 0]
    if s.pedestrian:
        parts.append("Human")
    if s.barrier:
        parts.append("Barriers")
    return ", ".join(parts) if parts else "not detected"


def scenario_features(store: ArtifactStore, s: CrashScenario) -> pd.DataFrame:
    """Turn a scenario into the model's feature row, through the training feature code."""
    if s.caza_code not in CAZA_CODES:
        raise InvalidScenarioError(f"Unknown caza code {s.caza_code!r}.")
    if s.category_group not in GROUP_TO_CATEGORY:
        raise InvalidScenarioError(f"Unknown crash type {s.category_group!r}.")
    first = pd.Timestamp(year=2019, month=s.month, day=1)
    day = first + pd.Timedelta(days=(s.day_of_week - first.day_of_week) % 7)
    posted = day + pd.Timedelta(hours=s.hour)
    meta = store.metadata("severity")
    report = pd.DataFrame({
        "posted_at": [posted], "injurednb_acc": [1], "victimnb_acc": [0],
        "text_acc": ["scenario"], "caza_code": [s.caza_code], "caza": [CAZA_CODES[s.caza_code]],
        "type_acc": [_type_string(s)], "category_acc": [GROUP_TO_CATEGORY[s.category_group]],
        "mentions_highway": [s.on_highway],
        "mentions_road": [s.on_highway or meta["typical_mentions_road"]],
        "source_acc": [meta["typical_source"]],
    })
    weather = pd.DataFrame({"caza_code": [s.caza_code], "day": [day],
                            "precip_mm": [s.precip_mm], "t2m_c": [s.temperature_c]})
    row = build_crashes(report, store.severity_roads, weather, "2000-01-01", "2100-01-01")
    # Scenarios are scored in the latest reporting regime of the training data.
    row[REGIME_FEATURE] = float(meta.get("serving_regime", 0.0))
    return row[model_columns(store)]


def model_columns(store: ArtifactStore) -> list[str]:
    """Input columns of the served model (older exports have no reporting_regime)."""
    cols = store.metadata("severity").get("features")
    return list(cols) if cols else NUMERIC + CATEGORICAL


def contributions(model, x: pd.DataFrame) -> pd.Series:
    """Log-odds contribution of each feature group against the training average."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    z = pre.transform(x)
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    names = pre.get_feature_names_out()
    mean = np.asarray(model.train_design_mean_)
    contrib = (z[0] - mean) * clf.coef_[0]
    per_feature: dict[str, float] = {}
    for name, c in zip(names, contrib, strict=True):
        base = name.split("__", 1)[1]
        for f in CATEGORICAL:
            if base.startswith(f + "_") or base == f:
                base = f
        per_feature[base] = per_feature.get(base, 0.0) + float(c)
    groups = {g: sum(per_feature.get(f, 0.0) for f in fs) for g, fs in FEATURE_GROUPS.items()}
    return pd.Series(groups).sort_values(key=np.abs, ascending=False)


def predict(store: ArtifactStore, s: CrashScenario) -> dict:
    x = scenario_features(store, s)
    model = store.severity_model
    p = float(model.predict_proba(x)[0, 1])
    meta = store.metadata("severity")
    base = meta["base_rate"]
    ratio = p / base
    band = "high" if ratio >= 2 else "elevated" if ratio >= 1.25 else (
        "low" if ratio <= 0.6 else "typical")
    return {"p_fatal": p, "base_rate": base, "relative_to_average": ratio, "band": band,
            "contributions": contributions(model, x).round(4).to_dict()}
