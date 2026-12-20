"""Export the trained risk, severity and analytics artifacts for the API and dashboard.

    python pipelines/export_models.py                  # default window (configs/model.yaml)
    python pipelines/export_models.py --window classic # the old 2016-2019 models

Writes models/{risk,severity,analytics}/ with a metadata.json each (version, training
window, test metrics, data fingerprints). The response artifacts come from
``pipelines/optimize_response.py``. Nothing under models/ is committed: every artifact is
rebuilt from the raw data with these scripts. Run build_district_week.py,
train_risk_baselines.py and train_severity.py with the same window first.

* risk: negative binomial GLM on the caza-week panel, trained on everything before the
  window's test period (default: 2016-2019 and 2021 to mid-July 2023, 2020 left out), so
  the test period is an honest out-of-sample stretch in the app.
* severity: the L2 logistic regression (C chosen on the validation period), same years.
* analytics: simplified district polygons, the district table and the analytics report
  (still 2016-2019; see analytics_districts.py).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT, data_config
from roadguard.features.district_week import TARGET, feature_columns
from roadguard.features.severity import CATEGORICAL, numeric_features
from roadguard.geospatial.districts import load_districts
from roadguard.ingestion.download import latest_download
from roadguard.models.risk.baselines import NegativeBinomialGLM
from roadguard.periods import WEEK, Window, load_window
from roadguard.serving.store import models_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_risk_baselines  # noqa: E402
import train_severity  # noqa: E402

REPORTS = REPO_ROOT / "reports"


def version() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, cwd=REPO_ROOT).stdout.strip() or "nogit"
    return f"{datetime.now(UTC):%Y%m%d}-{sha}"


def fingerprints(*sources: str) -> dict:
    return {s: latest_download(s)["sha256"][:16] for s in sources}


def write_meta(name: str, meta: dict) -> None:
    meta = {"name": name, "version": version(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"), **meta}
    (models_dir() / name / "metadata.json").write_text(json.dumps(meta, indent=2),
                                                         encoding="utf-8")


def window_meta(window: Window) -> dict:
    s = window.summary()
    return {"window": s, "test_period": s["test"], "test_label": s["test_label"],
            "excluded_periods": s["exclude"]}


def export_risk(proc: Path, window: Window) -> None:
    out = models_dir() / "risk"
    out.mkdir(parents=True, exist_ok=True)
    feats = feature_columns(window.has_regime)
    panel = train_risk_baselines.load_panel(window)
    panel = panel[(panel["week"] >= window.start) & (panel["week"] < window.end)]
    train = panel[window.masks(panel["week"], WEEK)["trainval"]]
    model = NegativeBinomialGLM(feats).fit(train, window.weights(train["week"]))
    joblib.dump(model, out / "model.joblib")
    panel[["caza_code", "week", TARGET, *feats]].to_parquet(out / "panel.parquet", index=False)
    stem = train_risk_baselines.out_name("risk_baselines_district_week", window)
    rep = json.loads((REPORTS / "experiments" / f"{stem}.json").read_text(encoding="utf-8"))
    if rep.get("window", {}).get("name", "classic") != window.name:
        raise SystemExit(f"{stem}.json is from another window; run "
                         f"train_risk_baselines.py --window {window.name} first")
    test = rep["test"]["negative_binomial"]
    write_meta("risk", {
        "description": "Expected LOCR crash reports per caza per week (negative binomial GLM)",
        "task": "A: risk (counts)", "unit": "caza x ISO week (Monday start)",
        "features": feats, "train_start": str(train["week"].min().date()),
        "train_end": f"{window.test[0]:%Y-%m-%d}", **window_meta(window),
        "n_train": int(len(train)), "weeks_available": [str(panel["week"].min().date()),
                                                        str(panel["week"].max().date())],
        "alpha": model.alpha_, "test": test,
        "test_historical_mean": rep["test"]["historical_mean"],
        # Older dashboards read these names.
        "test_2019": test, "test_2019_historical_mean": rep["test"]["historical_mean"],
        "report": f"reports/experiments/{stem}.md",
        "data": fingerprints("locr", "osm_lebanon_2016")})


def export_severity(proc: Path, window: Window) -> None:
    out = models_dir() / "severity"
    out.mkdir(parents=True, exist_ok=True)
    stem = train_severity.out_name("severity_fatal_vs_injury", window)
    rep = json.loads((REPORTS / "experiments" / f"{stem}.json").read_text(encoding="utf-8"))
    if rep.get("window", {}).get("name", "classic") != window.name:
        raise SystemExit(f"{stem}.json is from another window; run "
                         f"train_severity.py --window {window.name} first")
    c = float(rep["chosen"]["logistic"].split("=")[1])
    numeric = numeric_features(window.has_regime)
    df = train_severity.load(window)
    train = df[window.masks(df["posted_at"])["trainval"]]
    train_severity.check_features(train, numeric)
    cols = numeric + CATEGORICAL
    model = train_severity.logistic(c, numeric).fit(
        train[cols], train["fatal"], clf__sample_weight=window.weights(train["posted_at"]))
    # Contributions are measured against an average crash of the current reporting regime.
    current = train[train["reporting_regime"] == train["reporting_regime"].max()]
    z = model.named_steps["pre"].transform(current[cols])
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    model.train_design_mean_ = z.mean(axis=0)
    joblib.dump(model, out / "model.joblib")
    shutil.copy(proc / "caza_roads_2016.csv", out / "caza_roads.csv")
    test = {k: v for k, v in rep["test"]["logistic"].items() if k != "reliability"}
    base = {k: v for k, v in rep["test"]["base_rate"].items() if k != "reliability"}
    write_meta("severity", {
        "description": "Probability that a casualty crash is fatal (L2 logistic regression)",
        "task": "B: severity (fatal vs injury-only)", "unit": "one casualty crash",
        "features": cols, "C": c, **window_meta(window),
        "train_window": [f"{window.start:%Y-%m-%d}", f"{window.test[0]:%Y-%m-%d}"],
        "n_train": int(len(train)),
        # What-if scenarios are scored in the current (latest) reporting regime, so the
        # "average" they are compared with is that regime's fatal share.
        "serving_regime": float(train["reporting_regime"].max()),
        "base_rate": float(current["fatal"].mean()),
        "typical_source": str(current["source_acc"].mode().iloc[0]),
        "typical_mentions_road": bool(current["mentions_road"].mean() >= 0.5),
        "test": test, "test_base_rate": base,
        "reliability": rep["test"]["logistic"]["reliability"],
        # Older dashboards read these names.
        "test_2019": test, "test_2019_base_rate": base,
        "reliability_2019": rep["test"]["logistic"]["reliability"],
        "report": f"reports/experiments/{stem}.md",
        "data": fingerprints("locr", "era5_land", "osm_lebanon_2016")})


def export_analytics(proc: Path) -> None:
    out = models_dir() / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))
    districts["geometry"] = districts.geometry.simplify(0.002, preserve_topology=True)
    districts[["caza_code", "caza", "area_km2", "geometry"]].to_file(
        out / "districts.geojson", driver="GeoJSON")
    table = pd.read_csv(proc / "caza_analytics.csv", dtype={"caza_code": str})
    net = pd.read_csv(proc / "caza_road_network_2016.csv", dtype={"caza_code": str})
    extra = [c for c in net.columns if c not in table.columns]
    table.merge(net[["caza_code", *extra]], on="caza_code").to_csv(out / "districts.csv",
                                                                 index=False)
    shutil.copy(REPORTS / "research" / "analytics_districts.json", out / "report.json")
    write_meta("analytics", {
        "description": "District rates, Gi* hot spots, road network and model explanations",
        "window": ["2016-01-01", "2020-01-01"], "boundaries": "geoBoundaries LBN ADM2",
        "report": "reports/research/analytics_districts.md",
        "data": fingerprints("locr", "osm_lebanon_2016", "geoboundaries_lbn_adm2")})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", help="window name from configs/model.yaml (default: its default)")
    window = load_window(ap.parse_args(argv).window)
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    export_risk(proc, window)
    export_severity(proc, window)
    export_analytics(proc)
    for name in ("risk", "severity", "analytics"):
        meta = json.loads((models_dir() / name / "metadata.json").read_text(encoding="utf-8"))
        print(name, meta["version"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
