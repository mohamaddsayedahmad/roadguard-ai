"""Export the trained risk, severity and analytics artifacts for the API and dashboard.

    python pipelines/export_models.py

Writes models/{risk,severity,analytics}/ with a metadata.json each (version, training
window, test metrics, data fingerprints). The response artifacts come from
``pipelines/optimize_response.py``. Nothing under models/ is committed: every artifact is
rebuilt from the raw data with these scripts.

* risk: negative binomial GLM on the caza-week panel, trained on weeks before 2019 so
  that 2019 is an honest out-of-sample year in the app.
* severity: the L2 logistic regression (C chosen on 2018) trained on 2016-2018.
* analytics: simplified district polygons, the district table and the analytics report.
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
from roadguard.features.severity import CATEGORICAL, NUMERIC
from roadguard.geospatial.districts import load_districts
from roadguard.ingestion.download import latest_download
from roadguard.models.risk.baselines import NegativeBinomialGLM
from roadguard.serving.store import models_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_severity  # noqa: E402

TEST_START = "2019-01-01"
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


def export_risk(proc: Path) -> None:
    out = models_dir() / "risk"
    out.mkdir(parents=True, exist_ok=True)
    feats = feature_columns()
    panel = pd.read_parquet(proc / "district_week.parquet")
    model = NegativeBinomialGLM(feats).fit(panel[panel["week"] < TEST_START])
    joblib.dump(model, out / "model.joblib")
    panel[["caza_code", "week", TARGET, *feats]].to_parquet(out / "panel.parquet", index=False)
    rep = json.loads((REPORTS / "experiments" / "risk_baselines_district_week.json")
                     .read_text(encoding="utf-8"))
    write_meta("risk", {
        "description": "Expected LOCR crash reports per caza per week (negative binomial GLM)",
        "task": "A: risk (counts)", "unit": "caza x ISO week (Monday start)",
        "features": feats, "train_start": str(panel["week"].min().date()),
        "train_end": TEST_START, "weeks_available": [str(panel["week"].min().date()),
                                                     str(panel["week"].max().date())],
        "alpha": model.alpha_, "test_2019": rep["test"]["negative_binomial"],
        "test_2019_historical_mean": rep["test"]["historical_mean"],
        "report": "reports/experiments/risk_baselines_district_week.md",
        "data": fingerprints("locr", "osm_lebanon_2016")})


def export_severity(proc: Path) -> None:
    out = models_dir() / "severity"
    out.mkdir(parents=True, exist_ok=True)
    rep = json.loads((REPORTS / "experiments" / "severity_fatal_vs_injury.json")
                     .read_text(encoding="utf-8"))
    c = float(rep["chosen"]["logistic"].split("=")[1])
    df = train_severity.load()
    train = df[df["posted_at"] < TEST_START]
    model = train_severity.logistic(c).fit(train[NUMERIC + CATEGORICAL], train["fatal"])
    z = model.named_steps["pre"].transform(train[NUMERIC + CATEGORICAL])
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    model.train_design_mean_ = z.mean(axis=0)
    joblib.dump(model, out / "model.joblib")
    shutil.copy(proc / "caza_roads_2016.csv", out / "caza_roads.csv")
    write_meta("severity", {
        "description": "Probability that a casualty crash is fatal (L2 logistic regression)",
        "task": "B: severity (fatal vs injury-only)", "unit": "one casualty crash",
        "features": NUMERIC + CATEGORICAL, "C": c,
        "train_window": ["2016-01-01", TEST_START], "n_train": int(len(train)),
        "base_rate": float(train["fatal"].mean()),
        "typical_source": str(train["source_acc"].mode().iloc[0]),
        "typical_mentions_road": bool(train["mentions_road"].mean() >= 0.5),
        "test_2019": {k: v for k, v in rep["test"]["logistic"].items()
                      if k not in ("reliability",)},
        "test_2019_base_rate": {k: v for k, v in rep["test"]["base_rate"].items()
                                if k not in ("reliability",)},
        "reliability_2019": rep["test"]["logistic"]["reliability"],
        "report": "reports/experiments/severity_fatal_vs_injury.md",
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
    argparse.ArgumentParser().parse_args(argv)
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    export_risk(proc)
    export_severity(proc)
    export_analytics(proc)
    for name in ("risk", "severity", "analytics"):
        meta = json.loads((models_dir() / name / "metadata.json").read_text(encoding="utf-8"))
        print(name, meta["version"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
