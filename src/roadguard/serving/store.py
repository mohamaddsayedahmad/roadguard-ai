"""Artifact store: where exported models live, their metadata and lazy loading."""

from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT

MODELS = ("risk", "severity", "analytics", "response")
# Dashboard map layers: optional, derived from the models above plus raw data.
LAYERS = "layers"
HINTS = {"response": "python pipelines/optimize_response.py",
         LAYERS: "python pipelines/export_dashboard_layers.py"}


class ArtifactMissingError(RuntimeError):
    """An artifact has not been exported on this machine yet."""

    def __init__(self, name: str, path: Path):
        hint = HINTS.get(name, "python pipelines/export_models.py")
        super().__init__(f"Model artifact '{name}' not found at {path}. Run: {hint}")
        self.name = name


def models_dir() -> Path:
    return Path(os.environ.get("ROADGUARD_MODELS_DIR", REPO_ROOT / "models"))


class ArtifactStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else models_dir()

    def path(self, name: str) -> Path:
        return self.root / name

    def _need(self, name: str, file: str) -> Path:
        p = self.path(name) / file
        if not p.exists():
            raise ArtifactMissingError(name, p)
        return p

    def metadata(self, name: str) -> dict:
        return json.loads(self._need(name, "metadata.json").read_text(encoding="utf-8"))

    def available(self) -> dict[str, bool]:
        return {m: (self.path(m) / "metadata.json").exists() for m in MODELS}

    def has_layers(self) -> bool:
        return (self.path(LAYERS) / "metadata.json").exists()

    # Risk (Task A)
    @cached_property
    def risk_model(self):
        return joblib.load(self._need("risk", "model.joblib"))

    @cached_property
    def risk_panel(self) -> pd.DataFrame:
        return pd.read_parquet(self._need("risk", "panel.parquet"))

    # Severity (Task B)
    @cached_property
    def severity_model(self):
        return joblib.load(self._need("severity", "model.joblib"))

    @cached_property
    def severity_roads(self) -> pd.DataFrame:
        return pd.read_csv(self._need("severity", "caza_roads.csv"), dtype={"caza_code": str})

    # Analytics
    @cached_property
    def districts_geojson(self) -> dict:
        return json.loads(self._need("analytics", "districts.geojson").read_text(
            encoding="utf-8"))

    @cached_property
    def district_table(self) -> pd.DataFrame:
        return pd.read_csv(self._need("analytics", "districts.csv"), dtype={"caza_code": str})

    @cached_property
    def analytics_report(self) -> dict:
        return json.loads(self._need("analytics", "report.json").read_text(encoding="utf-8"))

    # Response (Task C)
    @cached_property
    def response_matrices(self) -> dict[str, np.ndarray]:
        with np.load(self._need("response", "matrices.npz")) as z:
            return {k: z[k] for k in z.files}

    @cached_property
    def response_plans(self) -> dict:
        return json.loads(self._need("response", "plans.json").read_text(encoding="utf-8"))

    @cached_property
    def response_demand(self) -> pd.DataFrame:
        return pd.read_parquet(self._need("response", "demand.parquet"))

    # Dashboard layers (pipelines/export_dashboard_layers.py)
    @cached_property
    def places(self) -> pd.DataFrame:
        """LOCR crash reports per gazetteer place and year, 2016-2019."""
        return pd.read_parquet(self._need(LAYERS, "places.parquet"))

    @cached_property
    def severity_explained(self) -> pd.DataFrame:
        """Test-period crashes with P(fatal) and per-factor log-odds contributions."""
        path = self.path(LAYERS) / "severity_test.parquet"
        if not path.exists():  # layers exported before the window became configurable
            path = self._need(LAYERS, "severity_2019.parquet")
        return pd.read_parquet(path)

    @cached_property
    def dispatch_routes(self) -> list[dict]:
        """Base-to-scene and scene-to-hospital routes on the road graph, per caza."""
        return json.loads(self._need(LAYERS, "routes.json").read_text(
            encoding="utf-8"))["scenarios"]


_STORE: ArtifactStore | None = None


def get_store() -> ArtifactStore:
    global _STORE
    if _STORE is None or _STORE.root != models_dir():
        _STORE = ArtifactStore()
    return _STORE
