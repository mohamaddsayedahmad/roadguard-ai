"""Endpoints from the blueprint that need trained models. They answer 501 until then."""

from fastapi import APIRouter, HTTPException

router = APIRouter()

PLANNED = {
    ("GET", "/roads"): "Phase 2: road segments from PostGIS",
    ("GET", "/risk-map"): "Phase 3: needs a validated risk model",
    ("POST", "/predict/risk"): "Phase 3: Task A risk forecasting",
    ("POST", "/predict/severity"): "Phase 3: Task B severity, if the data supports it",
    ("POST", "/explain"): "Phase 4: SHAP explanations",
    ("POST", "/dispatch/simulate"): "Phase 5: Task C dispatch simulation",
    ("GET", "/models"): "Phase 5: model registry",
}


def _make(detail: str):
    def handler():
        raise HTTPException(status_code=501, detail=f"Not implemented yet. {detail}")
    return handler


for (method, path), detail in PLANNED.items():
    router.add_api_route(path, _make(detail), methods=[method], include_in_schema=True,
                         summary=f"[planned] {detail}")
