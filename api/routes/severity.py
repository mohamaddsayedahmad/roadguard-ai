from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from api.deps import store
from api.schemas.predictions import SeverityPrediction, SeverityRequest
from roadguard.serving import severity
from roadguard.serving.store import ArtifactStore

router = APIRouter(tags=["severity (Task B)"])
Store = Annotated[ArtifactStore, Depends(store)]


@router.post("/predict/severity", response_model=SeverityPrediction,
             summary="Probability that a casualty crash is fatal, with its drivers")
def predict_severity(req: SeverityRequest, s: Store) -> SeverityPrediction:
    data = req.model_dump()
    data["category_group"] = data.pop("crash_type")
    try:
        out = severity.predict(s, severity.CrashScenario(**data))
    except severity.InvalidScenarioError as e:
        raise HTTPException(422, str(e)) from e
    return SeverityPrediction(**out, model_version=s.metadata("severity")["version"])
