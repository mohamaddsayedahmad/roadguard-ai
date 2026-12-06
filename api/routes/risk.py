from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import store
from api.schemas.predictions import RiskForecast, RiskMap, RiskRequest
from roadguard.serving import risk
from roadguard.serving.store import ArtifactStore

router = APIRouter(tags=["risk (Task A)"])
Store = Annotated[ArtifactStore, Depends(store)]


def _forecast(s: ArtifactStore, week):
    try:
        return risk.forecast_week(s, week)
    except risk.UnknownWeekError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/risk-map", response_model=RiskMap,
            summary="Expected crash reports for every caza in one week")
def risk_map(s: Store, week: Annotated[str | None, Query(
        description="Any day of the week; defaults to the latest week")] = None) -> RiskMap:
    wk = week or str(max(risk.weeks(s)).date())
    f = _forecast(s, wk)
    return RiskMap(week=f["week"].iloc[0].date(), model_version=s.metadata("risk")["version"],
                   out_of_sample=bool(f["out_of_sample"].iloc[0]),
                   districts=[RiskForecast(**r) for r in f.to_dict(orient="records")])


@router.post("/predict/risk", response_model=RiskForecast,
             summary="Expected crash reports for one caza in one week")
def predict_risk(req: RiskRequest, s: Store) -> RiskForecast:
    f = _forecast(s, req.week)
    row = f[f["caza_code"] == req.caza_code]
    return RiskForecast(**row.iloc[0].to_dict())
