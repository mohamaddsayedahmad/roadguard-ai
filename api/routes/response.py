from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import store
from api.schemas.predictions import PlanId, SimulationRequest, SimulationResult
from roadguard.serving import response
from roadguard.serving.store import ArtifactStore

router = APIRouter(tags=["emergency response (Task C)"])
Store = Annotated[ArtifactStore, Depends(store)]


@router.get("/dispatch/plans", summary="Ambulance base plans and their coverage")
def plans(s: Store) -> dict:
    p = s.response_plans["plans"]
    return {"model_version": s.metadata("response")["version"],
            "plans": [{"id": k, "label": v["label"], "bases": len(v["sites"]),
                       "coverage": v["coverage"]} for k, v in p.items()]}


@router.get("/dispatch/plans/{plan_id}", summary="Bases of a plan and coverage by caza")
def plan_detail(plan_id: PlanId, s: Store,
                speed_factor: Annotated[float, Query(gt=0.2, le=1.5)] = 1.0) -> dict:
    try:
        sites = response.plan_sites(s, plan_id)
    except response.UnknownPlanError as e:
        raise HTTPException(404, str(e)) from e
    return {"plan": plan_id, "speed_factor": speed_factor,
            "coverage": response.coverage(s, plan_id, speed_factor),
            "bases": sites.to_dict(orient="records"),
            "by_caza": response.coverage_by_caza(s, plan_id, speed_factor)
            .round(4).to_dict(orient="records")}


@router.post("/dispatch/simulate", response_model=SimulationResult,
             summary="Simulate one year of crash calls for a base plan")
def simulate(req: SimulationRequest, s: Store) -> SimulationResult:
    try:
        out = response.run_simulation(s, req.plan, req.calls_per_year, req.units_per_base,
                                      req.reps, req.seed, req.speed_factor)
    except response.UnknownPlanError as e:
        raise HTTPException(404, str(e)) from e
    return SimulationResult(**out, model_version=s.metadata("response")["version"])
