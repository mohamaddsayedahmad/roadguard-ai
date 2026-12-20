"""RoadGuard AI API. Run with ``uvicorn api.main:app --reload``.

Three separate problems, each with its own model and endpoints:
risk (Task A, weekly crash counts per district), severity (Task B, fatal vs injury-only
per crash) and emergency response (Task C, ambulance base plans and dispatch).
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes import analytics, models, response, risk, severity, system
from roadguard import __version__
from roadguard.serving.store import ArtifactMissingError

app = FastAPI(
    title="RoadGuard AI",
    version=__version__,
    description=(
        "Research decision-support API for road safety in Lebanon, built on LOCR crash "
        "reports 2016-2024 (2020 left out), OSM roads and ERA5-Land weather. Outputs are "
        "estimates at district level, not dispatch instructions."),
)


@app.exception_handler(ArtifactMissingError)
def artifact_missing(_: Request, exc: ArtifactMissingError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "artifact": exc.name})


for r in (system, models, risk, severity, analytics, response):
    app.include_router(r.router)
