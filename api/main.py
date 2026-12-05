"""RoadGuard AI API. Run with ``uvicorn api.main:app --reload``."""

from fastapi import FastAPI

from api.routes import planned, system
from roadguard import __version__

app = FastAPI(
    title="RoadGuard AI",
    version=__version__,
    description="Research decision-support API. Outputs are estimates, not dispatch instructions.",
)
app.include_router(system.router)
app.include_router(planned.router)
