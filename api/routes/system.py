from fastapi import APIRouter

from api.schemas.common import Health, SourceOut
from roadguard import __version__
from roadguard.config import load_yaml
from roadguard.ingestion.registry import load_sources

router = APIRouter()


@router.get("/health", response_model=Health)
def health() -> Health:
    disclaimer = load_yaml("deployment")["api"]["disclaimer"].strip()
    return Health(status="ok", version=__version__, disclaimer=disclaimer)


@router.get("/sources", response_model=list[SourceOut])
def sources() -> list[SourceOut]:
    return [SourceOut(**s.model_dump(include=set(SourceOut.model_fields)))
            for s in load_sources().values()]
