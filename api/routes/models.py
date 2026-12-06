from typing import Annotated

from fastapi import APIRouter, Depends

from api.deps import store
from api.schemas.predictions import ModelInfo
from roadguard.serving.store import MODELS, ArtifactStore

router = APIRouter(tags=["models"])
Store = Annotated[ArtifactStore, Depends(store)]


@router.get("/models", response_model=list[ModelInfo], summary="Exported models and versions")
def models(s: Store) -> list[ModelInfo]:
    out = []
    for name, ok in s.available().items():
        meta = s.metadata(name) if ok else {}
        meta.pop("name", None)
        out.append(ModelInfo(name=name, available=ok, **meta))
    assert {m.name for m in out} == set(MODELS)
    return out
