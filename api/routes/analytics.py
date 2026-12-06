from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from api.deps import store
from roadguard.serving.store import ArtifactStore

router = APIRouter(tags=["analytics"])
Store = Annotated[ArtifactStore, Depends(store)]


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}


@router.get("/districts", summary="District polygons (GeoJSON) with rates and hot spots")
def districts(s: Store) -> dict:
    table = s.district_table.set_index("caza_code")
    gj = s.districts_geojson
    features = []
    for f in gj["features"]:
        code = f["properties"]["caza_code"]
        props = {**f["properties"], **_clean(table.loc[code].to_dict())}
        features.append({**f, "properties": props})
    return {"type": "FeatureCollection", "features": features}


@router.get("/districts/{caza_code}", summary="One district: rates, hot spots, road network")
def district(caza_code: str, s: Store) -> dict:
    table = s.district_table.set_index("caza_code")
    if caza_code not in table.index:
        raise HTTPException(404, f"Unknown caza code {caza_code!r}.")
    return {"caza_code": caza_code, **_clean(table.loc[caza_code].to_dict())}


@router.get("/explain/risk", summary="Task A drivers: rate ratio per standard deviation")
def explain_risk(s: Store) -> dict:
    return {"model": "negative binomial GLM, caza-week, 2016-2019",
            "rate_ratio_per_sd": s.analytics_report["risk_model_irr"]}


@router.get("/explain/severity", summary="Task B drivers: SHAP summary on 2019 crashes")
def explain_severity(s: Store) -> dict:
    return {"model": "gradient boosting, permutation SHAP on 2019 crashes",
            **s.analytics_report["severity_shap"]}
