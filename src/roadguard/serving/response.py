"""Task C serving: ambulance base plans, their coverage and the dispatch simulation.

Travel-time matrices come from ``pipelines/optimize_response.py`` (OSM 2026 roads, fixed
speeds by road class). Plans are sets of candidate sites; coverage and simulation use the
same severity-weighted crash demand as the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from roadguard.optimization.dispatch import DispatchParams, sample_calls, simulate
from roadguard.serving.store import ArtifactStore

MAX_CALLS = 50_000
MAX_REPS = 5


class UnknownPlanError(KeyError):
    pass


def plan_ids(store: ArtifactStore) -> list[str]:
    return list(store.response_plans["plans"])


def _sites(store: ArtifactStore, plan: str) -> np.ndarray:
    plans = store.response_plans["plans"]
    if plan not in plans:
        raise UnknownPlanError(f"Unknown plan {plan!r}; choose one of {list(plans)}.")
    return np.asarray(plans[plan]["sites"], dtype=int)


def plan_sites(store: ArtifactStore, plan: str) -> pd.DataFrame:
    sites = _sites(store, plan)
    cand = pd.DataFrame(store.response_plans["candidates"])
    out = cand.iloc[sites].copy()
    current = set(store.response_plans["plans"]["current"]["sites"])
    out["status"] = np.where(np.isin(sites, list(current)), "current", "new or moved")
    return out.reset_index(drop=True)


def nearest_minutes(store: ArtifactStore, plan: str, speed_factor: float = 1.0) -> np.ndarray:
    t = store.response_matrices["base_to_demand"]
    return t[_sites(store, plan)].min(axis=0) / speed_factor


def coverage(store: ArtifactStore, plan: str, speed_factor: float = 1.0,
             weight: str = "severity_weight") -> dict:
    d = store.response_demand
    best = nearest_minutes(store, plan, speed_factor)
    w = d[weight].to_numpy() / d[weight].sum()
    finite = np.where(np.isfinite(best), best, 240.0)
    return {"bases": int(len(_sites(store, plan))),
            "within_8_min": float(w[best <= 8].sum()),
            "within_15_min": float(w[best <= 15].sum()),
            "mean_minutes": float((w * finite).sum())}


def coverage_by_caza(store: ArtifactStore, plan: str, speed_factor: float = 1.0) -> pd.DataFrame:
    d = store.response_demand.copy()
    d["minutes"] = nearest_minutes(store, plan, speed_factor)
    d["w"] = d["severity_weight"]
    g = d.groupby(["caza_code", "caza"])
    out = pd.DataFrame({
        "within_15_min": g.apply(lambda x: (x["w"] * (x["minutes"] <= 15)).sum() / x["w"].sum(),
                                 include_groups=False),
        "mean_minutes": g.apply(lambda x: (x["w"] * x["minutes"].clip(upper=240)).sum()
                                / x["w"].sum(), include_groups=False),
        "expected_fatal_crashes": g["w"].sum(),
    })
    return out.reset_index()


def run_simulation(store: ArtifactStore, plan: str, calls_per_year: int,
                   units_per_base: int = 1, reps: int = 3, seed: int = 0,
                   speed_factor: float = 1.0) -> dict:
    if not 1 <= calls_per_year <= MAX_CALLS:
        raise ValueError(f"calls_per_year must be between 1 and {MAX_CALLS:,}.")
    if not 1 <= reps <= MAX_REPS:
        raise ValueError(f"reps must be between 1 and {MAX_REPS}.")
    m = store.response_matrices
    sites = _sites(store, plan)
    w = store.response_demand["severity_weight"].to_numpy() + 1e-12
    rng = np.random.default_rng(seed)
    params = DispatchParams(units_per_base=units_per_base)
    runs = []
    for _ in range(reps):
        t, where = sample_calls(calls_per_year, w, m["hour_profile"], 365, rng)
        out = simulate(t, where, m["base_to_demand"][sites] / speed_factor,
                       m["demand_to_hospital"] / speed_factor, m["nearest_hospital"],
                       m["hospital_to_candidate"][:, sites] / speed_factor, params)
        r = out["response_min"]
        runs.append({"median_min": np.median(r), "p90_min": np.percentile(r, 90),
                     "within_8_min": (r <= 8).mean(), "within_15_min": (r <= 15).mean(),
                     "queued_share": out["waited"].mean(),
                     "mean_utilisation": out["utilisation"].mean()})
    df = pd.DataFrame(runs)
    return {"plan": plan, "calls_per_year": calls_per_year, "units_per_base": units_per_base,
            "replications": reps, "speed_factor": speed_factor,
            "mean": df.mean().round(4).to_dict(), "min": df.min().round(4).to_dict(),
            "max": df.max().round(4).to_dict(),
            "assumptions": {**params.__dict__, "hospital": "nearest OSM hospital",
                            "unit_return": "to home base"}}
