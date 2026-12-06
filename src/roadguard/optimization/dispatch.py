"""Discrete-event simulation of ambulance dispatch for road-crash calls.

Each base holds ``units`` ambulances. A call goes to the unit that can reach the scene
first (a busy unit counts from the moment it is back at its base). A unit is busy for:
dispatch delay + drive to scene + time on scene + drive to the nearest hospital +
handover + drive back to its base.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DispatchParams:
    dispatch_delay_min: float = 2.0
    on_scene_min: float = 15.0
    handover_min: float = 15.0
    units_per_base: int = 1


def sample_calls(n: int, weight: np.ndarray, hour_profile: np.ndarray, days: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n`` calls: (minute of the period, demand index), sorted by time."""
    where = rng.choice(len(weight), size=n, p=weight / weight.sum())
    day = rng.integers(0, days, size=n)
    hour = rng.choice(24, size=n, p=hour_profile / hour_profile.sum())
    t = day * 1440 + hour * 60 + rng.uniform(0, 60, size=n)
    order = np.argsort(t)
    return t[order], where[order]


def simulate(t: np.ndarray, where: np.ndarray, base_to_demand: np.ndarray,
             demand_to_hospital: np.ndarray, nearest_hospital: np.ndarray,
             hospital_to_base: np.ndarray, params: DispatchParams) -> dict:
    """Response time (call to arrival, minutes) of every call, and unit utilisation."""
    nb = base_to_demand.shape[0]
    unit_base = np.repeat(np.arange(nb), params.units_per_base)
    free_at = np.zeros(len(unit_base))
    busy = np.zeros(len(unit_base))
    resp = np.empty(len(t))
    waited = np.zeros(len(t), dtype=bool)
    for k, (tc, i) in enumerate(zip(t, where, strict=True)):
        drive = base_to_demand[unit_base, i]
        start = np.maximum(free_at, tc)
        arrive = start + params.dispatch_delay_min + drive
        u = int(np.argmin(arrive))
        resp[k] = arrive[u] - tc
        waited[k] = free_at[u] > tc
        h = nearest_hospital[i]
        end = (arrive[u] + params.on_scene_min + demand_to_hospital[i] + params.handover_min
               + hospital_to_base[h, unit_base[u]])
        busy[u] += end - start[u]
        free_at[u] = end
    span = max(t.max() - t.min(), 1.0)
    return {"response_min": resp, "waited": waited, "utilisation": busy / span}
