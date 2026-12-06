"""Facility-location models for ambulance bases.

* ``mclp``: maximal covering location problem (Church and ReVelle 1974), solved exactly
  as a mixed-integer program with SciPy's HiGHS interface.
* ``p_median``: minimise demand-weighted travel time (Hakimi 1964), solved by greedy
  addition then vertex substitution (Teitz and Bart 1968); a heuristic, not a proof of
  optimality.
Both can keep a set of existing bases fixed and add new ones.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity


def mclp(cover: np.ndarray, weight: np.ndarray, p: int,
         fixed: np.ndarray | None = None, time_limit: float = 120.0) -> np.ndarray:
    """Indices of ``p`` candidate sites that maximise the covered weight.

    ``cover[j, i]`` is True when candidate j reaches demand i within the standard.
    """
    m, n = cover.shape
    a = csr_matrix(cover.T.astype(float))  # demand x candidates
    c = np.r_[np.zeros(m), -np.asarray(weight, float)]
    # y_i - sum_j a_ij x_j <= 0 ; sum_j x_j = p
    cons = [LinearConstraint(hstack([-a, identity(n)]), -np.inf, 0),
            LinearConstraint(np.r_[np.ones(m), np.zeros(n)][None, :], p, p)]
    lb = np.zeros(m + n)
    if fixed is not None and len(fixed):
        lb[np.asarray(fixed)] = 1
    res = milp(c, constraints=cons, integrality=np.r_[np.ones(m), np.zeros(n)],
               bounds=Bounds(lb, 1), options={"time_limit": time_limit, "disp": False})
    if res.x is None:
        raise RuntimeError(f"MCLP failed: {res.message}")
    return np.sort(np.flatnonzero(res.x[:m] > 0.5))


def p_median(cost: np.ndarray, weight: np.ndarray, p: int,
             fixed: np.ndarray | None = None, max_rounds: int = 20) -> np.ndarray:
    """Heuristic p-median: indices of ``p`` candidates minimising sum_i w_i min_j cost_ji."""
    w = np.asarray(weight, float)
    cost = np.where(np.isfinite(cost), cost, cost[np.isfinite(cost)].max() * 2)
    chosen = list(fixed) if fixed is not None else []
    best = cost[chosen].min(axis=0) if chosen else np.full(cost.shape[1], np.inf)

    def total(b):
        return float((w * np.where(np.isfinite(b), b, 1e6)).sum())

    while len(chosen) < p:  # greedy addition
        gains = [total(np.minimum(best, cost[j])) if j not in chosen else np.inf
                 for j in range(len(cost))]
        j = int(np.argmin(gains))
        chosen.append(j)
        best = np.minimum(best, cost[j])
    free = [k for k in range(len(chosen)) if fixed is None or chosen[k] not in set(fixed)]
    current = total(best)
    for _ in range(max_rounds):  # vertex substitution
        improved = False
        for k in free:
            others = [chosen[q] for q in range(len(chosen)) if q != k]
            base = cost[others].min(axis=0) if others else np.full(cost.shape[1], np.inf)
            trial = (w[None, :] * np.minimum(base[None, :], cost)).sum(axis=1)
            trial[others] = np.inf
            j = int(np.argmin(trial))
            if trial[j] < current - 1e-9:
                chosen[k], current, improved = j, float(trial[j]), True
        if not improved:
            break
    return np.sort(np.array(chosen))
