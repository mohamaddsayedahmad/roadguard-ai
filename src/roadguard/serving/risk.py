"""Task A serving: expected crash reports per caza for one week, with intervals.

The exported model is the negative binomial GLM trained on the weeks before the window's
test period (metadata.json: ``train_end``), so every week from then on is an honest
out-of-sample forecast. Earlier weeks are in-sample, except excluded periods (2020 by
default), which the model never trained on either. Features for week W only use
information up to week W-1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from roadguard.ingestion.locr import CAZA_CODES
from roadguard.serving.store import ArtifactStore


class UnknownWeekError(ValueError):
    pass


def nb_interval(mu: np.ndarray, alpha: float, level: float = 0.8):
    n = 1.0 / max(alpha, 1e-8)
    p = n / (n + mu)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return nbinom.ppf(lo, n, p), nbinom.ppf(hi, n, p)


def weeks(store: ArtifactStore) -> list[pd.Timestamp]:
    return sorted(store.risk_panel["week"].unique())


def to_week(day) -> pd.Timestamp:
    """Monday of the ISO week that contains ``day``."""
    d = pd.Timestamp(day).normalize()
    return d - pd.Timedelta(days=d.day_of_week)


def forecast_week(store: ArtifactStore, week) -> pd.DataFrame:
    """One row per caza: expected reports, P(at least one), 80% interval, observed."""
    wk = to_week(week)
    panel = store.risk_panel
    rows = panel[panel["week"] == wk]
    if rows.empty:
        first, last = panel["week"].min().date(), panel["week"].max().date()
        raise UnknownWeekError(f"No data for the week of {wk.date()}; "
                               f"available weeks run from {first} to {last}.")
    model = store.risk_model
    mu, p_any = model.predict(rows)
    lo, hi = nb_interval(np.asarray(mu), model.alpha_)
    meta = store.metadata("risk")
    train_end = pd.Timestamp(meta["train_end"])
    excluded = any(pd.Timestamp(a) <= wk < pd.Timestamp(b)
                   for a, b in meta.get("excluded_periods", []))
    out = pd.DataFrame({
        "caza_code": rows["caza_code"].to_numpy(),
        "caza": rows["caza_code"].map(CAZA_CODES).to_numpy(),
        "week": wk,
        "expected_reports": np.asarray(mu),
        "p_at_least_one": np.asarray(p_any),
        "interval80_low": lo, "interval80_high": hi,
        "observed_reports": rows["count"].to_numpy(),
        "out_of_sample": wk >= train_end or excluded,
    })
    out["risk_rank"] = out["expected_reports"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("risk_rank").reset_index(drop=True)


def caza_history(store: ArtifactStore, caza_code: str) -> pd.DataFrame:
    panel = store.risk_panel
    rows = panel[panel["caza_code"] == caza_code]
    if rows.empty:
        raise KeyError(caza_code)
    mu, _ = store.risk_model.predict(rows)
    return pd.DataFrame({"week": rows["week"].to_numpy(), "observed": rows["count"].to_numpy(),
                         "expected": np.asarray(mu)})
