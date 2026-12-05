"""Leakage and shape checks for the district-week panel, metrics and baselines.

The frames here are tiny hand-made inputs that exercise the code paths; they are
test fixtures, never data.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("sklearn")

from roadguard.evaluation.count_metrics import count_metrics, mean_poisson_deviance  # noqa: E402
from roadguard.features.district_week import (  # noqa: E402
    TARGET,
    add_history_features,
    weekly_counts,
)
from roadguard.models.risk.baselines import HistoricalMean, PoissonGLM  # noqa: E402


def _reports():
    times = pd.to_datetime(["2016-01-04 08:00", "2016-01-10 23:59", "2016-01-11 00:01",
                            "2016-01-20 12:00", "2016-01-20 13:00"])
    return pd.DataFrame({"caza_code": ["10", "10", "10", "22", "10"], "posted_at": times})


def test_weekly_counts_grid_and_week_boundaries():
    p = weekly_counts(_reports(), "2016-01-04", "2016-01-18")
    assert len(p) == 26 * 3
    beirut = p[p.caza_code == "10"].set_index("week")[TARGET]
    # Sunday 23:59 stays in the week of Monday 4 Jan; Monday 00:01 starts the next week.
    assert beirut.tolist() == [2, 1, 1]
    assert p[p.caza_code == "22"][TARGET].sum() == 1


def test_history_features_use_only_past_weeks():
    p = weekly_counts(_reports(), "2016-01-04", "2016-01-18")
    h = add_history_features(p).set_index(["caza_code", "week"])
    b = h.loc["10"]
    assert np.isnan(b["lag_1"].iloc[0])  # nothing before the first week
    assert b["lag_1"].tolist()[1:] == [2, 1]
    # National lag for week 3 is the total of week 2 only (Beirut 1 + Matn 0).
    assert b["national_lag_1"].iloc[2] == 1


def test_poisson_deviance_zero_for_perfect_prediction():
    y = np.array([0, 1, 3])
    assert mean_poisson_deviance(y, y + 1e-12) == pytest.approx(0, abs=1e-6)
    m = count_metrics(y, np.array([0.5, 1.0, 2.0]), np.array([0.3, 0.6, 0.9]))
    assert m["mae"] == pytest.approx((0.5 + 0 + 1) / 3)


def test_baselines_fit_and_predict():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"caza_code": rng.choice(["10", "22"], n), "x": rng.normal(size=n)})
    df[TARGET] = rng.poisson(np.exp(0.5 + 0.4 * df["x"]))
    hm = HistoricalMean().fit(df)
    mu, p = hm.predict(df)
    assert np.all((p > 0) & (p < 1))
    glm = PoissonGLM(["x"]).fit(df)
    mu, p = glm.predict(df)
    assert mu.shape == (n,)
    slope = glm.result_.params[1] / df["x"].std()
    assert slope == pytest.approx(0.4, abs=0.15)
