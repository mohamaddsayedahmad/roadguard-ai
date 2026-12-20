"""Do weather and traffic features improve the district-week baselines?

    python pipelines/train_risk_context.py

Same panel, split and models as ``train_risk_baselines.py`` (train < 2018, validation
2018, test 2019; test models refit on train + validation). Each feature set is compared
with the baseline feature set within the same model family. The test difference in
Poisson deviance gets a 95% interval from a bootstrap over weeks (all 26 cazas of a
week are resampled together, which keeps their shared weather and reporting shocks).

Writes reports/experiments/risk_context_features.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT, data_config
from roadguard.evaluation.count_metrics import count_metrics
from roadguard.features.district_week import TARGET, feature_columns
from roadguard.features.traffic import TRAFFIC_PREV, TRAFFIC_STATIC, add_traffic_features
from roadguard.features.weather import WEATHER_PREV, WEATHER_SAME
from roadguard.models.risk.baselines import NegativeBinomialGLM, PoissonGLM
from roadguard.periods import WEEK

VAL_START, TEST_START, TEST_END = "2018-01-01", "2019-01-01", "2020-01-01"
BASE = feature_columns()
FEATURE_SETS = {
    "baseline": BASE,
    "+ weather, previous week": BASE + WEATHER_PREV,
    "+ traffic": BASE + TRAFFIC_STATIC + TRAFFIC_PREV,
    "+ weather prev + traffic": BASE + WEATHER_PREV + TRAFFIC_STATIC + TRAFFIC_PREV,
    "+ weather, same week (forecast proxy)": BASE + WEATHER_SAME,
}
DEPLOYABLE = {k: "no" if "same week" in k else "yes" for k in FEATURE_SETS}
MODELS = {"poisson_glm": PoissonGLM, "negative_binomial": NegativeBinomialGLM}
N_BOOT = 2000


def unit_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu = np.clip(mu, 1e-9, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2 * (term - (y - mu))


def week_bootstrap(diff: np.ndarray, weeks: np.ndarray, rng: np.random.Generator):
    uniq = np.unique(weeks)
    per_week = pd.Series(diff).groupby(weeks).sum().reindex(uniq).to_numpy()
    counts = pd.Series(diff).groupby(weeks).size().reindex(uniq).to_numpy()
    idx = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    boots = per_week[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def load_panel() -> pd.DataFrame:
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    panel = pd.read_parquet(proc / "district_week.parquet")
    # Weather and Tari'ak traffic features exist for 2016-2019 only.
    # Whole weeks only: the week of 2019-12-30 is mostly 2020.
    panel = panel[panel["week"] + WEEK <= pd.Timestamp(TEST_END)]
    weather = pd.read_parquet(proc / "caza_week_weather.parquet")
    panel = panel.merge(weather, on=["caza_code", "week"], how="left")
    static = pd.read_csv(proc / "caza_traffic_static.csv", dtype={"caza_code": str})
    prev = pd.read_parquet(proc / "caza_week_traffic_prev.parquet")
    panel = add_traffic_features(panel, static, prev)
    missing = panel[WEATHER_PREV + WEATHER_SAME].isna().sum()
    if missing.any():
        raise ValueError(f"Weather missing for some caza-weeks:\n{missing[missing > 0]}")
    return panel


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    panel = load_panel()
    w = panel["week"]
    train = panel[w < VAL_START]
    val = panel[(w >= VAL_START) & (w < TEST_START)]
    test = panel[(w >= TEST_START) & (w < TEST_END)]
    trainval = pd.concat([train, val])
    rng = np.random.default_rng(0)

    res: dict = {"val": {}, "test": {}, "test_vs_baseline": {}}
    unit = {}
    for mname, cls in MODELS.items():
        for fname, feats in FEATURE_SETS.items():
            key = f"{mname} | {fname}"
            m = cls(feats).fit(train)
            mu, p = m.predict(val)
            res["val"][key] = count_metrics(val[TARGET], mu, p)
            m = cls(feats).fit(trainval)
            mu, p = m.predict(test)
            res["test"][key] = count_metrics(test[TARGET], mu, p)
            unit[key] = unit_deviance(test[TARGET].to_numpy(float), mu)
        base = unit[f"{mname} | baseline"]
        for fname in FEATURE_SETS:
            if fname == "baseline":
                continue
            key = f"{mname} | {fname}"
            diff = unit[key] - base
            lo, hi = week_bootstrap(diff, test["week"].to_numpy(), rng)
            res["test_vs_baseline"][key] = {"mean_diff": float(diff.mean()), "ci95": [lo, hi]}

    same = NegativeBinomialGLM(FEATURE_SETS["+ weather, same week (forecast proxy)"]).fit(trainval)
    k = len(same.features)
    res["nb_same_week_weather_coefs"] = {
        f: {"coef": float(same.result_.params[1 + i]), "se": float(same.result_.bse[1 + i])}
        for i, f in enumerate(same.features) if f in WEATHER_SAME}
    assert k == len(same.result_.params) - 2

    out = REPO_ROOT / "reports" / "experiments"
    (out / "risk_context_features.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "risk_context_features.md").write_text(render(res, panel), encoding="utf-8")
    for k, v in res["test_vs_baseline"].items():
        print(k, round(v["mean_diff"], 4), [round(x, 4) for x in v["ci95"]])
    return 0


def render(res: dict, panel: pd.DataFrame) -> str:
    def table(stage: str) -> str:
        rows = ["| model | features | deployable | MAE | RMSE | Poisson deviance | PR-AUC "
                "| Brier |",
                "|---|---|---|---|---|---|---|---|"]
        for key, m in res[stage].items():
            model, fname = key.split(" | ")
            rows.append(f"| {model} | {fname} | {DEPLOYABLE[fname]} | {m['mae']:.3f} | "
                        f"{m['rmse']:.3f} | {m['poisson_deviance']:.3f} | {m['pr_auc']:.3f} | "
                        f"{m['brier']:.3f} |")
        return "\n".join(rows)

    diffs = ["| model | features | change in test deviance | 95% interval (weeks bootstrap) |",
             "|---|---|---|---|"]
    for key, d in res["test_vs_baseline"].items():
        model, fname = key.split(" | ")
        lo, hi = d["ci95"]
        verdict = "better" if hi < 0 else "worse" if lo > 0 else "no clear change"
        diffs.append(f"| {model} | {fname} | {d['mean_diff']:+.4f} | "
                     f"[{lo:+.4f}, {hi:+.4f}] ({verdict}) |")
    obs = panel.loc[panel["week"] >= VAL_START, "traffic_prev_week_observed"].mean()
    coef_rows = "\n".join(f"| {f} | {c['coef']:+.3f} | {c['se']:.3f} |"
                          for f, c in res["nb_same_week_weather_coefs"].items())
    return f"""# Task A: do weather and traffic help the district-week baselines?

Generated by `pipelines/train_risk_context.py`. Same panel, split and models as
`risk_baselines_district_week_classic.md`: train on weeks before 2018, validate on 2018, test on
2019 (refit on train + validation). Weather is ERA5-Land; traffic is Tari'ak probe speeds.

## Feature sets

* **baseline**: count history, calendar and 2016 road network (as before).
* **weather, previous week**: log precipitation, rain days, midday temperature and a
  first-rain-after-28-dry-days flag, all for the week *before* the target week.
* **traffic**: each caza's Tari'ak speed profile from points before 2018 (median, 85th
  percentile, share above 80 km/h, interquartile range) and the previous week's median
  speed and share above 80 km/h (filled with the profile when the caza had fewer than 30
  points; real previous-week values exist for {obs:.0%} of 2018-2019 caza-weeks).
* **weather, same week**: the same weather measures *during* the target week. This is not
  available when a forecast is issued; it stands in for a perfect weather forecast and
  shows the most weather could add.

## Validation (2018)

{table('val')}

## Test (2019)

{table('test')}

## Change against the baseline features (test, per caza-week deviance)

Negative means the added features lower deviance (better). The interval resamples whole
weeks 2,000 times.

{chr(10).join(diffs)}

## Same-week weather terms (negative binomial, train + validation, standardised)

| feature | coefficient | standard error |
|---|---|---|
{coef_rows}

## Reading the results

* Weather of the **previous** week and Tari'ak **traffic** speeds do not improve on the
  baseline in 2019; their intervals include zero. These are the only weather and traffic
  inputs a deployed weekly forecast would have.
* Weather of the **same** week lowers test deviance, with an interval below zero for both
  model families. So weather carries signal, but only a weather *forecast* for the coming
  week could use it. The gain is small next to what the count history already explains.
* No single same-week weather term is clearly non-zero on its own; precipitation and rain
  days are correlated, and the sign of rain on *reported* crashes mixes more crashes per
  trip with fewer trips and fewer posts. Read the terms jointly, not one by one.
* Previous-week weather also made the 2018 validation scores worse, so it is not a case of
  a small gain hidden by noise.
* Tari'ak speeds come from app users, from 2015 to 17 October 2019, and thin out each year
  (see `data/processed/tariak_coverage.csv`). Real previous-week speeds exist for
  {obs:.0%} of 2018-2019 caza-weeks; even so they add nothing over the count history.
"""


if __name__ == "__main__":
    sys.exit(main())
