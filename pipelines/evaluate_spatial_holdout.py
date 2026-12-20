"""Task A under geographic hold-out: does the district-week model transfer to new regions?

    python pipelines/evaluate_spatial_holdout.py

The research question asks for held-out time periods *and* held-out regions. The baseline
report holds out time only (every caza is in train and test). Here each of the six
traditional governorates (mohafazat, the first digit of the caza code) is held out in turn:

* **held-out region**: the GLM is fit on 2016-2018 weeks of the *other* governorates and
  predicts 2019 for the held-out one. It still uses the held-out cazas' own count history
  as features (known at forecast time); it never sees their weeks during fitting.
* **all regions**: the same GLM fit on 2016-2018 weeks of all 26 cazas (the served model).
* **historical mean**: each caza's own mean weekly count over 2016-2018.

Writes reports/experiments/risk_spatial_holdout.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT, data_config
from roadguard.features.district_week import TARGET, feature_columns
from roadguard.ingestion.locr import CAZA_CODES
from roadguard.models.risk.baselines import HistoricalMean, NegativeBinomialGLM, PoissonGLM
from roadguard.periods import WEEK

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_risk_context import unit_deviance, week_bootstrap  # noqa: E402

TEST_START, TEST_END = "2019-01-01", "2020-01-01"
GOVERNORATES = {"1": "Beirut", "2": "Mount Lebanon", "3": "North", "5": "Bekaa",
                "6": "South", "7": "Nabatieh"}
MODELS = {"poisson_glm": PoissonGLM, "negative_binomial": NegativeBinomialGLM}


def beirut_check(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """How far Beirut sits from the other districts, and what that does to its forecast."""
    feats = feature_columns()
    others = train[train["gov"] != "1"]
    rows = test[test["gov"] == "1"]
    density = others["road_density_km_per_km2"]
    z = (rows["road_density_km_per_km2"].mean() - density.mean()) / density.std()
    return {"road_density_z": float(z), "observed_mean": float(rows[TARGET].mean()),
            "held_out_mean_forecast": float(
                NegativeBinomialGLM(feats).fit(others).predict(rows)[0].mean()),
            "fit_on_all_mean_forecast": float(
                NegativeBinomialGLM(feats).fit(train).predict(rows)[0].mean())}


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    panel = pd.read_parquet(REPO_ROOT / data_config()["paths"]["processed"]
                            / "district_week.parquet")
    panel["gov"] = panel["caza_code"].str[0]
    train = panel[panel["week"] < TEST_START]
    test = panel[(panel["week"] >= TEST_START)
                 & (panel["week"] + WEEK <= pd.Timestamp(TEST_END))].copy()  # whole weeks
    feats = feature_columns()

    test["historical_mean"] = HistoricalMean().fit(train).predict(test)[0]
    for name, cls in MODELS.items():
        test[f"{name}_all"] = cls(feats).fit(train).predict(test)[0]
        test[f"{name}_held_out"] = np.nan
        for g in GOVERNORATES:
            rows = test["gov"] == g
            model = cls(feats).fit(train[train["gov"] != g])
            test.loc[rows, f"{name}_held_out"] = model.predict(test[rows])[0]

    cols = ["historical_mean"] + [f"{m}_{v}" for m in MODELS for v in ("all", "held_out")]
    y = test[TARGET].to_numpy(float)
    dev = {c: unit_deviance(y, test[c].to_numpy(float)) for c in cols}
    per_gov = {}
    for g, name in GOVERNORATES.items():
        rows = (test["gov"] == g).to_numpy()
        per_gov[name] = {"cazas": int(test.loc[rows, "caza_code"].nunique()),
                         "rows": int(rows.sum()), "mean_count": float(y[rows].mean()),
                         **{c: float(dev[c][rows].mean()) for c in cols}}
    rng = np.random.default_rng(0)
    weeks = test["week"].to_numpy()
    not_beirut = (test["gov"] != "1").to_numpy()
    diffs = {"all": {}, "excluding_beirut": {}}
    for scope, keep in (("all", np.ones(len(test), bool)), ("excluding_beirut", not_beirut)):
        for m in MODELS:
            for ref in (f"{m}_all", "historical_mean"):
                d = (dev[f"{m}_held_out"] - dev[ref])[keep]
                lo, hi = week_bootstrap(d, weeks[keep], rng)
                diffs[scope][f"{m}_held_out - {ref}"] = {"mean": float(d.mean()),
                                                         "ci95": [lo, hi]}
    res = {"pooled": {c: float(dev[c].mean()) for c in cols},
           "pooled_excluding_beirut": {c: float(dev[c][not_beirut].mean()) for c in cols},
           "by_governorate": per_gov, "differences": diffs, "rows": len(test),
           "beirut": beirut_check(train, test),
           "governorates": {GOVERNORATES[g]: sorted(CAZA_CODES[c] for c in
                                                    test.loc[test["gov"] == g, "caza_code"]
                                                    .unique()) for g in GOVERNORATES}}
    out = REPO_ROOT / "reports" / "experiments"
    (out / "risk_spatial_holdout.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "risk_spatial_holdout.md").write_text(render(res), encoding="utf-8")
    print(json.dumps(res["pooled"], indent=1))
    print(json.dumps(diffs, indent=1))
    return 0


def render(res: dict) -> str:
    labels = {"historical_mean": "historical mean (own caza)",
              "poisson_glm_all": "Poisson GLM, all regions",
              "poisson_glm_held_out": "Poisson GLM, region held out",
              "negative_binomial_all": "NB GLM, all regions",
              "negative_binomial_held_out": "NB GLM, region held out"}
    cols = list(labels)
    head = "| governorate | cazas | mean count | " + " | ".join(labels.values()) + " |"
    rows = [head, "|" + "---|" * (len(cols) + 3)]
    for g, r in res["by_governorate"].items():
        rows.append(f"| {g} | {r['cazas']} | {r['mean_count']:.2f} | "
                    + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    rows.append("| **all 26 cazas** | 26 | | "
                + " | ".join(f"**{res['pooled'][c]:.3f}**" for c in cols) + " |")
    rows.append("| **25 cazas (without Beirut)** | 25 | | "
                + " | ".join(f"**{res['pooled_excluding_beirut'][c]:.3f}**" for c in cols)
                + " |")

    def verdict(lo: float, hi: float) -> str:
        return "worse" if lo > 0 else "better" if hi < 0 else "no clear difference"

    scopes = {"all": "all 26 cazas", "excluding_beirut": "without Beirut"}
    diff_rows = ["| cazas | comparison | change in deviance | 95% interval (weeks bootstrap) |",
                 "|---|---|---|---|"]
    for scope, ds in res["differences"].items():
        for k, d in ds.items():
            a, b = k.split(" - ")
            lo, hi = d["ci95"]
            diff_rows.append(f"| {scopes[scope]} | {labels[a]} vs {labels[b]} | "
                             f"{d['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] ({verdict(lo, hi)}) |")
    members = "\n".join(f"* **{g}**: {', '.join(c)}" for g, c in res["governorates"].items())
    key = "negative_binomial_held_out - "
    all_m, all_h = (res["differences"]["all"][key + r]
                    for r in ("negative_binomial_all", "historical_mean"))
    nb_m, nb_h = (res["differences"]["excluding_beirut"][key + r]
                  for r in ("negative_binomial_all", "historical_mean"))
    beirut, bc = res["by_governorate"]["Beirut"], res["beirut"]

    def against(d: dict) -> str:
        v = verdict(*d["ci95"])
        return {"worse": "clearly worse than", "better": "clearly better than",
                "no clear difference": "not clearly different from"}[v]

    # Held-out NB vs each caza's historical mean, per governorate (Beirut has its own bullet).
    groups: dict[str, list[str]] = {}
    for g, r in res["by_governorate"].items():
        if g == "Beirut":
            continue
        gap = r["negative_binomial_held_out"] - r["historical_mean"]
        word = ("clearly beats it in" if gap < -0.05 else "is slightly better in" if gap < -0.01
                else "is about level in" if gap <= 0.01 else "is worse in")
        groups.setdefault(word, []).append(g)
    order = ["clearly beats it in", "is slightly better in", "is about level in", "is worse in"]
    by_gov = "; ".join(f"{w} {' and '.join(groups[w])}" for w in order if w in groups)
    return f"""# Task A under geographic hold-out (2019)

Generated by `pipelines/evaluate_spatial_holdout.py`. Same panel, features and models as
`risk_baselines_district_week_classic.md`; test year 2019, {res['rows']:,} caza-weeks. Each
governorate is held out in turn: the GLM is fit on 2016-2018 weeks of the other
governorates only, then forecasts the held-out cazas' 2019 weeks from their own count
history. The historical mean uses each caza's own 2016-2018 weeks.

Governorates are the six traditional mohafazat given by the first digit of the caza code
(Akkar sits in North and Baalbek-Hermel in Bekaa):

{members}

## Mean Poisson deviance per caza-week, 2019 (lower is better)

{chr(10).join(rows)}

## Pooled differences (negative = held-out model is better)

{chr(10).join(diff_rows)}

## Reading the results

* **The model does not transfer to Beirut.** Beirut is a single dense city caza: its road
  density is {bc['road_density_z']:.0f} standard deviations above the other districts'.
  Fit without it, the negative binomial model extrapolates on that feature and forecasts
  {bc['held_out_mean_forecast']:.1f} reports a week for Beirut in 2019 against
  {bc['observed_mean']:.1f} observed ({bc['fit_on_all_mean_forecast']:.1f} when Beirut is
  in training). Beirut's 2019 deviance rises from
  {beirut['negative_binomial_all']:.2f} to {beirut['negative_binomial_held_out']:.2f}.
  Pooled over all 26 cazas, holding a region out is {against(all_m)} the model fit on
  all regions ({all_m['mean']:+.3f}) and {against(all_h)} each caza's own historical mean
  ({all_h['mean']:+.3f}).
* **Elsewhere it transfers, with a small loss.** Without Beirut, the held-out model's
  deviance is {nb_m['mean']:+.3f} against the model fit on all regions
  ({verdict(*nb_m['ci95'])}), and {nb_h['mean']:+.3f} against each caza's own historical
  mean ({verdict(*nb_h['ci95'])}). By governorate, against the historical mean, the
  held-out model {by_gov}.
* So a model fit on other regions can forecast a region whose districts look like the
  training districts, but not a district whose features lie far outside them. A pilot in
  a new area should check its road and count features against the training range first.
* This is a transfer test between Lebanese regions with the same reporting source, not a
  test on a new country or a new data source. A district with no reporting history at
  all still cannot be forecast.
"""


if __name__ == "__main__":
    sys.exit(main())
