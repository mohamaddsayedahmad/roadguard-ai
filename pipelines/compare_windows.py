"""Does training on 2016-2019 + 2021-2024 beat training on 2016-2019 alone?

    python pipelines/compare_windows.py
    python pipelines/compare_windows.py --no-weather   # if ERA5-Land stops at 2019

Every variant is scored on the same held-out period: the test period of the default
window (17 July 2023 to 21 July 2024, the last 12 months of LOCR), which no variant
trains on. The served model types are used: the negative binomial GLM for Task A and
the L2 logistic regression for Task B (C chosen on each variant's own validation period,
then refit on train + validation).

Variants:

* today: 2016-2018. The window the app served before this change.
* 2016-2019: the old stable-reporting years, all four.
* + 2021-2023 (rows starting "+" also hold 2016-2019): 2021 to mid-July 2023 added, with
  no adjustment; with the reporting-regime flag; with the flag and balanced weights (both
  periods count equally; the new default); and the default with 2021 left out too.
* 2021-2023 only: only the post-COVID years (ablation).

Uncertainty: paired bootstrap over test weeks (Task A, 2,000 resamples of whole weeks) and
over test crashes (Task B). Writes reports/experiments/window_comparison.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from roadguard.config import REPO_ROOT
from roadguard.evaluation.count_metrics import count_metrics
from roadguard.features.district_week import TARGET, feature_columns
from roadguard.features.severity import CATEGORICAL, REGIME_FEATURE, numeric_features
from roadguard.models.risk.baselines import HistoricalMean, NegativeBinomialGLM, RecentMean
from roadguard.periods import WEEK, Window, load_window

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_risk_baselines  # noqa: E402
import train_severity  # noqa: E402

WEATHER = ["log_precip_mm_day", "rain_day", "t2m_c_day"]
N_BOOT = 2000
Y2021 = (pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01"))


@dataclass
class Variant:
    key: str
    label: str
    window: str          # which window's train/val split to use
    regime: bool         # reporting_regime feature
    keep: str = "all"    # "all", "post2020" (2021 on only) or "no2021"
    balance: bool = False  # equal total weight for 2016-2019 and 2021 on

    def weights(self, t: pd.Series) -> np.ndarray | None:
        if not self.balance:
            return None
        post = (t >= Y2021[0]).to_numpy()
        return np.where(post, (~post).sum() / max(post.sum(), 1), 1.0)

    def filt(self, t: pd.Series) -> pd.Series:
        if self.keep == "post2020":
            return t >= Y2021[0]
        if self.keep == "no2021":
            return ~((t >= Y2021[0]) & (t < Y2021[1]))
        return pd.Series(True, index=t.index)


VARIANTS = [
    Variant("today", "2016-2018 (served before)", "classic_2018", False),
    Variant("classic", "2016-2019", "classic", False),
    Variant("extended_plain", "+ 2021-Jul 2023, no flag, no weights", "extended", False),
    Variant("extended_flag", "+ 2021-Jul 2023, regime flag, no weights", "extended", True),
    Variant("extended", "+ 2021-Jul 2023, regime flag, balanced weights (new default)",
            "extended", True, balance=True),
    Variant("extended_no2021", "+ 2022-Jul 2023 (2021 left out), flag, balanced weights",
            "extended", True, "no2021", balance=True),
    Variant("post2020_only", "2021-Jul 2023 only", "extended", False, "post2020"),
]


def windows() -> dict[str, Window]:
    classic = load_window("classic")
    # "today" uses the classic split (C chosen on 2018) but refits only through 2018,
    # as the served model did; see fit_masks.
    return {"classic_2018": classic, "classic": classic, "extended": load_window("extended")}


def fit_masks(v: Variant, win: Window, t: pd.Series,
              span: pd.Timedelta | None = None) -> dict[str, pd.Series]:
    """train / val / fit (train + val) masks of a variant. classic_2018 refits through 2018.

    ``span`` is ``WEEK`` for the district-week panel (see ``Window.masks``)."""
    m = win.masks(t, span)
    keep = v.filt(t)
    if v.window == "classic_2018":
        fit = (t >= win.start) & (t < pd.Timestamp("2019-01-01"))
        return {"train": m["train"] & keep, "val": m["val"] & keep, "fit": fit & keep}
    if v.window == "classic":
        fit = m["trainval"] | m["test"]
        return {"train": m["train"] & keep, "val": m["val"] & keep, "fit": fit & keep}
    return {"train": m["train"] & keep, "val": m["val"] & keep, "fit": m["trainval"] & keep}


def period(t: pd.Series) -> str:
    t = t.sort_values()
    years = sorted(set(t.dt.year))
    return f"{t.iloc[0]:%Y-%m-%d} to {t.iloc[-1]:%Y-%m-%d} ({', '.join(map(str, years))})"


# ---------------------------------------------------------------- Task A


def risk(panel: pd.DataFrame, wins: dict[str, Window], rng) -> dict:
    ext = wins["extended"]
    test = panel[ext.masks(panel["week"], WEEK)["test"]].reset_index(drop=True)
    y = test[TARGET].to_numpy(float)
    week_idx = test.groupby("week").indices
    weeks = list(week_idx)
    out: dict = {"test_rows": len(test), "test_mean": float(y.mean()), "variants": {}}
    dev_rows: dict[str, np.ndarray] = {}
    for v in VARIANTS:
        m = fit_masks(v, wins[v.window], panel["week"], WEEK)
        fit = panel[m["fit"]]
        model = NegativeBinomialGLM(feature_columns(v.regime)).fit(fit, v.weights(fit["week"]))
        mu, p = model.predict(test)
        mu = np.asarray(mu)
        res = count_metrics(test[TARGET], mu, p)
        res.update(label=v.label, n_fit=int(len(fit)), fit_period=period(fit["week"]))
        out["variants"][v.key] = res
        dev_rows[v.key] = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
                               - (y - mu))
    for name, ref in (("historical_mean_2016_2018", HistoricalMean()),
                      ("recent_4wk_mean", RecentMean())):
        ref.fit(panel[panel["week"] < "2019-01-01"])
        mu, p = ref.predict(test)
        out[name] = count_metrics(test[TARGET], mu, p)
    # Paired bootstrap over whole test weeks: deviance of each variant minus "today".
    boots = {k: [] for k in dev_rows}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(weeks), len(weeks))
        rows = np.concatenate([week_idx[weeks[i]] for i in pick])
        base = dev_rows["today"][rows].mean()
        for k, d in dev_rows.items():
            boots[k].append(d[rows].mean() - base)
    for k, b in boots.items():
        out["variants"][k]["deviance_vs_today_ci95"] = [float(np.percentile(b, 2.5)),
                                                        float(np.percentile(b, 97.5))]
    return out


# ---------------------------------------------------------------- Task B


def severity(crashes: pd.DataFrame, wins: dict[str, Window], weather: bool, rng) -> dict:
    ext = wins["extended"]
    t = crashes["posted_at"]
    test = crashes[ext.masks(t)["test"]].reset_index(drop=True)
    y = test["fatal"].to_numpy()
    out: dict = {"test_n": len(test), "test_fatal": int(y.sum()), "variants": {}}
    preds: dict[str, np.ndarray] = {}
    for v in VARIANTS:
        num = numeric_features(v.regime)
        if not weather:
            num = [c for c in num if c not in WEATHER]
        m = fit_masks(v, wins[v.window], t)
        tr, va, fit = crashes[m["train"]], crashes[m["val"]], crashes[m["fit"]]
        best = None
        for label, make in train_severity.CANDIDATES["logistic"]:
            p = make(num).fit(tr[num + CATEGORICAL], tr["fatal"],
                              clf__sample_weight=v.weights(tr["posted_at"])).predict_proba(
                va[num + CATEGORICAL])[:, 1]
            ll = log_loss(va["fatal"], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
            if best is None or ll < best[0]:
                best = (ll, label, make)
        _, label, make = best
        model = make(num).fit(fit[num + CATEGORICAL], fit["fatal"],
                              clf__sample_weight=v.weights(fit["posted_at"]))
        p = model.predict_proba(test[num + CATEGORICAL])[:, 1]
        res = train_severity.metrics(y, p, float(fit["fatal"].mean()))
        res.pop("reliability")
        res.update(label=v.label, chosen=label, n_fit=int(len(fit)),
                   fit_fatal_share=float(fit["fatal"].mean()), mean_pred=float(p.mean()),
                   fit_period=period(fit["posted_at"]))
        out["variants"][v.key] = res
        preds[v.key] = p
    from sklearn.metrics import average_precision_score
    boots = {k: {"brier": [], "pr_auc": []} for k in preds}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        b0 = np.mean((preds["today"][i] - y[i]) ** 2)
        a0 = average_precision_score(y[i], preds["today"][i])
        for k, p in preds.items():
            boots[k]["brier"].append(np.mean((p[i] - y[i]) ** 2) - b0)
            boots[k]["pr_auc"].append(average_precision_score(y[i], p[i]) - a0)
    for k, b in boots.items():
        for metric, vals in b.items():
            out["variants"][k][f"{metric}_vs_today_ci95"] = [float(np.percentile(vals, 2.5)),
                                                             float(np.percentile(vals, 97.5))]
    return out


# ---------------------------------------------------------------- report


def ci(x: list[float], digits: int = 3) -> str:
    return f"[{x[0]:+.{digits}f}, {x[1]:+.{digits}f}]"


def render(res: dict, weather: bool) -> str:
    ra, sb = res["risk"], res["severity"]
    test = res["test_label"]
    rows_a = ["| training data | caza-weeks | Poisson deviance | vs today, 95% CI | MAE | RMSE "
              "| PR-AUC (any report) | Brier | mean forecast |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m in ra["variants"].values():
        rows_a.append(f"| {m['label']} | {m['n_fit']:,} | {m['poisson_deviance']:.3f} | "
                      f"{ci(m['deviance_vs_today_ci95'])} | {m['mae']:.3f} | {m['rmse']:.3f} | "
                      f"{m['pr_auc']:.3f} | {m['brier']:.3f} | {m['mean_pred']:.2f} |")
    for name, label in (("historical_mean_2016_2018", "reference: caza mean 2016-2018"),
                        ("recent_4wk_mean", "reference: caza mean of last 4 weeks")):
        m = ra[name]
        rows_a.append(f"| {label} | | {m['poisson_deviance']:.3f} | | {m['mae']:.3f} | "
                      f"{m['rmse']:.3f} | {m['pr_auc']:.3f} | {m['brier']:.3f} | "
                      f"{m['mean_pred']:.2f} |")
    rows_b = ["| training data | crashes | fatal share in training | C | PR-AUC | vs today, 95% CI "
              "| ROC-AUC | Brier | vs today, 95% CI | log loss | ECE | mean predicted |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sb["variants"].values():
        rows_b.append(f"| {m['label']} | {m['n_fit']:,} | {m['fit_fatal_share']:.1%} | "
                      f"{m['chosen'].split('=')[1]} | {m['pr_auc']:.3f} | "
                      f"{ci(m['pr_auc_vs_today_ci95'])} | {m['roc_auc']:.3f} | "
                      f"{m['brier']:.4f} | {ci(m['brier_vs_today_ci95'], 4)} | "
                      f"{m['log_loss']:.4f} | {m['ece']:.3f} | {m['mean_pred']:.3f} |")
    v = ra["variants"]
    s = sb["variants"]
    yearly = "\n".join(f"| {r['year']} | {r['reports']:,} | {r['tmclebanon']:,} | "
                       f"{r['casualty']:,} | {r['fatal_share']:.1%} |" for r in res["yearly"])
    weather_note = ("" if weather else
                    "\n**Weather left out.** ERA5-Land was not available for 2021-2024 when this "
                    "ran, so every Task B variant here drops the three weather features.\n")
    return f"""# Training window comparison: 2016-2019 vs 2016-2019 + 2021-2024

Generated by `pipelines/compare_windows.py`. Every model below is scored on the same
held-out period, **{test}** (the last 12 months of LOCR), which none of them trained on.
2020 is never used for training or scoring.
{weather_note}
## Why the years after 2019 need care

| year | LOCR reports | of which `tmclebanon` | casualty crashes | fatal share of casualty crashes |
|---|---|---|---|---|
{yearly}

Reports fall about tenfold between 2018 and 2023, and the crashes that still get posted
are more often fatal. Both are reporting changes (COVID lockdowns, the economic crisis, the
fuel shortage of summer 2021, fewer posts by the traffic-management account), not roads
becoming ten times safer. 2020 is left out of training and scoring. 2021 is also
affected: Lebanon was in full lockdown from mid-January to February 2021 and fuel ran short
in the summer (July-September 2021 has the fewest reports of any quarter before 2023).
The "2021 left out" rows test whether dropping it helps.

Two features let the models follow the reporting level: `reporting_regime` (1 from 2021
on, both tasks) and `national_roll_mean_13` (national reports over the past 13 weeks,
Task A). Excluded weeks still count as lag history for the weeks after them.

## Task A: weekly crash reports per caza (negative binomial GLM)

{rows_a[0]}
{chr(10).join(rows_a[1:])}

{ra['test_rows']:,} caza-weeks; observed mean {ra['test_mean']:.2f} reports per caza-week.
"vs today" is the change in mean deviance against the 2016-2018 model, with a 95% paired
bootstrap interval over test weeks (negative = better). Lower is better for deviance,
MAE, RMSE and Brier; higher for PR-AUC.

## Task B: fatal vs injury-only (logistic regression)

{rows_b[0]}
{chr(10).join(rows_b[1:])}

{sb['test_n']:,} casualty crashes, {sb['test_fatal']} fatal
({sb['test_fatal'] / sb['test_n']:.1%}). "vs today": PR-AUC (higher is better) and Brier
(lower is better) against the 2016-2018 model, 95% paired bootstrap over crashes.

## Reading the results

* **Task A.** New default deviance {v['extended']['poisson_deviance']:.3f} against
  {v['today']['poisson_deviance']:.3f} for the 2016-2018 model
  (difference {ci(v['extended']['deviance_vs_today_ci95'])}). Using only 2021-2023 gives
  {v['post2020_only']['poisson_deviance']:.3f}. The new default is better on MAE
  ({v['extended']['mae']:.3f} vs {v['today']['mae']:.3f}), PR-AUC
  ({v['extended']['pr_auc']:.3f} vs {v['today']['pr_auc']:.3f}) and Brier, but its deviance
  interval includes zero. Models that saw 2021-2023 forecast about
  {v['extended']['mean_pred']:.2f} reports per caza-week against {ra['test_mean']:.2f}
  observed (the 2016-2018 model: {v['today']['mean_pred']:.2f}): posting picked up from
  October 2023, faster than the quiet 2021-2023 years suggest. The 4-week mean follows
  that rise and has the lowest MAE.
* **Leaving 2021 out as well** gives deviance
  {v['extended_no2021']['poisson_deviance']:.3f} (Task A) and PR-AUC
  {s['extended_no2021']['pr_auc']:.3f}, Brier {s['extended_no2021']['brier']:.4f},
  ECE {s['extended_no2021']['ece']:.3f} (Task B), against the default's
  {v['extended']['poisson_deviance']:.3f}, {s['extended']['pr_auc']:.3f},
  {s['extended']['brier']:.4f} and {s['extended']['ece']:.3f}. The intervals overlap.
* **Post-2020 only** scores best on this test year in both tasks. The recent reporting
  pattern differs from 2016-2019; the balanced weights move the default most of the way
  there while keeping 2016-2019's eight times larger sample of districts and seasons.
* **Task B.** New default PR-AUC {s['extended']['pr_auc']:.3f} and Brier
  {s['extended']['brier']:.4f} against {s['today']['pr_auc']:.3f} and
  {s['today']['brier']:.4f} for the 2016-2018 model. The 2016-2018 model predicts
  {s['today']['mean_pred']:.1%} fatal on average where {sb['test_fatal'] / sb['test_n']:.1%}
  were fatal; with the regime flag the new model predicts {s['extended']['mean_pred']:.1%}.
* Test sets are small ({ra['test_rows']:,} caza-weeks, {sb['test_n']} crashes), so read the
  intervals before the point values.
"""


def yearly_table(reports: pd.DataFrame) -> list[dict]:
    df = reports.assign(year=reports["posted_at"].dt.year)
    df = df[(df["year"] >= 2016)]
    cas = (df["injurednb_acc"] > 0) | (df["victimnb_acc"] > 0)
    rows = []
    for year, g in df.groupby("year"):
        c = g[cas.loc[g.index]].drop_duplicates(subset="text_acc")
        rows.append({"year": int(year), "reports": int(len(g)),
                     "tmclebanon": int((g["source_acc"] == "tmclebanon").sum()),
                     "casualty": int(len(c)),
                     "fatal_share": float((c["victimnb_acc"] > 0).mean())})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-weather", action="store_true",
                    help="drop the ERA5 features from Task B (if 2021-2024 weather is missing)")
    args = ap.parse_args(argv)
    wins = windows()
    ext = wins["extended"]
    rng = np.random.default_rng(0)

    panel = train_risk_baselines.load_panel(ext)
    res: dict = {"test": ext.summary()["test"], "test_label": ext.label("test"),
                 "weather": not args.no_weather}
    res["risk"] = risk(panel, wins, rng)

    crashes = train_severity.load(ext)
    if not args.no_weather:
        usable = ext.masks(crashes["posted_at"])["trainval"] | ext.masks(
            crashes["posted_at"])["test"]
        train_severity.check_features(crashes[usable], numeric_features(True))
    assert REGIME_FEATURE in crashes
    res["severity"] = severity(crashes, wins, not args.no_weather, rng)

    from roadguard.ingestion.download import latest_download
    from roadguard.ingestion.locr import enrich, read_locr_zip
    reports = enrich(*read_locr_zip(Path(latest_download("locr")["path"])))
    res["yearly"] = yearly_table(reports)

    out = REPO_ROOT / "reports" / "experiments"
    (out / "window_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "window_comparison.md").write_text(render(res, not args.no_weather),
                                              encoding="utf-8")
    for task in ("risk", "severity"):
        for k, m in res[task]["variants"].items():
            key = "poisson_deviance" if task == "risk" else "brier"
            print(task, k, round(m[key], 4), round(m["pr_auc"], 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
