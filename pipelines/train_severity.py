"""Task B: fatal vs injury-only, per casualty crash (LOCR, window from configs/model.yaml).

    python pipelines/train_severity.py                  # default window
    python pipelines/train_severity.py --window classic # 2016-2019, test 2019

Separate from the Task A count models. Split by time from the window: default "extended"
trains on 2016-2019 and 2021 to mid-July 2022, validates on the next 12 months (model and
hyper-parameter choice by log loss) and tests on 17 July 2023 to 21 July 2024 after a
refit on everything before; 2020 is left out. Fatal crashes are 8-20% of casualty
crashes depending on the year, so the report leads with PR-AUC, Brier score and
calibration, not accuracy.

Inputs: the LOCR raw zip, data/processed/caza_roads_2016.csv (build_district_week.py)
and the ERA5-Land per-caza zips (fetch_era5.py).
Writes reports/experiments/severity_fatal_vs_injury.{md,json} (``_<window>`` is added to
the name for a non-default window).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from roadguard.config import REPO_ROOT, data_config
from roadguard.features.severity import (
    CATEGORICAL,
    NUMERIC,
    build_crashes,
    numeric_features,
)
from roadguard.features.weather import daily_by_caza
from roadguard.ingestion.download import latest_download
from roadguard.ingestion.locr import enrich, read_locr_zip
from roadguard.periods import Window, load_window

N_BOOT = 2000


class BaseRate:
    name = "base_rate"

    def fit(self, x, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, x):
        p = np.full(len(x), self.p_)
        return np.column_stack([1 - p, p])


def logistic(c: float, numeric: list[str] | None = None) -> Pipeline:
    numeric = numeric or NUMERIC
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=c, max_iter=2000))])


def boosting(lr: float, leaves: int, iters: int, numeric: list[str] | None = None) -> Pipeline:
    numeric = numeric or NUMERIC
    pre = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL),
    ])
    n_num = len(numeric)
    cat_mask = [False] * n_num + [True] * len(CATEGORICAL)
    clf = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves,
                                         max_iter=iters, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features=cat_mask,
                                         random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


CANDIDATES = {
    "logistic": [(f"C={c}", lambda num, c=c: logistic(c, num)) for c in (0.01, 0.1, 1.0)],
    "gradient_boosting": [
        (f"lr={lr}, leaves={lv}, iters={it}",
         lambda num, lr=lr, lv=lv, it=it: boosting(lr, lv, it, num))
        for lr in (0.03, 0.1) for lv in (8, 15) for it in (100, 300)],
}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error over equal-count bins, and the reliability table."""
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    rows, err = [], 0.0
    for g in groups:
        rows.append({"n": int(len(g)), "mean_pred": float(p[g].mean()),
                     "observed": float(y[g].mean())})
        err += len(g) / len(y) * abs(p[g].mean() - y[g].mean())
    return float(err), rows


def metrics(y: np.ndarray, p: np.ndarray, base_rate: float) -> dict:
    k = max(1, int(round(0.1 * len(y))))
    top = np.argsort(-p)[:k]
    e, table = ece(y, p)
    brier = brier_score_loss(y, p)
    ref = brier_score_loss(y, np.full(len(y), base_rate))
    return {
        "n": int(len(y)), "fatal_share": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if p.std() > 0 else 0.5,
        "brier": float(brier), "brier_skill": float(1 - brier / ref),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": e, "precision_top10": float(y[top].mean()),
        "recall_top10": float(y[top].sum() / max(1, y.sum())),
        "reliability": table,
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> dict:
    pr, roc = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        pr.append(average_precision_score(y[i], p[i]))
        roc.append(roc_auc_score(y[i], p[i]))
    return {"pr_auc": [float(np.percentile(pr, 2.5)), float(np.percentile(pr, 97.5))],
            "roc_auc": [float(np.percentile(roc, 2.5)), float(np.percentile(roc, 97.5))]}


def load(window: Window | None = None) -> pd.DataFrame:
    """Casualty crashes of the window (excluded periods included; callers mask them)."""
    window = window or load_window()
    accidents, locations = read_locr_zip(Path(latest_download("locr")["path"]))
    reports = enrich(accidents, locations)
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    roads = pd.read_csv(proc / "caza_roads_2016.csv", dtype={"caza_code": str})
    manifest = json.loads((REPO_ROOT / data_config()["paths"]["manifest"]).read_text())
    zips = sorted({Path(e["path"]) for e in manifest if e["source"] == "era5_land"
                   and Path(e["path"]).name.startswith("caza_")})
    weather = daily_by_caza(zips)
    regime = window.regime_break if window.has_regime else None
    return build_crashes(reports, roads, weather, f"{window.start:%Y-%m-%d}",
                         f"{window.end:%Y-%m-%d}", regime_break=regime)


def split(df: pd.DataFrame, window: Window) -> dict[str, pd.DataFrame]:
    m = window.masks(df["posted_at"])
    return {k: df[m[k]] for k in ("train", "val", "test")}


def check_features(df: pd.DataFrame, numeric: list[str]) -> None:
    missing = df[numeric].isna().sum()
    if missing.any():
        hint = ""
        if missing.get("t2m_c_day", 0):
            days = df.loc[df["t2m_c_day"].isna(), "posted_at"]
            hint = (f"\nNo ERA5-Land weather for {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}. "
                    "Fetch it, e.g.: python pipelines/fetch_era5.py --start 2021-01-01 "
                    "--end 2024-07-31")
        raise ValueError(f"Missing feature values:\n{missing[missing > 0]}{hint}")


def out_name(stem: str, window: Window) -> str:
    return stem if window.name == load_window().name else f"{stem}_{window.name}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", help="window name from configs/model.yaml (default: its default)")
    window = load_window(ap.parse_args(argv).window)
    numeric = numeric_features(window.has_regime)
    parts = split(load(window), window)
    for v in parts.values():
        check_features(v, numeric)
    X = {k: v[numeric + CATEGORICAL] for k, v in parts.items()}
    Y = {k: v["fatal"].to_numpy() for k, v in parts.items()}
    trainval_x = pd.concat([X["train"], X["val"]])
    trainval_y = np.concatenate([Y["train"], Y["val"]])
    W = {k: window.weights(v["posted_at"]) for k, v in parts.items()}
    trainval_w = window.weights(pd.concat([parts["train"], parts["val"]])["posted_at"])

    res: dict = {"window": window.summary(), "features": numeric + CATEGORICAL,
                 "splits": {k: {"n": int(len(v)), "fatal": int(v["fatal"].sum())}
                            for k, v in parts.items()}, "val": {}, "test": {}, "chosen": {}}
    base = BaseRate().fit(X["train"], Y["train"])
    res["val"]["base_rate"] = metrics(Y["val"], base.predict_proba(X["val"])[:, 1], base.p_)
    final = {"base_rate": BaseRate().fit(trainval_x, trainval_y)}
    for family, cands in CANDIDATES.items():
        best = None
        for label, make in cands:
            m = make(numeric).fit(X["train"], Y["train"], clf__sample_weight=W["train"])
            p = m.predict_proba(X["val"])[:, 1]
            ll = log_loss(Y["val"], np.clip(p, 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]:
                best = (ll, label, make, p)
        _, label, make, p = best
        res["chosen"][family] = label
        res["val"][family] = metrics(Y["val"], p, base.p_)
        final[family] = make(numeric).fit(trainval_x, trainval_y,
                                          clf__sample_weight=trainval_w)

    rng = np.random.default_rng(0)
    test_rate = final["base_rate"].p_
    for name, m in final.items():
        p = m.predict_proba(X["test"])[:, 1]
        res["test"][name] = metrics(Y["test"], p, test_rate)
        if name != "base_rate":
            res["test"][name]["ci95"] = bootstrap_ci(Y["test"], p, rng)

    # What drives the logistic model (standardised numeric terms, one-hot categories).
    lg = final["logistic"]
    names = lg.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(lg.named_steps["clf"].coef_[0], index=names)
    res["logistic_top_terms"] = coefs.reindex(
        coefs.abs().sort_values(ascending=False).index).head(15).round(3).to_dict()
    perm = permutation_importance(final["gradient_boosting"], X["test"], Y["test"],
                                  scoring="average_precision", n_repeats=10, random_state=0)
    res["boosting_permutation_pr_auc"] = (
        pd.Series(perm.importances_mean, index=numeric + CATEGORICAL)
        .sort_values(ascending=False).head(10).round(4).to_dict())

    out = REPO_ROOT / "reports" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    stem = out_name("severity_fatal_vs_injury", window)
    (out / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / f"{stem}.md").write_text(render(res, window), encoding="utf-8")
    for k, v in res["test"].items():
        print(k, round(v["pr_auc"], 3), round(v["roc_auc"], 3), round(v["brier_skill"], 3))
    return 0


def render(res: dict, window: Window) -> str:
    def table(stage: str) -> str:
        rows = ["| model | PR-AUC | ROC-AUC | Brier | Brier skill | log loss | ECE "
                "| precision, top 10% | recall, top 10% |",
                "|---|---|---|---|---|---|---|---|---|"]
        for name, m in res[stage].items():
            pr = f"{m['pr_auc']:.3f}"
            roc = f"{m['roc_auc']:.3f}"
            if "ci95" in m:
                pr += " [{:.3f}, {:.3f}]".format(*m["ci95"]["pr_auc"])
                roc += " [{:.3f}, {:.3f}]".format(*m["ci95"]["roc_auc"])
            rows.append(f"| {name} | {pr} | {roc} | {m['brier']:.4f} | {m['brier_skill']:+.3f} "
                        f"| {m['log_loss']:.4f} | {m['ece']:.4f} | {m['precision_top10']:.3f} "
                        f"| {m['recall_top10']:.3f} |")
        return "\n".join(rows)

    def reliability(name: str) -> str:
        rows = ["| bin | crashes | mean predicted | observed fatal share |", "|---|---|---|---|"]
        for i, r in enumerate(res["test"][name]["reliability"], 1):
            rows.append(f"| {i} | {r['n']} | {r['mean_pred']:.3f} | {r['observed']:.3f} |")
        return "\n".join(rows)

    s = res["splits"]
    lg, gb, tb = res["test"]["logistic"], res["test"]["gradient_boosting"], res["test"]["base_rate"]
    terms = "\n".join(f"| {k} | {v:+.3f} |" for k, v in res["logistic_top_terms"].items())
    perm = "\n".join(f"| {k} | {v:+.4f} |" for k, v in res["boosting_permutation_pr_auc"].items())
    vl, tl = window.label("val"), window.label("test")
    excl = ", ".join(f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for a, b in window.exclude) or "none"
    train_years = f"{window.start:%Y-%m} to {window.val[0] - pd.Timedelta(days=1):%Y-%m}"
    regime = ("**Reporting regime.** Crashes posted from "
              f"{window.regime_break:%Y-%m-%d} on carry `reporting_regime = 1`. After 2020 far "
              "fewer crashes are posted and a larger share of them are fatal (about 8% in "
              "2016-2019, 12-20% in 2021-2024), which is a change in what gets reported. The "
              "flag lets the model's baseline follow it; its coefficient measures reporting, "
              "not danger."
              + (" Training weights give 2016-2019 and the post-2020 years equal total "
                 "weight, so the few recent crashes are not drowned out."
                 if window.balance_regimes else "") + "\n" if window.has_regime else "")
    overlap = (lg["ci95"]["pr_auc"][0] <= gb["pr_auc"] <= lg["ci95"]["pr_auc"][1])
    cal = "track the observed shares" if max(lg["ece"], gb["ece"]) < 0.04 else (
        "show some miscalibration; check them before using the probabilities directly")
    return f"""# Task B: fatal vs injury-only crashes (window: {window.name})

Generated by `pipelines/train_severity.py`. This is the severity task,
P(fatal | casualty crash, X). It is separate from the Task A count forecasts.

**Window `{window.name}`.** {window.description} Left out: {excl}.

**Population.** LOCR reports with at least one casualty, exact duplicate texts removed.
Reports with no casualty are left out because in LOCR "0 injured, 0 killed" also covers
reports that do not state the outcome. **Label.** Fatal if at least one death is reported.
**Features.** Post hour and weekday (post time is within 1-3 h of the crash), month, crash
category and vehicle counts (publisher's fields), whether the text names a road or a
highway, source account, caza, the caza's 2016 road density and major-road share, and
ERA5-Land precipitation and temperature for that caza and day. The report text itself is
never a feature, because it states the outcome.
{regime}
| Split | Period | Casualty crashes | Fatal | Fatal share |
|---|---|---|---|---|
| train | {train_years} | {s['train']['n']:,} | {s['train']['fatal']:,} | {s['train']['fatal'] / s['train']['n']:.1%} |
| validation | {vl} | {s['val']['n']:,} | {s['val']['fatal']:,} | {s['val']['fatal'] / s['val']['n']:.1%} |
| test | {tl} | {s['test']['n']:,} | {s['test']['fatal']:,} | {s['test']['fatal'] / s['test']['n']:.1%} |

Model settings were chosen on {vl} by log loss: logistic {res['chosen']['logistic']};
gradient boosting {res['chosen']['gradient_boosting']}. Test models are refit on train +
validation.

## Validation ({vl})

{table('val')}

## Test ({tl})

{table('test')}

Square brackets: 95% bootstrap interval over crashes. PR-AUC of a model with no skill
equals the fatal share. Brier skill compares with always predicting the training fatal
share (positive is better). ECE is the expected calibration error over 10 equal-size
bins. "Top 10%" ranks crashes by predicted risk and keeps the highest tenth.

## Calibration on {tl}, logistic model

{reliability('logistic')}

## Calibration on {tl}, gradient boosting

{reliability('gradient_boosting')}

## Largest logistic terms (standardised numeric features, one-hot categories)

| term | coefficient |
|---|---|
{terms}

## Gradient boosting: drop in test PR-AUC when a feature is shuffled

| feature | mean drop |
|---|---|
{perm}

## Reading the results

* On {tl}: PR-AUC {lg['pr_auc']:.3f} (logistic) and {gb['pr_auc']:.3f} (boosting) against a
  no-skill {tb['pr_auc']:.3f}. The riskiest tenth of crashes holds {lg['recall_top10']:.0%}
  of the fatal ones (logistic), with {lg['precision_top10']:.0%} of them fatal.
* Expected calibration error is {lg['ece']:.3f} (logistic) and {gb['ece']:.3f} (boosting);
  the reliability tables {cal}.
* Brier skill against the training fatal share: {lg['brier_skill']:+.1%} (logistic),
  {gb['brier_skill']:+.1%} (boosting).
* Boosting's PR-AUC {"falls inside" if overlap else "falls outside"} the logistic model's
  95% interval, so {"neither is clearly better" if overlap else "the gap is larger than the noise"}.

## Caveats

* Caza one-hot terms and the caza's road density carry the same information (density is
  fixed per caza), so their individual coefficients trade off; read them together.
* Labels come from what each account writes. One page (numeric id 1672535949689029) reports
  far fewer deaths per casualty crash than `tmclebanon`, so `source_acc` is in the model
  and its terms reflect reporting, not danger.
* LOCR records about 55% of the deaths ISF counted in 2016-2018 (see
  `reports/research/locr_profile.md`), so fatal crashes that never reached these accounts
  are missing in a way the model cannot see. After 2020 the share reported is lower still.
* Hour features use the post time, not the crash time.
"""


if __name__ == "__main__":
    sys.exit(main())
