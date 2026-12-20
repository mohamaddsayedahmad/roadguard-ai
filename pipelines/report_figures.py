"""Figures for the final report, drawn from the experiment reports and model artifacts.

    python pipelines/report_figures.py

Needs the experiment JSON files under reports/ and the exported risk model
(pipelines/export_models.py). Writes PNGs to reports/figures/final/. Every number plotted
comes from those files; nothing is typed in by hand.

The report's main results are for the classic 2016-2019 window (test year 2019), so the
Task A and Task B figures read the ``*_classic.json`` reports
(``train_risk_baselines.py --window classic`` and ``train_severity.py --window classic``).
The 2019 forecast figure needs a risk model that has not seen 2019: it is drawn only when
the exported risk model is the classic one (``export_models.py --window classic``) and is
skipped otherwise, keeping the figure already on disk.
"""

from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from roadguard.config import REPO_ROOT  # noqa: E402
from roadguard.ingestion.locr import CAZA_CODES  # noqa: E402
from roadguard.serving.risk import nb_interval  # noqa: E402
from roadguard.serving.store import ArtifactStore  # noqa: E402

REPORTS = REPO_ROOT / "reports"
OUT = REPORTS / "figures" / "final"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#9aa3ad", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": "#c9ced4",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eceff2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})


def load(path: str) -> dict:
    return json.loads((REPORTS / path).read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def task_a_forecasts(store: ArtifactStore) -> None:
    """2019 weekly forecasts with 80% intervals against what LOCR recorded."""
    meta = store.metadata("risk")
    window = meta.get("window", {}).get("name", "classic")
    if window != "classic":
        print(f"skipped task_a_forecasts_2019.png: the exported risk model uses the "
              f"'{window}' window, which trained on 2019. Run "
              f"export_models.py --window classic to redraw it.")
        return
    panel = store.risk_panel
    alpha = meta["alpha"]
    week_end = panel["week"] + pd.Timedelta(days=7)
    test = panel[(panel["week"] >= "2019-01-01") & (week_end <= pd.Timestamp("2020-01-01"))]
    picks = ["22", "51", "35"]  # Matn (busiest), Zahle (middle), Akkar (sparse)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for ax, code in zip(axes, picks, strict=True):
        rows = test[test["caza_code"] == code].sort_values("week")
        mu = np.asarray(store.risk_model.predict(rows)[0])
        lo, hi = nb_interval(mu, alpha)
        inside = float(((rows["count"] >= lo) & (rows["count"] <= hi)).mean())
        ax.fill_between(rows["week"], lo, hi, color=BLUE, alpha=0.15, linewidth=0,
                        label="80% interval")
        ax.plot(rows["week"], mu, color=BLUE, linewidth=2, label="forecast")
        ax.scatter(rows["week"], rows["count"], s=12, color=INK, zorder=3,
                   label="reported")
        ax.set_title(f"{CAZA_CODES[code]}  ·  {inside:.0%} of weeks inside")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    axes[0].set_ylabel("crash reports per week")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Task A, 2019 (out of sample): weekly forecast vs reported crashes",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "task_a_forecasts_2019.png")


def task_a_deviance() -> None:
    """Test deviance of the baselines, the context features and the regional hold-out."""
    base = load("experiments/risk_baselines_district_week_classic.json")["test"]
    ctx = load("experiments/risk_context_features.json")
    hold = load("experiments/risk_spatial_holdout.json")["pooled"]
    same_week = ctx["test"]["negative_binomial | + weather, same week (forecast proxy)"]
    rows = [("historical mean (per caza)", base["historical_mean"]["poisson_deviance"], GREY),
            ("Poisson GLM", base["poisson_glm"]["poisson_deviance"], BLUE),
            ("negative binomial GLM", base["negative_binomial"]["poisson_deviance"],
             BLUE),
            ("NB + same-week weather (not deployable)", same_week["poisson_deviance"],
             ORANGE),
            ("NB, region held out", hold["negative_binomial_held_out"], ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels, vals, colors = zip(*rows, strict=True)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean Poisson deviance per caza-week, 2019 (lower is better)")
    ax.set_title("Task A: what each model variant gives on the 2019 test year")
    save(fig, "task_a_deviance_2019.png")


def task_b_calibration() -> None:
    sev = load("experiments/severity_fatal_vs_injury_classic.json")["test"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    top = 0
    for name, label, color in (("logistic", "logistic (served)", BLUE),
                               ("gradient_boosting", "gradient boosting", ORANGE)):
        rel = pd.DataFrame(sev[name]["reliability"])
        ax.plot(rel["mean_pred"], rel["observed"], marker="o", markersize=6, linewidth=2,
                color=color, label=f"{label}: PR-AUC {sev[name]['pr_auc']:.2f}, "
                                   f"ECE {sev[name]['ece']:.3f}")
        top = max(top, rel[["mean_pred", "observed"]].to_numpy().max())
    lim = top * 1.1
    ax.plot([0, lim], [0, lim], color=GREY, linestyle="--", linewidth=1,
            label="perfect calibration")
    ax.axhline(sev["base_rate"]["fatal_share"], color=GREY, linewidth=1, linestyle=":")
    ax.text(lim, sev["base_rate"]["fatal_share"], " 2019 fatal share", va="bottom",
            ha="right", fontsize=8, color=MUTED)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("mean predicted P(fatal), by tenth of 2019 crashes")
    ax.set_ylabel("observed fatal share")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Task B: calibration on 2019 casualty crashes")
    save(fig, "task_b_calibration_2019.png")


def response_coverage() -> None:
    res = load("experiments/response_bases.json")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for key, label, color in (("15_min", "within 15 min", BLUE),
                              ("8_min", "within 8 min", ORANGE)):
        curve = {int(k): v for k, v in res["coverage_curve"][key].items()}
        xs = sorted(curve)
        ax.plot(xs, [curve[x] for x in xs], marker="o", markersize=6, linewidth=2,
                color=color, label=f"optimised bases, {label}")
    current = res["static"]["current OSM-mapped bases (31)"]["severity"]
    for metric, color, label in (("within_15_min", BLUE, "15 min"),
                                 ("within_8_min", ORANGE, "8 min")):
        ax.scatter([31], [current[metric]], s=70, facecolor="white", edgecolor=color,
                   linewidth=2, zorder=3)
        ax.text(33, current[metric], f"current OSM-mapped bases, {label}: "
                f"{current[metric]:.0%}", va="center", fontsize=8, color=MUTED)
    lrc = res["assumptions"]["lrc_centres"]
    ax.axvline(lrc, color=GREY, linewidth=1, linestyle=":")
    ax.text(lrc + 1, 0.80, f"{lrc} = Lebanese Red Cross\nEMS centres", fontsize=8,
            color=MUTED, va="center")
    ax.set_ylim(0.4, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("number of ambulance bases (maximal-coverage siting)")
    ax.set_ylabel("severity-weighted demand covered")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Response: drive-time coverage as bases are added (free-flow speeds)")
    save(fig, "response_coverage_curve.png")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    task_a_forecasts(ArtifactStore())
    task_a_deviance()
    task_b_calibration()
    response_coverage()
    return 0


if __name__ == "__main__":
    sys.exit(main())
