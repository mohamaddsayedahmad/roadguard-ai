"""RoadGuard Analytics: where is risk concentrated, and what goes with it?

    python pipelines/analytics_districts.py

1. Road-network profile of each caza from the OSM 2016-01-01 snapshot: road class mix,
   junction density, speed-limit tags, bridges and tunnels, one-way streets.
2. Crash rates per caza, 2016-2019 (LOCR reports per 100 km of drivable road per year,
   and the fatal share of casualty crashes, empirical-Bayes smoothed).
3. Getis-Ord Gi* hot-spot test on both rates, with conditional-permutation p-values.
4. Cross-sectional link between crash rates and road characteristics (26 cazas:
   Spearman correlations and a negative binomial model with road length as exposure).
5. Model explanations: incidence-rate ratios of the Task A negative binomial model and
   SHAP values of the Task B gradient-boosting severity model on the 2019 test year.

Inputs: data/processed/district_week.parquet and caza_roads_2016.csv
(build_district_week.py), the ERA5-Land zips (fetch_era5.py), LOCR, OSM 2016 and
geoBoundaries raw files. Writes reports/research/analytics_districts.{md,json} and
maps under reports/figures/analytics/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from roadguard.analytics.hotspots import (  # noqa: E402
    classify,
    eb_rate,
    gi_star,
    gi_star_pvalues,
    queen_weights,
)
from roadguard.config import REPO_ROOT, data_config  # noqa: E402
from roadguard.features.district_week import TARGET, feature_columns  # noqa: E402
from roadguard.features.severity import CATEGORICAL, NUMERIC  # noqa: E402
from roadguard.geospatial.districts import load_districts, load_osm_roads  # noqa: E402
from roadguard.geospatial.road_network import network_features_by_caza  # noqa: E402
from roadguard.ingestion.download import latest_download  # noqa: E402
from roadguard.models.risk.baselines import NegativeBinomialGLM  # noqa: E402
from roadguard.periods import WEEK, load_window  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_severity  # noqa: E402

YEARS = 4.0  # 2016-2019
TEST_START = "2019-01-01"
SHAP_N = 1000
ROAD_VARS = {
    "share_motorway_trunk": "share of road km that is motorway or trunk",
    "share_primary": "share that is primary road",
    "share_secondary_tertiary": "share that is secondary or tertiary",
    "junctions_per_road_km": "junctions (3+ road ends) per road km",
    "road_density_km_per_km2": "road km per km2 of district",
    "maxspeed_tagged_share": "share of road km with a speed-limit tag",
    "share_bridge_tunnel": "share on bridges or in tunnels",
}
MODEL_VARS = ["share_motorway_trunk", "share_primary", "junctions_per_road_km",
              "road_density_km_per_km2"]
FIG = REPO_ROOT / "reports" / "figures" / "analytics"


def choropleth(g: gpd.GeoDataFrame, col: str, title: str, path: Path, cmap="OrRd",
               categorical: bool = False, colors: dict | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 7.5))
    if categorical:
        for label, color in colors.items():
            sub = g[g[col] == label]
            if len(sub):
                sub.plot(ax=ax, color=color, edgecolor="white", linewidth=0.6, label=label)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for lab, c in colors.items()
                   if (g[col] == lab).any()]
        ax.legend(handles, [lab for lab in colors if (g[col] == lab).any()], loc="lower right",
                  fontsize=8, frameon=False)
    else:
        g.plot(column=col, ax=ax, cmap=cmap, legend=True, edgecolor="white", linewidth=0.6,
               legend_kwds={"shrink": 0.6})
    for _, r in g.iterrows():
        p = r.geometry.representative_point()
        ax.annotate(r["caza"], (p.x, p.y), fontsize=5.5, ha="center", color="#222")
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def risk_irr() -> dict:
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    panel = pd.read_parquet(proc / "district_week.parquet")
    feats = feature_columns()
    m = NegativeBinomialGLM(feats).fit(panel[panel["week"] + WEEK <= pd.Timestamp("2020-01-01")])
    params, bse = m.result_.params, m.result_.bse
    out = {}
    for i, f in enumerate(feats):
        b, s = float(params[1 + i]), float(bse[1 + i])
        out[f] = {"irr_per_sd": float(np.exp(b)), "ci95": [float(np.exp(b - 1.96 * s)),
                                                           float(np.exp(b + 1.96 * s))]}
    return out


def severity_shap() -> tuple[dict, pd.DataFrame]:
    # District analytics stay on the stable 2016-2019 window (rates per year would mix
    # two reporting levels otherwise); use the classic severity settings.
    window = load_window("classic")
    name = train_severity.out_name("severity_fatal_vs_injury", window)
    res = json.loads((REPO_ROOT / "reports" / "experiments" /
                      f"{name}.json").read_text(encoding="utf-8"))
    lr, leaves, iters = (float(v) for v in re.findall(r"[\d.]+",
                                                      res["chosen"]["gradient_boosting"]))
    df = train_severity.load(window)
    train, test = df[df["posted_at"] < TEST_START], df[df["posted_at"] >= TEST_START]
    model = train_severity.boosting(lr, int(leaves), int(iters), NUMERIC)
    model.fit(train[NUMERIC + CATEGORICAL], train["fatal"])
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    xt = pd.DataFrame(pre.transform(test[NUMERIC + CATEGORICAL]), columns=NUMERIC + CATEGORICAL)
    # TreeSHAP mis-handles the model's native categorical splits (its values do not add up
    # to the model output), so use the model-agnostic permutation explainer on log-odds,
    # with 200 training crashes as background and 1,000 sampled 2019 crashes.
    def f(x):
        return clf.decision_function(np.asarray(x, dtype=float))

    xtr = pd.DataFrame(pre.transform(train[NUMERIC + CATEGORICAL]),
                       columns=NUMERIC + CATEGORICAL)
    bg = xtr.sample(200, random_state=0)
    sample = xt.sample(min(SHAP_N, len(xt)), random_state=1)
    explainer = shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=200),
                                          seed=0)
    exp = explainer(sample, silent=True)
    sv = exp.values
    gap = float(np.abs(sv.sum(axis=1) + exp.base_values - f(sample)).max())
    imp = pd.Series(np.abs(sv).mean(axis=0), index=xt.columns).sort_values(ascending=False)
    test = test.iloc[sample.index]
    sv_df = pd.DataFrame(sv, columns=xt.columns, index=test.index)
    by_cat = (sv_df["category_group"].groupby(test["category_group"]).mean()
              .sort_values(ascending=False))
    by_caza = sv_df["caza_code"].groupby(test["caza"]).mean().sort_values(ascending=False)
    by_hour = sv_df[["hour_sin", "hour_cos", "is_night"]].sum(axis=1).groupby(
        test["posted_at"].dt.hour // 3 * 3).mean()

    fig, ax = plt.subplots(figsize=(6, 5))
    top = imp.head(12)[::-1]
    ax.barh(top.index, top.values, color="#c0392b")
    ax.set_xlabel("mean |SHAP| (log-odds of fatal), 2019 crashes")
    ax.set_title("What drives the severity model", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "severity_shap_importance.png", dpi=160)
    plt.close(fig)
    return ({"mean_abs_shap": imp.round(4).to_dict(),
             "category_group_mean_shap": by_cat.round(3).to_dict(),
             "caza_mean_shap": by_caza.round(3).to_dict(),
             "post_hour_block_mean_shap": {f"{h:02d}-{h + 3:02d}h": round(float(v), 3)
                                           for h, v in by_hour.items()},
             "n_explained": int(len(test)), "additivity_gap": gap}, df)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    proc = REPO_ROOT / data_config()["paths"]["processed"]

    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))
    districts = districts.sort_values("caza_code").reset_index(drop=True)
    roads = load_osm_roads(Path(latest_download("osm_lebanon_2016")["path"]))
    net = network_features_by_caza(roads, districts)
    net.to_csv(proc / "caza_road_network_2016.csv", index=False)

    panel = pd.read_parquet(proc / "district_week.parquet")
    # rates are for 2016-2019 (YEARS); whole weeks only
    panel = panel[panel["week"] + WEEK <= pd.Timestamp("2020-01-01")]
    reports = panel.groupby("caza_code")[TARGET].sum().rename("reports")
    shap_res, crashes = severity_shap()
    cas = crashes.groupby("caza_code").agg(casualty_crashes=("fatal", "size"),
                                           fatal_crashes=("fatal", "sum"))
    d = net.set_index("caza_code").join(reports).join(cas).fillna(
        {"casualty_crashes": 0, "fatal_crashes": 0})
    d = d.loc[districts["caza_code"]]
    exposure = d["road_km"] / 100 * YEARS
    d["reports_per_100km_year"] = d["reports"] / exposure
    d["reports_per_100km_year_eb"] = eb_rate(d["reports"], exposure)
    d["fatal_share_raw"] = d["fatal_crashes"] / d["casualty_crashes"].where(
        d["casualty_crashes"] > 0)
    d["fatal_share_eb"] = eb_rate(d["fatal_crashes"], d["casualty_crashes"].clip(lower=1))

    w = queen_weights(districts)
    hot = {}
    for col in ("reports_per_100km_year_eb", "fatal_share_eb"):
        x = d[col].to_numpy()
        z, p = gi_star(x, w), gi_star_pvalues(x, w)
        d[f"gi_z_{col}"], d[f"gi_p_{col}"] = z, p
        d[f"gi_class_{col}"] = classify(z, p)
        hot[col] = {r.caza: {"z": round(float(r[f"gi_z_{col}"]), 2),
                             "p": round(float(r[f"gi_p_{col}"]), 4),
                             "class": r[f"gi_class_{col}"]} for _, r in d.iterrows()}

    # Cross-sectional association with road characteristics (n = 26).
    assoc = {}
    for target in ("reports_per_100km_year", "fatal_share_eb"):
        assoc[target] = {}
        for v in ROAD_VARS:
            rho, p = spearmanr(d[v], d[target], nan_policy="omit")
            assoc[target][v] = {"rho": round(float(rho), 3), "p": round(float(p), 4)}
    xs = d[MODEL_VARS]
    xs = (xs - xs.mean()) / xs.std()
    nb = sm.GLM(d["reports"].to_numpy(float), sm.add_constant(xs.to_numpy()),
                family=sm.families.NegativeBinomial(alpha=1.0),
                offset=np.log(exposure.to_numpy())).fit()
    # Re-estimate alpha by profile likelihood (statsmodels GLM keeps it fixed).
    alphas = np.linspace(0.05, 3, 60)
    ll = [sm.GLM(d["reports"].to_numpy(float), sm.add_constant(xs.to_numpy()),
                 family=sm.families.NegativeBinomial(alpha=a),
                 offset=np.log(exposure.to_numpy())).fit().llf for a in alphas]
    a_hat = float(alphas[int(np.argmax(ll))])
    nb = sm.GLM(d["reports"].to_numpy(float), sm.add_constant(xs.to_numpy()),
                family=sm.families.NegativeBinomial(alpha=a_hat),
                offset=np.log(exposure.to_numpy())).fit()
    ci = nb.conf_int()
    road_model = {"alpha": a_hat, "terms": {
        v: {"irr_per_sd": float(np.exp(nb.params[1 + i])),
            "ci95": [float(np.exp(ci[1 + i][0])), float(np.exp(ci[1 + i][1]))],
            "p": float(nb.pvalues[1 + i])} for i, v in enumerate(MODEL_VARS)}}

    risk = risk_irr()

    g = districts.merge(d.reset_index().drop(columns=["caza", "area_km2"]), on="caza_code")
    colors = {"hot spot (99%)": "#b2182b", "hot spot (95%)": "#ef8a62",
              "hot spot (90%)": "#fddbc7", "not significant": "#e0e0e0",
              "cold spot (90%)": "#d1e5f0", "cold spot (95%)": "#67a9cf",
              "cold spot (99%)": "#2166ac"}
    choropleth(g, "reports_per_100km_year_eb",
               "LOCR crash reports per 100 road km per year, 2016-2019",
               FIG / "reports_rate.png")
    choropleth(g, "gi_class_reports_per_100km_year_eb", "Gi* hot spots: crash report rate",
               FIG / "hotspots_reports_rate.png", categorical=True, colors=colors)
    choropleth(g, "fatal_share_eb", "Fatal share of casualty crashes (smoothed), 2016-2019",
               FIG / "fatal_share.png", cmap="Reds")
    choropleth(g, "gi_class_fatal_share_eb", "Gi* hot spots: fatal share",
               FIG / "hotspots_fatal_share.png", categorical=True, colors=colors)
    choropleth(g, "junctions_per_road_km", "Junctions per road km (OSM 2016)",
               FIG / "junction_density.png", cmap="Purples")

    table_cols = ["caza", "road_km", "reports", "reports_per_100km_year_eb",
                  "gi_class_reports_per_100km_year_eb", "casualty_crashes", "fatal_crashes",
                  "fatal_share_eb", "gi_class_fatal_share_eb", "junctions_per_road_km",
                  "share_motorway_trunk", "share_primary", "maxspeed_tagged_share"]
    d[table_cols].to_csv(proc / "caza_analytics.csv")
    res = {"districts": d[table_cols].reset_index().round(4).to_dict(orient="records"),
           "hotspots": hot, "road_association": assoc, "road_nb_model": road_model,
           "risk_model_irr": risk, "severity_shap": shap_res,
           "maxspeed_tagged_share_national": float(
               (d["maxspeed_tagged_share"] * d["road_km"]).sum() / d["road_km"].sum())}
    out = REPO_ROOT / "reports" / "research"
    (out / "analytics_districts.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "analytics_districts.md").write_text(render(res, d), encoding="utf-8")
    print(d[table_cols].sort_values("reports_per_100km_year_eb", ascending=False).to_string())
    return 0


def render(res: dict, d: pd.DataFrame) -> str:
    t = d.sort_values("reports_per_100km_year_eb", ascending=False)
    rows = "\n".join(
        f"| {r.caza} | {r.road_km:,.0f} | {int(r.reports):,} | "
        f"{r.reports_per_100km_year_eb:.1f} | {r.gi_class_reports_per_100km_year_eb} | "
        f"{int(r.casualty_crashes)} | {int(r.fatal_crashes)} | {r.fatal_share_eb:.1%} | "
        f"{r.gi_class_fatal_share_eb} | {r.junctions_per_road_km:.2f} |"
        for r in t.itertuples())
    assoc = "\n".join(
        f"| {ROAD_VARS[v]} | {res['road_association']['reports_per_100km_year'][v]['rho']:+.2f} "
        f"({res['road_association']['reports_per_100km_year'][v]['p']:.3f}) | "
        f"{res['road_association']['fatal_share_eb'][v]['rho']:+.2f} "
        f"({res['road_association']['fatal_share_eb'][v]['p']:.3f}) |" for v in ROAD_VARS)
    nb = res["road_nb_model"]
    nb_rows = "\n".join(
        f"| {ROAD_VARS[v]} | {t_['irr_per_sd']:.2f} | [{t_['ci95'][0]:.2f}, "
        f"{t_['ci95'][1]:.2f}] | {t_['p']:.3f} |" for v, t_ in nb["terms"].items())
    risk = "\n".join(
        f"| {f} | {v['irr_per_sd']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |"
        for f, v in res["risk_model_irr"].items())
    s = res["severity_shap"]
    shap_rows = "\n".join(f"| {f} | {v:.3f} |" for f, v in
                          list(s["mean_abs_shap"].items())[:12])
    cat_rows = "\n".join(f"| {k} | {v:+.3f} |" for k, v in
                         s["category_group_mean_shap"].items())
    hour_rows = "\n".join(f"| {k} | {v:+.3f} |" for k, v in
                          s["post_hour_block_mean_shap"].items())
    caza_rows = "\n".join(f"| {k} | {v:+.3f} |" for k, v in s["caza_mean_shap"].items())
    hot_r = [c for c, v in res["hotspots"]["reports_per_100km_year_eb"].items()
             if v["class"].startswith("hot")]
    cold_r = [c for c, v in res["hotspots"]["reports_per_100km_year_eb"].items()
              if v["class"].startswith("cold")]
    hot_f = [c for c, v in res["hotspots"]["fatal_share_eb"].items()
             if v["class"].startswith("hot")]
    cold_f = [c for c, v in res["hotspots"]["fatal_share_eb"].items()
              if v["class"].startswith("cold")]
    tagged = res["maxspeed_tagged_share_national"]
    return f"""# RoadGuard Analytics: district hot spots, road characteristics and model drivers

Generated by `pipelines/analytics_districts.py`. Crash data: LOCR reports posted
2016-2019, placed in the 26 cazas. Roads: OSM snapshot of 2016-01-01 (Geofabrik),
drivable classes only. Maps are in `reports/figures/analytics/`.

## How to read the rates

* **Report rate** = LOCR crash reports per 100 km of drivable road per year. Road length
  stands in for exposure because no traffic volume exists per caza.
* **Fatal share** = fatal crashes among casualty crashes (Task B population).
* Both are empirical-Bayes smoothed: cazas with few crashes are pulled toward the
  national rate, so a district with 3 crashes and 1 death does not top the list.
* LOCR comes from a news and traffic-alert feed, so rates measure **reported** crashes.
  Districts close to Beirut are likely better covered.

## Districts

| caza | road km | reports | reports / 100 km / yr | Gi* (report rate) | casualty crashes | fatal | fatal share | Gi* (fatal share) | junctions / road km |
|---|---|---|---|---|---|---|---|---|---|
{rows}

## Hot spots (Getis-Ord Gi*)

Gi* asks whether a caza **and its neighbours** together are higher (hot) or lower (cold)
than expected by chance. Queen contiguity; p-values from 9,999 conditional permutations.
With 26 districts, read 90% results as tentative.

* Report rate, hot spots: {", ".join(hot_r) or "none"}; cold spots: {", ".join(cold_r) or "none"}.
* Fatal share, hot spots: {", ".join(hot_f) or "none"}; cold spots: {", ".join(cold_f) or "none"}.

## Crash rates and road characteristics (26 cazas)

Spearman correlation (p-value). With 26 points, only |rho| above about 0.39 reaches
p < 0.05, and correlation across districts says nothing about individual roads.

| road characteristic | report rate | fatal share |
|---|---|---|
{assoc}

Negative binomial model of reports with road km x years as exposure (alpha
{nb['alpha']:.2f}). Ratios are per one standard deviation across cazas.

| term | rate ratio per SD | 95% CI | p |
|---|---|---|---|
{nb_rows}

Speed limits are tagged on only {tagged:.1%} of road km in the 2016 snapshot, too few to
use as a feature. Street lighting (`lit`) is not in the Geofabrik free shapefiles, so it
is not measured.

## Task A risk model: what moves the weekly forecast

Negative binomial model of caza-week counts fit on 2016-2019, standardised features
(history counts as log1p). A ratio above 1 means more crashes per one SD of the feature.

| feature | rate ratio per SD | 95% CI |
|---|---|---|
{risk}

## Task B severity model: SHAP on 2019 crashes

Gradient boosting (settings from `severity_fatal_vs_injury_classic.md`) trained on 2016-2018 and
explained with permutation SHAP on {s['n_explained']:,} randomly drawn crashes from 2019
(the values add up to the model output within {s['additivity_gap']:.4f}). Values are in
log-odds of a fatal outcome; TreeSHAP was not used because it mis-handles the model's
categorical splits.

| feature | mean abs SHAP |
|---|---|
{shap_rows}

Average contribution of the crash category:

| category group | mean SHAP |
|---|---|
{cat_rows}

Average contribution of the post hour (hour terms and night flag), by 3-hour block:

| post time | mean SHAP |
|---|---|
{hour_rows}

Average contribution of the caza itself:

| caza | mean SHAP |
|---|---|
{caza_rows}

## Caveats

* Rates use road length, not traffic, as exposure; a caza with heavy traffic on few roads
  looks riskier than it is per trip.
* Places, not crash points, are geocoded in LOCR, so this analysis stays at caza level.
* Road features are from 2016 only; roads built later are missing.
"""


if __name__ == "__main__":
    sys.exit(main())
