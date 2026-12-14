"""RoadGuard Response: where should ambulances wait for road crashes?

    python pipelines/optimize_response.py

1. Drive-time graph from the OSM 2026-11-01 roads (fixed speeds by road class).
2. Demand points: LOCR places with casualty crashes in 2016-2019. Each place gets a share
   of its caza's 2019 crash forecast (Task A negative binomial, trained on 2016-2018), in
   proportion to its past casualty crashes. A severity weight multiplies that by the
   caza's smoothed fatal share (Task B population), i.e. expected fatal crashes.
3. Bases: ambulance, Red Cross and civil-defence stations mapped in OSM ("current"), and
   candidate sites (current bases, busy crash places, and one road node per 8 km cell).
4. Location models: p-median (minimise severity-weighted drive time) and maximal coverage
   within 8 and 15 minutes.
5. Dispatch simulation: one year of crash calls at the CAS (ISF) annual volume, and at
   three and ten times that, comparing current and optimised bases.

Writes reports/experiments/response_bases.{md,json} and maps under
reports/figures/response/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from roadguard.config import REPO_ROOT, data_config  # noqa: E402
from roadguard.features.district_week import feature_columns  # noqa: E402
from roadguard.geospatial.districts import load_districts, load_osm_roads  # noqa: E402
from roadguard.ingestion.cas import tidy_monthly  # noqa: E402
from roadguard.ingestion.download import latest_download  # noqa: E402
from roadguard.ingestion.ems import parse_overpass  # noqa: E402
from roadguard.ingestion.locr import CAZA_CODES  # noqa: E402
from roadguard.models.risk.baselines import NegativeBinomialGLM  # noqa: E402
from roadguard.optimization.dispatch import DispatchParams, sample_calls, simulate  # noqa: E402
from roadguard.optimization.location import mclp, p_median  # noqa: E402
from roadguard.optimization.network import SPEED_KMH, RoadGraph  # noqa: E402
from roadguard.periods import load_window  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_severity  # noqa: E402

STANDARDS = (8.0, 15.0)
LRC_CENTRES = 47  # Lebanese Red Cross EMS centres, as stated by the LRC in 2026
CONGESTED = 0.7  # sensitivity: all speeds x 0.7
GRID_M = 8000
TOP_PLACES = 400
REPS = 5
FIG = REPO_ROOT / "reports" / "figures" / "response"


def forecast_2019_by_caza() -> pd.Series:
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    panel = pd.read_parquet(proc / "district_week.parquet")
    m = NegativeBinomialGLM(feature_columns()).fit(panel[panel["week"] < "2019-01-01"])
    test = panel[(panel["week"] >= "2019-01-01") & (panel["week"] < "2020-01-01")]
    mu, _ = m.predict(test)
    return pd.Series(mu, index=test.index).groupby(test["caza_code"]).sum()


def demand_points() -> tuple[pd.DataFrame, np.ndarray]:
    # Response planning stays on the stable 2016-2019 window (see configs/model.yaml).
    crashes = train_severity.load(load_window("classic"))
    proc = REPO_ROOT / data_config()["paths"]["processed"]
    fatal = pd.read_csv(proc / "caza_analytics.csv", dtype={"caza_code": str}).set_index(
        "caza_code")["fatal_share_eb"]
    pl = (crashes.dropna(subset=["lon_loc", "lat_loc"])
          .groupby(["id_loc", "caza_code"])
          .agg(lon=("lon_loc", "first"), lat=("lat_loc", "first"), crashes=("fatal", "size"),
               name=("name_loc", "first"))
          .reset_index())
    pl["share_in_caza"] = pl["crashes"] / pl.groupby("caza_code")["crashes"].transform("sum")
    fc = forecast_2019_by_caza()
    pl["risk_weight"] = pl["share_in_caza"] * pl["caza_code"].map(fc)
    pl["severity_weight"] = pl["risk_weight"] * pl["caza_code"].map(fatal)
    hours = crashes["posted_at"].dt.hour.value_counts().reindex(range(24), fill_value=0)
    return pl, hours.to_numpy(float)


def grid_nodes(g: RoadGraph) -> np.ndarray:
    xy = g.xy[g.main]
    cell = np.floor(xy / GRID_M).astype(int)
    centre = (cell + 0.5) * GRID_M
    d = np.hypot(*(xy - centre).T)
    df = pd.DataFrame({"cx": cell[:, 0], "cy": cell[:, 1], "d": d, "node": g.main})
    return df.loc[df.groupby(["cx", "cy"])["d"].idxmin(), "node"].to_numpy()


def static_metrics(t: np.ndarray, sites: np.ndarray, w: dict[str, np.ndarray],
                   factor: float = 1.0) -> dict:
    best = t[sites].min(axis=0) / factor
    out = {}
    for name, wt in w.items():
        wt = wt / wt.sum()
        finite = np.where(np.isfinite(best), best, 240.0)
        order = np.argsort(finite)
        cum = np.cumsum(wt[order])
        out[name] = {f"within_{int(s)}_min": float(wt[best <= s].sum()) for s in STANDARDS}
        out[name]["mean_min"] = float((wt * finite).sum())
        out[name]["p90_min"] = float(finite[order][np.searchsorted(cum, 0.9)])
    return out


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    roads = load_osm_roads(Path(latest_download("osm_lebanon_2026")["path"]))
    g = RoadGraph(roads)
    print("graph nodes (main component):", g.n_nodes)

    bases, hospitals = parse_overpass(Path(latest_download("osm_ems_overpass")["path"]))
    pl, hour_profile = demand_points()
    pl["node"], pl["snap_m"] = g.snap(pl["lon"].to_numpy(), pl["lat"].to_numpy())
    bases["node"], bases["snap_m"] = g.snap(bases["lon"].to_numpy(), bases["lat"].to_numpy())
    hospitals["node"], hospitals["snap_m"] = g.snap(hospitals["lon"].to_numpy(),
                                                    hospitals["lat"].to_numpy())
    pl = pl[pl["snap_m"] < 2000].reset_index(drop=True)
    bases = bases[bases["snap_m"] < 2000].reset_index(drop=True)
    hospitals = hospitals[hospitals["snap_m"] < 2000].reset_index(drop=True)
    w = {"risk": pl["risk_weight"].to_numpy(), "severity": pl["severity_weight"].to_numpy()}

    top = pl.nlargest(TOP_PLACES, "severity_weight")["node"].to_numpy()
    cand_nodes = np.unique(np.r_[bases["node"].to_numpy(), top, grid_nodes(g)])
    current = np.searchsorted(cand_nodes, bases["node"].to_numpy())
    current = np.unique(current)
    print("candidates:", len(cand_nodes), "current bases:", len(current))
    t = g.times(cand_nodes, pl["node"].to_numpy())
    th = g.times(hospitals["node"].to_numpy(), np.r_[pl["node"].to_numpy(), cand_nodes])
    d2h = th[:, :len(pl)]
    nearest_h = d2h.argmin(axis=0)
    h2c = th[:, len(pl):]

    n_cur = len(current)
    sev = w["severity"]
    plans = {
        f"current OSM-mapped bases ({n_cur})": current,
        f"p-median, {n_cur} bases": p_median(t, sev, n_cur),
        f"max coverage 15 min, {n_cur} bases": mclp(t <= 15, sev, n_cur),
        f"current + {LRC_CENTRES - n_cur} new (max coverage 15 min)":
            mclp(t <= 15, sev, LRC_CENTRES, fixed=current),
        f"p-median, {LRC_CENTRES} bases": p_median(t, sev, LRC_CENTRES),
    }
    res: dict = {"assumptions": {
        "speed_kmh": SPEED_KMH, "congested_factor": CONGESTED, "grid_m": GRID_M,
        "dispatch": DispatchParams().__dict__, "lrc_centres": LRC_CENTRES},
        "counts": {"demand_places": int(len(pl)), "candidates": int(len(cand_nodes)),
                   "bases_by_provider": bases["provider"].value_counts().to_dict(),
                   "hospitals": int(len(hospitals)), "graph_nodes": int(g.n_nodes)},
        "static": {}, "static_congested": {}, "coverage_curve": {}, "simulation": {}}
    for name, sites in plans.items():
        res["static"][name] = static_metrics(t, sites, w)
        res["static_congested"][name] = static_metrics(t, sites, w, CONGESTED)

    for s in STANDARDS:
        res["coverage_curve"][f"{int(s)}_min"] = {}
        for p in (10, 20, 30, 47, 60, 80):
            sites = mclp(t <= s, sev, p)
            res["coverage_curve"][f"{int(s)}_min"][p] = static_metrics(
                t, sites, w)["severity"][f"within_{int(s)}_min"]

    cas = tidy_monthly(Path(latest_download("cas_car_accidents")["path"]))
    yr = cas[(cas["period_start"] >= "2016-01-01") & (cas["period_start"] < "2019-01-01")]
    annual = int(round(yr["accidents"].sum() / 3))
    res["counts"]["annual_calls_cas_2016_2018"] = annual
    sim_plans = [k for k in plans if not k.startswith("max coverage")]
    for load in (1, 3, 10):
        for name in sim_plans:
            sites = plans[name]
            runs = []
            for _ in range(REPS):
                tc, where = sample_calls(annual * load, sev + 1e-12, hour_profile, 365, rng)
                out = simulate(tc, where, t[sites], d2h.min(axis=0), nearest_h,
                               h2c[:, sites], DispatchParams())
                r = out["response_min"]
                runs.append([np.median(r), np.percentile(r, 90), (r <= 8).mean(),
                             (r <= 15).mean(), out["waited"].mean(), out["utilisation"].mean()])
            m = np.mean(runs, axis=0)
            res["simulation"][f"x{load} | {name}"] = dict(zip(
                ["median_min", "p90_min", "within_8_min", "within_15_min", "queued_share",
                 "mean_utilisation"], map(float, m), strict=True))

    draw_map(pl, cand_nodes, g, plans, bases, sev)
    export_artifacts(res, pl, cand_nodes, current, g, plans, bases, t, d2h, nearest_h, h2c,
                     hour_profile)
    out = REPO_ROOT / "reports" / "experiments"
    (out / "response_bases.json").write_text(json.dumps(res, indent=2, default=str),
                                             encoding="utf-8")
    (out / "response_bases.md").write_text(render(res), encoding="utf-8")
    for k, v in res["static"].items():
        print(k, {a: round(b, 3) for a, b in v["severity"].items()})
    for k, v in res["simulation"].items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    return 0


PLAN_IDS = ["current", "relocate_pmedian", "relocate_max_coverage", "expand_to_lrc",
            "redesign_pmedian"]


def export_artifacts(res, pl, cand_nodes, current, g, plans, bases, t, d2h, nearest_h, h2c,
                     hour_profile) -> None:
    """Matrices, plans and demand for the API and dashboard (models/response/)."""
    import subprocess
    from datetime import UTC, datetime

    from pyproj import Transformer

    from roadguard.serving.store import models_dir

    out = models_dir() / "response"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "matrices.npz", base_to_demand=t.astype(np.float32),
                        demand_to_hospital=d2h.min(axis=0).astype(np.float32),
                        nearest_hospital=nearest_h, hospital_to_candidate=h2c.astype(np.float32),
                        hour_profile=hour_profile)
    lon, lat = Transformer.from_crs(32636, 4326, always_xy=True).transform(
        g.xy[cand_nodes, 0], g.xy[cand_nodes, 1])
    by_node = bases.drop_duplicates("node").set_index("node")
    cands = [{"lon": float(x), "lat": float(y),
              "name": str(by_node["name"].get(n, "")) if n in by_node.index else "",
              "provider": str(by_node["provider"].get(n, "")) if n in by_node.index
              else "candidate site"} for x, y, n in zip(lon, lat, cand_nodes, strict=True)]
    labels = list(plans)
    plan_json = {pid: {"label": lab, "sites": [int(i) for i in plans[lab]],
                       "coverage": res["static"][lab]["severity"]}
                 for pid, lab in zip(PLAN_IDS, labels, strict=True)}
    (out / "plans.json").write_text(json.dumps({"candidates": cands, "plans": plan_json},
                                               ensure_ascii=False), encoding="utf-8")
    pl[["id_loc", "name", "caza_code", "lon", "lat", "crashes", "risk_weight",
        "severity_weight"]].assign(caza=lambda d: d["caza_code"].map(CAZA_CODES)).to_parquet(
        out / "demand.parquet", index=False)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, cwd=REPO_ROOT).stdout.strip()
    meta = {"name": "response", "version": f"{datetime.now(UTC):%Y%m%d}-{sha}",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "description": "Ambulance base plans, drive-time matrices and crash demand",
            "road_network": "OSM Lebanon 2026-11-01", "assumptions": res["assumptions"],
            "counts": res["counts"], "report": "reports/experiments/response_bases.md"}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str),
                                       encoding="utf-8")


def draw_map(pl, cand_nodes, g, plans, bases, sev) -> None:
    from pyproj import Transformer

    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))
    tr = Transformer.from_crs(32636, 4326, always_xy=True)
    keys = list(plans)
    show = [keys[0], keys[1], keys[3]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.5))
    for ax, name in zip(axes, show, strict=True):
        districts.plot(ax=ax, color="#f2f2f2", edgecolor="white", linewidth=0.6)
        ax.scatter(pl["lon"], pl["lat"], s=2 + 400 * sev / sev.max(), color="#c0392b",
                   alpha=0.35, linewidths=0, label="crash demand (severity-weighted)")
        xy = g.xy[cand_nodes[plans[name]]]
        lon, lat = tr.transform(xy[:, 0], xy[:, 1])
        is_cur = np.isin(plans[name], plans[keys[0]])
        ax.scatter(np.asarray(lon)[is_cur], np.asarray(lat)[is_cur], marker="^", s=40,
                   color="#1f4e79", label="current base")
        ax.scatter(np.asarray(lon)[~is_cur], np.asarray(lat)[~is_cur], marker="^", s=40,
                   color="#27ae60", label="new or moved base")
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    axes[0].legend(loc="lower left", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "bases_current_vs_optimised.png", dpi=150)
    plt.close(fig)


def render(res: dict) -> str:
    def static_table(key: str) -> str:
        rows = ["| plan | within 8 min | within 15 min | mean min | 90th pct min "
                "| within 15 min (risk weight) |", "|---|---|---|---|---|---|"]
        for name, m in res[key].items():
            s, r = m["severity"], m["risk"]
            rows.append(f"| {name} | {s['within_8_min']:.1%} | {s['within_15_min']:.1%} | "
                        f"{s['mean_min']:.1f} | {s['p90_min']:.1f} | {r['within_15_min']:.1%} |")
        return "\n".join(rows)

    curve = ["| bases | within 8 min | within 15 min |", "|---|---|---|"]
    for p in res["coverage_curve"]["8_min"]:
        curve.append(f"| {p} | {res['coverage_curve']['8_min'][p]:.1%} | "
                     f"{res['coverage_curve']['15_min'][p]:.1%} |")
    sim = ["| calls per year | plan | median min | 90th pct min | within 8 min "
           "| within 15 min | calls queued | unit utilisation |",
           "|---|---|---|---|---|---|---|---|"]
    annual = res["counts"]["annual_calls_cas_2016_2018"]
    for key, m in res["simulation"].items():
        load, name = key.split(" | ")
        sim.append(f"| {annual * int(load[1:]):,} | {name} | {m['median_min']:.1f} | "
                   f"{m['p90_min']:.1f} | {m['within_8_min']:.1%} | {m['within_15_min']:.1%} | "
                   f"{m['queued_share']:.1%} | {m['mean_utilisation']:.1%} |")
    c = res["counts"]
    a = res["assumptions"]
    speeds = ", ".join(f"{k} {v}" for k, v in a["speed_kmh"].items())
    d = a["dispatch"]
    prov = ", ".join(f"{k} {v}" for k, v in c["bases_by_provider"].items())
    return f"""# RoadGuard Response: ambulance bases for road-crash demand

Generated by `pipelines/optimize_response.py`. Separate from the risk (Task A) and
severity (Task B) models, which only supply the demand weights.

## Inputs

* **Road graph**: OSM Lebanon 2026-11-01, drivable classes, {c['graph_nodes']:,} nodes in
  the main connected network.
* **Current bases**: stations mapped in OSM ({prov}). The Lebanese Red Cross alone runs
  {a['lrc_centres']} EMS centres, so OSM shows only part of the real network; "current"
  here means "currently mapped", not the actual deployment.
* **Hospitals**: {c['hospitals']} OSM hospitals not tagged `emergency=no`.
* **Demand**: {c['demand_places']:,} LOCR places with casualty crashes in 2016-2019. Each
  place carries its share of the caza's 2019 crash forecast (Task A model) and, for the
  severity weight, that times the caza's smoothed fatal share (Task B population).
* **Candidates**: {c['candidates']} sites (current bases, the {TOP_PLACES} heaviest crash
  places, and one road node per {a['grid_m'] // 1000} km cell).

## Assumptions

* Ambulance speeds (km/h): {speeds}. No live traffic; a sensitivity run multiplies all
  speeds by {a['congested_factor']}.
* Ambulances may use one-way streets in both directions. Coverage counts drive time only.
* Simulation: {d['units_per_base']} ambulance per base, {d['dispatch_delay_min']:.0f} min
  dispatch delay, {d['on_scene_min']:.0f} min on scene, transport to the nearest hospital,
  {d['handover_min']:.0f} min handover, return to base. Calls follow the demand weights and
  the LOCR hour-of-day profile. Volume is the CAS (ISF) average of {annual:,} injury
  crashes per year in 2016-2018, and three times that (crashes are only part of the
  ambulance workload), and ten times as a stress test. {REPS} replications each.

## Coverage with the free-flow speeds (severity-weighted demand)

{static_table('static')}

## Same plans with congested speeds (x{a['congested_factor']})

{static_table('static_congested')}

## How coverage grows with the number of bases (max coverage, severity weight)

{chr(10).join(curve)}

## Dispatch simulation (response = call to arrival, includes dispatch delay)

{chr(10).join(sim)}

## Caveats

* Demand points are LOCR place centroids, so crash locations are approximate and
  reporting is denser near Beirut.
* Current bases come from OSM and miss many real stations. Treat the gains as "what a
  planner would gain over the mapped network", and rerun with the official LRC and Civil
  Defense station lists when they are available.
* p-median is solved heuristically (greedy plus vertex substitution); maximal coverage is
  solved exactly with HiGHS.
"""


if __name__ == "__main__":
    sys.exit(main())
