"""Ask RoadGuard: a rule-based question router over the model artifacts.

No language model is involved. A question is matched to one of a fixed set of analyses by
keywords (or a district name); each analysis returns a short answer, a table, the steps it
took and the districts to highlight on the map. Every number comes from the artifacts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from roadguard.ingestion.locr import CAZA_CODES
from roadguard.serving import response, risk
from roadguard.serving.severity import CATEGORY_LABELS
from roadguard.serving.store import ArtifactStore


@dataclass
class Answer:
    title: str
    text: str
    table: pd.DataFrame | None = None
    steps: list[str] = field(default_factory=list)
    highlight: dict[str, float] = field(default_factory=dict)  # caza_code -> value
    measure: str = ""


SUGGESTED = {
    "rate": "Which districts have the most crash reports per km of road?",
    "fatal": "Where are casualty crashes most often fatal?",
    "places": "Which towns had the most crash reports in 2019?",
    "forecast": "Which districts are expected to have the most crashes next week?",
    "coverage": "Which districts are hardest for ambulances to reach in 15 minutes?",
    "drivers": "What makes a crash more likely to be fatal?",
    "relocate": "How much would relocating ambulance bases help?",
}
KEYWORDS = {
    "rate": ["per km", "road km", "rate", "dangerous", "most crash", "crash rate", "busiest",
             "hot spot", "hotspot"],
    "fatal": ["fatal", "deadly", "die", "death", "kill", "lethal", "severe"],
    "places": ["town", "village", "place", "location", "where exactly", "neighbourhood"],
    "forecast": ["next week", "forecast", "expected", "predict", "coming week", "likely"],
    "coverage": ["reach", "coverage", "15 min", "ambulance", "response time", "far"],
    "drivers": ["why", "factor", "cause", "makes", "driver", "explain", "what increases"],
    "relocate": ["relocat", "move", "optimi", "better place", "new base", "improve"],
}
_NAMES = {v.lower(): k for k, v in CAZA_CODES.items()}


def find_caza(question: str) -> str | None:
    q = question.lower()
    for name, code in sorted(_NAMES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(name)}\b", q):
            return code
    return None


def route(question: str) -> str:
    """Pick the analysis for a question: an exact suggestion, a district, then keywords."""
    for key, text in SUGGESTED.items():
        if question.strip().lower() == text.lower():
            return key
    q = question.lower()
    scores = {k: sum(w in q for w in ws) for k, ws in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    if find_caza(question) and scores[best] <= 1 and best not in ("forecast", "coverage"):
        return "district"
    if scores[best] == 0:
        return "district" if find_caza(question) else "help"
    return best


def answer(s: ArtifactStore, question: str) -> Answer:
    key = route(question)
    if key in ("forecast", "coverage") and find_caza(question):
        return district(s, find_caza(question))
    return {"rate": rate, "fatal": fatal, "places": places, "forecast": forecast,
            "coverage": coverage, "drivers": drivers, "relocate": relocate,
            "district": lambda st: district(st, find_caza(question)),
            "help": help_}[key](s)


def rate(s: ArtifactStore) -> Answer:
    d = s.district_table.sort_values("reports_per_100km_year_eb", ascending=False)
    top = d.head(5)
    t = top[["caza", "reports_per_100km_year_eb", "reports", "road_km",
             "gi_class_reports_per_100km_year_eb"]].rename(columns={
                 "caza": "District", "reports_per_100km_year_eb": "Reports / 100 road km / yr",
                 "reports": "Reports 2016-19", "road_km": "Road km",
                 "gi_class_reports_per_100km_year_eb": "Hot-spot test"})
    return Answer(
        "Crash reports per km of road",
        f"**{top.iloc[0]['caza']}** has the highest rate, about "
        f"{top.iloc[0]['reports_per_100km_year_eb']:.0f} reports per 100 km of road per year, "
        f"followed by {', '.join(top['caza'].iloc[1:4])}. Busy urban districts around Beirut "
        "lead; part of that is that LOCR covers them best.", t.round(1),
        ["Counted LOCR crash reports per district, 2016-2019, duplicates removed.",
         "Divided by road length from OSM 2016 as exposure (no traffic counts exist).",
         "Smoothed toward the national rate where counts are small (empirical Bayes).",
         "Tested for clustering with Getis-Ord Gi* (9,999 permutations)."],
        dict(zip(d["caza_code"], d["reports_per_100km_year_eb"], strict=True)),
        "reports per 100 road km per year")


def fatal(s: ArtifactStore) -> Answer:
    d = s.district_table.sort_values("fatal_share_eb", ascending=False)
    top = d.head(5)
    t = top[["caza", "fatal_share_eb", "fatal_crashes", "casualty_crashes",
             "gi_class_fatal_share_eb"]].rename(columns={
                 "caza": "District", "fatal_share_eb": "Fatal share",
                 "fatal_crashes": "Fatal", "casualty_crashes": "Casualty crashes",
                 "gi_class_fatal_share_eb": "Hot-spot test"})
    t["Fatal share"] = (t["Fatal share"] * 100).round(1).astype(str) + "%"
    return Answer(
        "Where casualty crashes turn fatal",
        f"A casualty crash in **{top.iloc[0]['caza']}** is the most likely to be fatal "
        f"({top.iloc[0]['fatal_share_eb']:.0%}), then {', '.join(top['caza'].iloc[1:4])}. "
        "Rural districts in the north-east and south-east see fewer crashes, but deadlier "
        "ones.", t,
        ["Took LOCR crashes that injured or killed someone, 2016-2019.",
         "Computed the share that killed someone, per district.",
         "Shrunk small districts toward the national share (empirical Bayes).",
         "Ran the Gi* hot-spot test on the smoothed shares."],
        dict(zip(d["caza_code"], d["fatal_share_eb"], strict=True)), "fatal share")


def places(s: ArtifactStore) -> Answer:
    p = s.places
    p = p[p["year"] == p["year"].max()]
    top = p.sort_values("reports", ascending=False).head(10)
    t = top[["name", "caza", "reports", "casualty", "fatal"]].rename(columns={
        "name": "Place", "caza": "District", "reports": "Reports", "casualty": "Casualty",
        "fatal": "Fatal"})
    by = p.groupby("caza_code")["reports"].sum()
    return Answer(
        f"Most-reported places, {int(p['year'].max())}",
        f"**{top.iloc[0]['name']}** ({top.iloc[0]['caza']}) had the most reports in "
        f"{int(p['year'].max())}: {int(top.iloc[0]['reports'])}. The top ten are mostly on the "
        "coastal and Matn corridors.", t,
        ["Took LOCR reports for the year, exact duplicate texts removed.",
         "Grouped them by the gazetteer place each report names.",
         "Ranked places by number of reports (a place is a town or neighbourhood, not a "
         "road segment)."],
        by.to_dict(), "reports in the year")


def forecast(s: ArtifactStore) -> Answer:
    week = max(risk.weeks(s))
    f = risk.forecast_week(s, week)
    top = f.head(5)
    t = top[["caza", "expected_reports", "interval80_low", "interval80_high",
             "observed_reports"]].rename(columns={
                 "caza": "District", "expected_reports": "Expected", "interval80_low": "80% low",
                 "interval80_high": "80% high", "observed_reports": "Observed"}).round(1)
    return Answer(
        f"Forecast for the week of {week:%d %b %Y}",
        f"The model expects the most crash reports in **{top.iloc[0]['caza']}** "
        f"({top.iloc[0]['expected_reports']:.1f}, likely {top.iloc[0]['interval80_low']:.0f}-"
        f"{top.iloc[0]['interval80_high']:.0f}). This is the last week of the 2019 test year, "
        "the latest week the data allow; it is shown with what was then observed.", t,
        ["Built last week's counts, 4-, 13- and 52-week averages and the season for each "
         "district.",
         "Applied the negative binomial model trained on 2016-2018.",
         "Took the 10th and 90th percentiles of the negative binomial as the 80% range."],
        dict(zip(f["caza_code"], f["expected_reports"], strict=True)), "expected reports")


def coverage(s: ArtifactStore) -> Answer:
    c = response.coverage_by_caza(s, "current").sort_values("within_15_min")
    top = c.head(6)
    t = top[["caza", "within_15_min", "mean_minutes", "expected_fatal_crashes"]].rename(
        columns={"caza": "District", "within_15_min": "Within 15 min",
                 "mean_minutes": "Mean drive (min)",
                 "expected_fatal_crashes": "Expected fatal crashes / yr"})
    t["Within 15 min"] = (t["Within 15 min"] * 100).round(0).astype(int).astype(str) + "%"
    return Answer(
        "Hardest districts to reach",
        f"With the stations mapped in OpenStreetMap, only {top.iloc[0]['within_15_min']:.0%} of "
        f"serious-crash demand in **{top.iloc[0]['caza']}** is within a 15-minute drive, then "
        f"{', '.join(top['caza'].iloc[1:4])}. OSM is missing stations (the Red Cross reports "
        "47 centres), so this overstates the gap.", t.round(1),
        ["Weighted each LOCR crash place by its casualty and fatal crashes.",
         "Computed shortest drive times on the OSM 2026 road graph at fixed speeds.",
         "Took the nearest mapped station for each place and the share within 15 minutes."],
        dict(zip(c["caza_code"], c["within_15_min"], strict=True)), "demand within 15 min")


def drivers(s: ArtifactStore) -> Answer:
    shap = s.analytics_report["severity_shap"]
    cat = pd.Series(shap["category_group_mean_shap"]).rename(index=CATEGORY_LABELS)
    cat = cat.sort_values(ascending=False)
    t = pd.DataFrame({"Crash type": cat.index, "Average effect (log-odds)": cat.values.round(2)})
    hours = pd.Series(shap["post_hour_block_mean_shap"]).sort_values(ascending=False)
    return Answer(
        "What raises the chance of a fatal outcome",
        f"Crash type matters most: **{cat.index[0].lower()}** and "
        f"**{cat.index[1].lower()}** crashes are the most often fatal. Reports posted "
        f"{hours.index[0]} are riskier, as are the Bekaa and the North. Open the *Model "
        "explainer* for every factor.", t,
        ["Trained a severity model on 2016-2018 casualty crashes.",
         "Explained its 2019 predictions with permutation SHAP values.",
         "Averaged the SHAP values by crash type, hour block and district."], {}, "")


def relocate(s: ArtifactStore) -> Answer:
    rows = []
    for p in response.plan_ids(s):
        c = response.coverage(s, p)
        rows.append({"Plan": p.replace("_", " "), "Bases": c["bases"],
                     "Within 8 min": f"{c['within_8_min']:.0%}",
                     "Within 15 min": f"{c['within_15_min']:.0%}",
                     "Mean drive (min)": round(c["mean_minutes"], 1)})
    cur, best = response.coverage(s, "current"), response.coverage(s, "relocate_pmedian")
    by = response.coverage_by_caza(s, "relocate_pmedian")
    return Answer(
        "What relocating bases would change",
        f"Moving the same {cur['bases']} bases to better sites raises serious-crash demand "
        f"within 15 minutes from **{cur['within_15_min']:.0%} to {best['within_15_min']:.0%}** "
        "and cuts the average drive. This is a planning estimate on free-flow speeds.",
        pd.DataFrame(rows),
        ["Placed candidate sites on an 8 km grid plus every mapped station.",
         "Solved p-median and maximal-coverage location models exactly (HiGHS MILP).",
         "Re-measured coverage of the same severity-weighted demand for each plan."],
        dict(zip(by["caza_code"], by["within_15_min"], strict=True)),
        "demand within 15 min, relocated plan")


def district(s: ArtifactStore, code: str | None) -> Answer:
    if code is None:
        return help_(s)
    d = s.district_table.set_index("caza_code").loc[code]
    week = max(risk.weeks(s))
    f = risk.forecast_week(s, week).set_index("caza_code").loc[code]
    cov = response.coverage_by_caza(s, "current").set_index("caza_code").loc[code]
    p = s.places[s.places["caza_code"] == code].groupby("name")["reports"].sum()
    rank = int(s.district_table["reports_per_100km_year_eb"].rank(ascending=False)[
        s.district_table["caza_code"] == code].iloc[0])
    t = pd.DataFrame({"Measure": [
        "Crash reports 2016-2019", "Reports per 100 road km per year (rank of 26)",
        "Fatal share of casualty crashes", "Hot-spot test (crash rate)",
        f"Forecast, week of {week:%d %b %Y}", "Serious-crash demand within 15 min",
        "Most-reported places"], "Value": [
        f"{int(d['reports']):,}", f"{d['reports_per_100km_year_eb']:.1f} (#{rank})",
        f"{d['fatal_share_eb']:.1%}", d["gi_class_reports_per_100km_year_eb"],
        f"{f['expected_reports']:.1f} expected", f"{cov['within_15_min']:.0%}",
        ", ".join(p.sort_values(ascending=False).head(3).index)]})
    return Answer(
        f"District profile: {d['caza']}",
        f"**{d['caza']}** ranks #{rank} of 26 for crash reports per km of road; "
        f"{d['fatal_share_eb']:.0%} of its casualty crashes were fatal, and "
        f"{cov['within_15_min']:.0%} of its serious-crash demand is within 15 minutes of a "
        "station mapped in OpenStreetMap."
        + (" OSM is missing many real centres (the Red Cross alone reports 47), so a figure "
           "this low points first to a gap in the map data, not necessarily on the ground."
           if cov["within_15_min"] < 0.3 else ""), t,
        ["Looked up the district in the analytics table (rates, hot-spot test).",
         "Ran the Task A forecast for the latest available week.",
         "Read its coverage under the current OSM-mapped stations.",
         "Listed its most-reported LOCR places."], {code: 1.0}, "selected district")


def help_(s: ArtifactStore) -> Answer:
    return Answer(
        "Questions I can answer",
        "I match questions to a fixed set of analyses of the RoadGuard data; I am not a "
        "chatbot. Try one of the suggestions, or name a district (for example *Tell me about "
        "Akkar*).",
        pd.DataFrame({"You can ask about": list(SUGGESTED.values())}), [], {}, "")
