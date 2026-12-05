"""Profile the LOCR crash reports and compare them with CAS/ISF national totals.

    python pipelines/profile_locr.py

Reads the immutable raw files recorded in ``data/raw/MANIFEST.json`` and writes
``reports/research/locr_profile.md`` and ``reports/research/locr_profile.json``.
Every number in the report is computed here from the downloaded files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT, data_config
from roadguard.ingestion.cas import tidy_monthly
from roadguard.ingestion.locr import CAZA_CODES, enrich, read_locr_zip

STABLE_YEARS = (2016, 2019)  # years where the main source (tmclebanon) posts > 2,000/yr


def latest_manifest_entry(source: str) -> dict:
    manifest = REPO_ROOT / data_config()["paths"]["manifest"]
    entries = [e for e in json.loads(manifest.read_text()) if e["source"] == source]
    if not entries:
        raise SystemExit(f"No {source} download in {manifest}. Run pipelines/ingest.py first.")
    return entries[-1]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def clock_lag_minutes(df: pd.DataFrame) -> pd.Series:
    """Minutes from the crash time stated in the text to the post time (same-day assumption)."""
    has = df["text_clock"].notna() & df["posted_at"].notna()
    clock = pd.to_timedelta(df.loc[has, "text_clock"] + ":00")
    posted = df.loc[has, "posted_at"]
    posted_tod = posted - posted.dt.normalize()
    return ((posted_tod - clock).dt.total_seconds() / 60) % 1440


def profile(df: pd.DataFrame, cas: pd.DataFrame) -> dict:
    n = len(df)
    p: dict = {"records": n}
    p["unique_ids"] = int(df["id_acc"].nunique())
    p["duplicate_texts"] = int(df["text_acc"].duplicated().sum())
    p["posted_min"] = str(df["posted_at"].min())
    p["posted_max"] = str(df["posted_at"].max())
    p["unparsed_dates"] = int(df["posted_at"].isna().sum())
    year = df["posted_at"].dt.year
    p["by_year_source"] = pd.crosstab(df["source_acc"], year).to_dict()

    # Time
    p["share_post_timestamp_to_second"] = float(df["posted_at"].notna().mean())
    p["share_text_clock"] = float(df["text_clock"].notna().mean())
    lag = clock_lag_minutes(df)
    p["text_clock_lag_minutes"] = {
        "n": int(len(lag)),
        "median": float(lag.median()),
        "share_within_60": float((lag <= 60).mean()),
        "share_within_180": float((lag <= 180).mean()),
    }
    p["share_text_clock_by_source"] = df.groupby("source_acc")["text_clock"].apply(
        lambda s: float(s.notna().mean())).to_dict()

    # Location
    p["share_matched_place"] = float(df["lat_loc"].notna().mean())
    p["places_used"] = int(df["id_loc"].nunique())
    p["places_in_gazetteer"] = None  # filled by caller
    p["share_caza"] = float(df["caza"].notna().mean())
    p["share_mentions_road"] = float(df["mentions_road"].mean())
    p["share_mentions_highway"] = float(df["mentions_highway"].mean())
    top = df["id_loc"].value_counts()
    p["share_top10_places"] = float(top.head(10).sum() / n)
    p["events_per_place_median"] = float(top.median())

    # Severity
    p["share_fatal"] = float((df["victimnb_acc"] > 0).mean())
    p["share_injury"] = float((df["injurednb_acc"] > 0).mean())
    p["share_no_casualty"] = float(((df["victimnb_acc"] == 0) & (df["injurednb_acc"] == 0)).mean())
    p["total_killed"] = int(df["victimnb_acc"].sum())
    p["total_injured"] = int(df["injurednb_acc"].sum())
    p["share_injury_by_source"] = df.groupby("source_acc")["injurednb_acc"].apply(
        lambda s: float((s > 0).mean())).to_dict()
    p["share_type_not_detected"] = float((df["type_acc"] == "not detected").mean())
    p["share_category_other"] = float((df["category_acc"] == "Other").mean())

    # Sparsity of candidate forecasting units in the stable window
    lo, hi = STABLE_YEARS
    w = df[(year >= lo) & (year <= hi)]
    days = (pd.Timestamp(f"{hi}-12-31") - pd.Timestamp(f"{lo}-01-01")).days + 1
    weeks = days / 7
    caza_counts = w["caza"].value_counts().reindex(list(CAZA_CODES.values()), fill_value=0)
    place_counts = w["id_loc"].value_counts()
    n_places = int(df["id_loc"].nunique())
    daily = w.groupby([w["caza"], w["posted_at"].dt.floor("D")]).size()
    weekly = w.groupby([w["caza"], w["posted_at"].dt.to_period("W")]).size()
    p["sparsity"] = {
        "window": f"{lo}-{hi}",
        "events": int(len(w)),
        "caza_events_per_day_mean": float(caza_counts.sum() / 26 / days),
        "caza_day_share_nonzero": float(len(daily) / (26 * days)),
        "caza_week_share_nonzero": float(len(weekly) / (26 * weeks)),
        "place_events_per_year_median": float(
            place_counts.reindex(df["id_loc"].unique(), fill_value=0).median() / (hi - lo + 1)),
        "places": n_places,
    }
    p["caza_counts_window"] = caza_counts.to_dict()

    # CAS / ISF comparison (monthly overlap)
    locr_m = df.groupby(df["posted_at"].dt.to_period("M")).size()
    locr_m.index = locr_m.index.to_timestamp()
    both = cas.set_index("period_start").join(locr_m.rename("locr"), how="inner")
    both = both[both.index.year >= lo]
    p["cas_overlap_months"] = int(len(both))
    p["cas_monthly_corr_accidents"] = float(np.corrcoef(both["locr"], both["accidents"])[0, 1])
    cy = cas.groupby(cas["period_start"].dt.year)[["accidents", "injuries", "fatalities"]].sum()
    ly = df.groupby(year).agg(locr_reports=("id_acc", "size"),
                              locr_killed=("victimnb_acc", "sum"),
                              locr_injured=("injurednb_acc", "sum"))
    yearly = cy.join(ly, how="outer").astype("Int64").reset_index(names="year")
    p["yearly_vs_cas"] = [
        {k: (None if pd.isna(v) else int(v)) for k, v in r.items()}
        for r in yearly.to_dict(orient="records")
    ]
    full = yearly[(yearly["year"] >= lo) & (yearly["year"] <= 2018)]
    p["locr_share_of_isf_killed_2016_2018"] = float(
        full["locr_killed"].sum() / full["fatalities"].sum())
    return p


def render(p: dict, locr_entry: dict, cas_entry: dict) -> str:
    sp = p["sparsity"]
    lag = p["text_clock_lag_minutes"]
    by_year = pd.DataFrame(p["by_year_source"]).fillna(0).astype(int)
    by_year.index.name = "source"
    by_year = by_year.reset_index()
    caza = (pd.Series(p["caza_counts_window"]).rename("reports").rename_axis("caza")
            .reset_index().sort_values("reports", ascending=False))
    yv = pd.DataFrame(p["yearly_vs_cas"])
    yv = yv[yv["year"] >= 2015].astype("Int64").astype(object).where(lambda d: d.notna(), "–")
    srcs = list(p["share_text_clock_by_source"])
    by_source = pd.DataFrame({
        "source": srcs,
        "crash time in text": [pct(p["share_text_clock_by_source"][k]) for k in srcs],
        "injury > 0": [pct(p["share_injury_by_source"][k]) for k in srcs],
    })
    yv.columns = ["year", "ISF crashes", "ISF injured", "ISF killed",
                  "LOCR reports", "LOCR killed", "LOCR injured"]

    return f"""# LOCR data profile

Generated by `pipelines/profile_locr.py` from the raw files below. Every number is computed
from these files; nothing is estimated or filled in.

| File | SHA-256 | Retrieved (UTC) |
|---|---|---|
| `{Path(locr_entry['path']).name}` ({locr_entry['bytes']:,} bytes) | `{locr_entry['sha256'][:16]}…` | {locr_entry['retrieved_at']} |
| `{Path(cas_entry['path']).name}` ({cas_entry['bytes']:,} bytes) | `{cas_entry['sha256'][:16]}…` | {cas_entry['retrieved_at']} |

## Summary

* **{p['records']:,} crash reports**, posted **{p['posted_min'][:10]} to {p['posted_max'][:10]}**.
  {p['unique_ids']:,} unique ids; {p['duplicate_texts']:,} reports repeat an earlier text word for word.
* **Time.** Every row has a post timestamp to the second ({pct(p['share_post_timestamp_to_second'])}),
  but that is when the report was posted, not when the crash happened. The crash clock time is
  written in the text for **{pct(p['share_text_clock'])}** of reports. Where both exist, the post
  follows the stated crash time by a median of {lag['median']:.0f} minutes
  ({pct(lag['share_within_60'])} within an hour, {pct(lag['share_within_180'])} within 3 hours).
  So the post time is a usable **hour-of-day proxy** (±1–3 h), not an exact crash time.
* **Location.** {pct(p['share_matched_place'])} of reports point to a named place in the LOCR
  gazetteer ({p['places_used']:,} places used): a village, neighbourhood or landmark centroid,
  **not the crash point and not a road segment**. {pct(p['share_caza'])} map to one of Lebanon's
  26 cazas (districts) through the place's cadastral code. {pct(p['share_mentions_road'])} of
  texts name a road, bridge, tunnel or roundabout, and {pct(p['share_mentions_highway'])} name a
  highway (اوتوستراد), which a later text-to-OSM matcher could use for a subset.
* **Severity.** {pct(p['share_fatal'])} of reports record at least one death,
  {pct(p['share_injury'])} at least one injury, and {pct(p['share_no_casualty'])} record neither.
  Casualty counts were extracted from the text by the publisher; the rate varies a lot by source
  (see below), so "no casualty" partly means "not stated".
* **Crash type** is "not detected" for {pct(p['share_type_not_detected'])} and category is
  "Other" for {pct(p['share_category_other'])}.

## Reports per source and year (post date)

{md_table(by_year)}

Coverage is not stable: one Twitter account (`tmclebanon`) supplies most reports, and it posts
far less after 2020. The drop after 2020 is a reporting change, not a fall in crashes, so
**{STABLE_YEARS[0]}–{STABLE_YEARS[1]} is the usable training window** unless the source mix is
modelled explicitly.

## Share of reports with a stated crash time and with an injury, by source

{md_table(by_source)}

## Comparison with official totals (ISF via CAS)

CAS publishes monthly Internal Security Forces totals from January 2007 to **March 2019**
(the file is titled 2007-2019, but 2019 has only three months).

{md_table(yv)}

Monthly LOCR report counts and ISF crash counts correlate at
**r = {p['cas_monthly_corr_accidents']:.2f}** over {p['cas_overlap_months']} overlapping months
from {STABLE_YEARS[0]}. LOCR is close to the ISF total in volume for 2016–2018, but it counts
reports, and they include crashes with no injury and repeated posts, so it is not the same
population as the ISF series. LOCR records
{pct(p['locr_share_of_isf_killed_2016_2018'])} of the deaths ISF counted in 2016–2018, so it
under-reports fatal outcomes. "–" means CAS has no figure for that year.

## Sparsity of candidate forecasting units, {sp['window']} ({sp['events']:,} reports)

| Unit | Count | Activity |
|---|---|---|
| Caza (district) | 26 | mean {sp['caza_events_per_day_mean']:.2f} reports per caza-day; {pct(sp['caza_day_share_nonzero'])} of caza-days and {pct(sp['caza_week_share_nonzero'])} of caza-weeks have at least one |
| LOCR place | {sp['places']:,} | median place has {sp['place_events_per_year_median']:.2f} reports per year |
| Road segment | n/a | LOCR has no road geometry; segments would need text matching to OSM first |

### Reports per caza, {sp['window']}

{md_table(caza)}

## Decision for Task A (risk forecasting)

Forecast **per caza (district) per week**, with per-caza-day as a stretch target, trained on
{STABLE_YEARS[0]}–{STABLE_YEARS[1]} and with time features taken from the post hour (documented
as ±1–3 h). Per-road-segment forecasting is not supported by LOCR as published: there is no crash
coordinate or road id, and the median place sees well under one report a year. Segment-level work
becomes possible only for the subset whose text names a road that can be matched to OSM, or with
finer data from the GEOAI group. Place-level counts are still useful for hotspot ranking
(Task C), at place-centroid precision.

For Task B (severity), the fatal/injury/none split exists for every row, but labels depend on
what each source writes, so the source must be a feature or a stratification variable.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/research")
    args = ap.parse_args(argv)

    locr_entry = latest_manifest_entry("locr")
    cas_entry = latest_manifest_entry("cas_car_accidents")
    accidents, locations = read_locr_zip(Path(locr_entry["path"]))
    df = enrich(accidents, locations)
    cas = tidy_monthly(Path(cas_entry["path"]))

    p = profile(df, cas)
    p["places_in_gazetteer"] = int(locations["id_loc"].nunique())
    p["sources"] = {
        k: {**e, "path": Path(e["path"]).name}  # no machine-specific paths in the report
        for k, e in {"locr": locr_entry, "cas_car_accidents": cas_entry}.items()
    }

    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "locr_profile.json").write_text(
        json.dumps(p, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "locr_profile.md").write_text(render(p, locr_entry, cas_entry), encoding="utf-8")
    print(f"Wrote {out / 'locr_profile.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
