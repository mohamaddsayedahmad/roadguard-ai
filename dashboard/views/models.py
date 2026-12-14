import pandas as pd
import streamlit as st
from components.ui import caveat, disclaimer, page_header, store

from roadguard.ingestion.registry import load_sources

NODE = 'shape=box style="rounded,filled" fillcolor="#131C2E" color="#22304A" fontcolor="#E6EAF0"'
PIPELINE = f"""
digraph G {{
  graph [rankdir=LR bgcolor="transparent" nodesep=0.25 ranksep=0.45 fontname="Helvetica"
         fontcolor="#93A1B5" fontsize=11];
  node [{NODE} fontname="Helvetica" fontsize=11 margin="0.15,0.07"];
  edge [color="#5B6B85" arrowsize=0.6];
  subgraph cluster_data {{ label="1  Data" color="#22304A" style=rounded;
    locr [label="LOCR crash reports
2016-2019, 2021-Jul 2024"]; isf [label="ISF national totals"];
    osm [label="OpenStreetMap
roads 2016 / 2026, EMS"]; era [label="ERA5-Land weather"]; }}
  subgraph cluster_prep {{ label="2  Preprocessing" color="#22304A" style=rounded;
    ingest [label="Checksummed ingestion
schema checks, dedup"];
    feat [label="Features: district-week panel,
crash records, road profile, drive-time graph"]; }}
  subgraph cluster_model {{ label="3  Modelling" color="#22304A" style=rounded;
    a [label="Task A  Risk
negative binomial GLM" color="#F4623A"];
    b [label="Task B  Severity
logistic regression" color="#F2B33D"];
    c [label="Task C  Response
MILP siting + dispatch sim" color="#00B894"];
    hot [label="Hot-spot mapping
EB rates, Getis-Ord Gi*"]; }}
  subgraph cluster_eval {{ label="4  Evaluation" color="#22304A" style=rounded;
    ev [label="Latest-year hold-out, region hold-out,
calibration, SHAP, congestion"]; }}
  subgraph cluster_dep {{ label="5  Deployment" color="#22304A" style=rounded;
    art [label="Versioned artifacts"]; api [label="FastAPI"]; dash [label="This dashboard"]; }}
  {{locr isf osm era}} -> ingest -> feat;
  feat -> {{a b c hot}}; {{a b c hot}} -> ev -> art -> {{api dash}};
}}
"""

page_header("Models and data", "What each model is, how it was tested, and where the data "
            "comes from.", badge="About · pipeline")
caveat(disclaimer())
s = store()
avail = s.available()

st.subheader("Pipeline")
st.graphviz_chart(PIPELINE, width="stretch")
st.caption("Three separate problems share one data foundation. Tasks A and B train on "
           "2016-2019 and 2021 to July 2023 (2020, the COVID year, left out) and are tested "
           "on July 2023 - July 2024; Task A is also tested on 2019 with whole regions held "
           "out. District analytics and response planning use 2016-2019.")
TEXT = {
    "risk": ("Weekly crash reports per district",
             "Negative binomial GLM on count history, season, the 2016 road network and a "
             "post-2020 reporting-period flag. The exported metadata names its training "
             "years and test period."),
    "severity": ("Fatal vs injury-only, per casualty crash",
                 "L2 logistic regression on time, district, crash type, vehicles, road, "
                 "same-day weather and a post-2020 reporting-period flag. The exported "
                 "metadata names its training years and test period."),
    "analytics": ("District hot spots and road characteristics",
                  "Empirical-Bayes rates, Getis-Ord Gi* with permutation tests, OSM road "
                  "network profile, SHAP and rate-ratio explanations."),
    "response": ("Ambulance base plans and dispatch",
                 "Drive-time graph from OSM 2026, maximal coverage (exact MILP) and p-median "
                 "location models, discrete-event dispatch simulation."),
}
cols = st.columns(2)
for i, (name, (title, body)) in enumerate(TEXT.items()):
    with cols[i % 2].container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(body)
        if avail[name]:
            m = s.metadata(name)
            end = m.get("train_end") or m.get("train_window", ["", ""])[1]
            when = (f" · trained before {end} · tested on {m['test_label']}"
                    if "test_label" in m else "")
            st.caption(f"Version {m['version']} · exported {m['created_at'][:10]}{when} · "
                       f"report `{m.get('report', '')}`")
        else:
            st.warning("Not exported on this machine yet.")

st.subheader("Data sources")
rows = [src.model_dump(include={"title", "role", "status", "license", "coverage"})
        for src in load_sources().values()]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.subheader("Known limits")
st.markdown(
    "- LOCR is a news and traffic-alert feed: it records **reported** crashes, best covered "
    "near Beirut, and places them at town level, not at a crash point.\n"
    "- LOCR runs to July 2024, but far fewer crashes were posted after 2019 (about 3,800 "
    "reports in 2019, 300 in 2023). Risk and severity models train on 2016-2019 plus "
    "2021-2024 with a reporting-period flag and equal weight per period; 2020 is left out. "
    "The window is set in `configs/model.yaml`.\n"
    "- Ambulance stations come from OpenStreetMap and are incomplete; official Red Cross and "
    "Civil Defense lists would replace them.\n"
    "- Speed limits and street lighting are too sparsely mapped in OSM to use.")
