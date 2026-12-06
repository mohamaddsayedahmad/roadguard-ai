import pandas as pd
import streamlit as st
from components.ui import caveat, disclaimer, page_header, store

from roadguard.ingestion.registry import load_sources

page_header("Models and data", "What each model is, how it was tested, and where the data "
            "comes from.")
caveat(disclaimer())
s = store()
avail = s.available()
TEXT = {
    "risk": ("Weekly crash reports per district",
             "Negative binomial GLM on count history, season and the 2016 road network. "
             "Trained on 2016-2018; 2019 held out."),
    "severity": ("Fatal vs injury-only, per casualty crash",
                 "L2 logistic regression on time, district, crash type, vehicles, road and "
                 "same-day weather. Trained on 2016-2018; 2019 held out."),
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
            st.caption(f"Version {m['version']} · exported {m['created_at'][:10]} · "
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
    "- The modelling window is 2016-2019, the stable years of LOCR. The pipelines rerun "
    "unchanged when newer data arrives.\n"
    "- Ambulance stations come from OpenStreetMap and are incomplete; official Red Cross and "
    "Civil Defense lists would replace them.\n"
    "- Speed limits and street lighting are too sparsely mapped in OSM to use.")
