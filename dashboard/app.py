"""RoadGuard AI dashboard (Week 1: data inventory only). Run: streamlit run dashboard/app.py"""

import pandas as pd
import streamlit as st

from roadguard.config import load_yaml
from roadguard.ingestion.registry import load_sources

st.set_page_config(page_title="RoadGuard AI", layout="wide")
st.title("RoadGuard AI")
st.caption(load_yaml("deployment")["api"]["disclaimer"])

st.header("Data inventory")
rows = [s.model_dump(include={"key", "title", "priority", "role", "status", "license", "coverage"})
        for s in load_sources().values()]
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
st.info("Risk maps, model results and the dispatch simulator arrive in later phases.")
