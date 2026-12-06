"""Shared look, data access and map helpers for the RoadGuard dashboard."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from roadguard.config import load_yaml
from roadguard.serving.store import ArtifactMissingError, ArtifactStore

RED = "#B03A2E"
BLUE = "#1F4E79"
GREEN = "#1E8449"
GREY = "#7B8794"
SEQ_RED = "Reds"
CENTER = {"lat": 33.88, "lon": 35.85}
HOT_COLORS = {"hot spot (99%)": "#B2182B", "hot spot (95%)": "#EF8A62",
              "hot spot (90%)": "#FDDBC7", "not significant": "#E4E7EB",
              "cold spot (90%)": "#D1E5F0", "cold spot (95%)": "#67A9CF",
              "cold spot (99%)": "#2166AC"}
PLAN_LABELS = {
    "current": "Current (stations mapped in OSM)",
    "relocate_pmedian": "Same number of bases, relocated (p-median)",
    "relocate_max_coverage": "Same number, relocated (max 15-min coverage)",
    "expand_to_lrc": "Current + new bases up to 47 (LRC centre count)",
    "redesign_pmedian": "47 bases placed from scratch (p-median)",
}
CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1 {font-weight: 700; letter-spacing: -0.02em;}
div[data-testid="stMetric"] {background: #F4F6F8; border-radius: 10px; padding: 14px 16px;
  border-left: 4px solid #B03A2E;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #52606D;}
.rg-caveat {background: #FFF8E6; border: 1px solid #F0D58C; border-radius: 8px;
  padding: 10px 14px; font-size: 0.88rem; color: #5C4813; margin-bottom: 0.8rem;}
.rg-sub {color: #52606D; font-size: 1.02rem; margin-top: -0.6rem; margin-bottom: 1rem;}
</style>
"""


def page_header(title: str, subtitle: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="rg-sub">{subtitle}</div>', unsafe_allow_html=True)


def caveat(text: str) -> None:
    st.markdown(f'<div class="rg-caveat">{text}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def store() -> ArtifactStore:
    return ArtifactStore()


def require(*names: str) -> ArtifactStore:
    """Stop the page with clear instructions when an artifact is missing."""
    s = store()
    missing = [n for n, ok in s.available().items() if n in names and not ok]
    if missing:
        st.error("This page needs model artifacts that are not on this machine yet: "
                 + ", ".join(missing))
        st.code("python pipelines/export_models.py\npython pipelines/optimize_response.py",
                language="powershell")
        st.stop()
    return s


def disclaimer() -> str:
    return " ".join(load_yaml("deployment")["api"]["disclaimer"].split())


@st.cache_data(show_spinner=False)
def geojson() -> dict:
    return store().districts_geojson


def district_map(df: pd.DataFrame, color: str, *, label: str, hover: dict | None = None,
                 discrete: dict | None = None, scale=SEQ_RED, height: int = 560,
                 range_color=None) -> go.Figure:
    kw = dict(geojson=geojson(), locations="caza_code", featureidkey="properties.caza_code",
              center=CENTER, zoom=7.55, map_style="carto-positron", opacity=0.78,
              hover_name="caza", hover_data=hover or {}, height=height)
    if discrete:
        fig = px.choropleth_map(df, color=color, color_discrete_map=discrete,
                                category_orders={color: list(discrete)}, **kw)
    else:
        fig = px.choropleth_map(df, color=color, color_continuous_scale=scale,
                                range_color=range_color, labels={color: label}, **kw)
        # The colour bar sits over the sea (top left), where it hides no district.
        fig.update_coloraxes(colorbar=dict(title=dict(text=wrap(label), side="top"),
                                           thickness=12, len=0.4, x=0.02, xanchor="left",
                                           y=0.97, yanchor="top",
                                           bgcolor="rgba(255,255,255,0.8)"))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(
        title=None, bgcolor="rgba(255,255,255,0.85)", x=0.01, y=0.01))
    fig.update_traces(marker_line_width=0.8, marker_line_color="white")
    return fig


def wrap(text: str, width: int = 18) -> str:
    """Break a long label over lines for compact colour-bar titles."""
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "<br>".join([*lines, line])


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="simple_white", height=height,
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13),
                      title_font=dict(size=15))
    return fig


def pct(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}%}" if x is not None and not np.isnan(x) else "n/a"


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ArtifactMissingError as e:
        st.error(str(e))
        st.stop()


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, default=str)
