"""Shared look, data access and map helpers for the RoadGuard dashboard (dark theme)."""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from roadguard.config import load_yaml
from roadguard.serving.store import HINTS, LAYERS, ArtifactMissingError, ArtifactStore

# Palette: warm = more crashes or more risk, cool = better or protective.
RED = "#F4623A"
BLUE = "#3D8BFD"
GREEN = "#00B894"
AMBER = "#F2B33D"
GREY = "#7B8794"
INK = "#E6EAF0"
MUTED = "#93A1B5"
PANEL = "#131C2E"
LINE = "#22304A"
BG = "#0B1220"
CENTER = {"lat": 33.88, "lon": 35.85}
# Dark-to-bright sequential scale, so that "more" reads as "brighter" on a dark map.
SEQ = [[0.0, "#1D2B4F"], [0.3, "#5B2E6E"], [0.6, "#C2413B"], [0.85, "#F4823A"],
       [1.0, "#FFD27A"]]
SEQ_RED = SEQ
# Starts at a visible violet: the darkest step must still stand out on the dark basemap.
HEX_RANGE = [[72, 66, 170], [128, 62, 168], [190, 60, 128], [232, 82, 78], [246, 140, 60],
             [255, 214, 120]]
HOT_COLORS = {"hot spot (99%)": "#FF4D3D", "hot spot (95%)": "#F28B5B",
              "hot spot (90%)": "#F6C1A0", "not significant": "#2A3346",
              "cold spot (90%)": "#9CC3E6", "cold spot (95%)": "#4E95D9",
              "cold spot (99%)": "#1F5FAD"}
PLAN_LABELS = {
    "current": "Current (stations mapped in OSM)",
    "relocate_pmedian": "Same number of bases, relocated (p-median)",
    "relocate_max_coverage": "Same number, relocated (max 15-min coverage)",
    "expand_to_lrc": "Current + new bases up to 47 (LRC centre count)",
    "redesign_pmedian": "47 bases placed from scratch (p-median)",
}
CSS = f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1500px;}}
h1 {{font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.2rem;}}
h3 {{letter-spacing: -0.01em;}}
div[data-testid="stMetric"] {{background: {PANEL}; border: 1px solid {LINE};
  border-radius: 12px; padding: 12px 16px; border-top: 3px solid {RED};}}
div[data-testid="stMetricLabel"] p {{font-size: 0.8rem; color: {MUTED};
  text-transform: uppercase; letter-spacing: 0.04em;}}
div[data-testid="stMetricValue"] {{font-size: 1.7rem;}}
.rg-caveat {{background: rgba(242,179,61,0.08); border: 1px solid rgba(242,179,61,0.35);
  border-radius: 10px; padding: 9px 14px; font-size: 0.86rem; color: #EBD39A;
  margin-bottom: 0.9rem;}}
.rg-sub {{color: {MUTED}; font-size: 1.0rem; margin-bottom: 0.9rem;}}
.rg-badge {{display: inline-block; font-size: 0.7rem; font-weight: 600;
  letter-spacing: 0.08em; text-transform: uppercase; color: {RED};
  border: 1px solid rgba(244,98,58,0.5); border-radius: 999px; padding: 2px 10px;
  margin-bottom: 0.5rem;}}
.rg-card {{background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px;
  padding: 14px 16px; margin-bottom: 12px;}}
.rg-card h4 {{margin: 0 0 8px 0; font-size: 0.78rem; color: {MUTED}; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.06em;}}
.rg-big {{font-size: 1.9rem; font-weight: 700; line-height: 1.1;}}
.rg-small {{font-size: 0.82rem; color: {MUTED};}}
.rg-zone {{display: grid; grid-template-columns: 22px 1fr auto; gap: 2px 10px;
  align-items: center; padding: 7px 0; border-bottom: 1px solid {LINE};}}
.rg-zone .rk {{color: {MUTED}; font-size: 0.8rem; text-align: right;}}
.rg-zone .nm {{font-size: 0.92rem; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}}
.rg-zone .nm span {{color: {MUTED}; font-size: 0.78rem;}}
.rg-zone .val {{font-weight: 600; font-size: 0.92rem;}}
.rg-zone .bar {{grid-column: 2 / 4; height: 5px; background: #1B2740; border-radius: 3px;}}
.rg-zone .bar div {{height: 5px; border-radius: 3px;
  background: linear-gradient(90deg, #C2413B, {RED}, #FFD27A);}}
.rg-pill {{display: inline-block; padding: 2px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 600;}}
.rg-step {{display: flex; gap: 10px; padding: 4px 0; font-size: 0.88rem;}}
.rg-step b {{color: {RED}; min-width: 18px;}}
section[data-testid="stSidebar"] .rg-brand {{font-size: 1.25rem; font-weight: 700;
  letter-spacing: -0.01em;}}
section[data-testid="stSidebar"] .rg-brand span {{color: {RED};}}
</style>
"""


def page_header(title: str, subtitle: str, badge: str = "Research prototype · LOCR 2016-2019"
                ) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="rg-badge">{badge}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="rg-sub">{subtitle}</div>', unsafe_allow_html=True)


def caveat(text: str) -> None:
    st.markdown(f'<div class="rg-caveat">{text}</div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="rg-card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def ranked_bars(rows: list[tuple[str, str, float, str]]) -> str:
    """HTML list of (name, sub-label, value, value text), with bars scaled to the top."""
    top = max((r[2] for r in rows), default=1) or 1
    out = []
    for i, (name, sub, value, text) in enumerate(rows, 1):
        out.append(f'<div class="rg-zone"><div class="rk">{i}</div>'
                   f'<div class="nm" dir="auto">{html.escape(name)} '
                   f'<span>· {html.escape(sub)}</span></div><div class="val">{text}</div>'
                   f'<div class="bar"><div style="width:{100 * value / top:.0f}%"></div>'
                   f"</div></div>")
    return "".join(out)


@st.cache_resource(show_spinner=False)
def store() -> ArtifactStore:
    return ArtifactStore()


def require(*names: str) -> ArtifactStore:
    """Stop the page with clear instructions when an artifact is missing."""
    s = store()
    avail = {**s.available(), LAYERS: s.has_layers()}
    missing = [n for n in names if not avail.get(n, False)]
    if missing:
        st.error("This page needs model artifacts that are not on this machine yet: "
                 + ", ".join(missing))
        steps = ["python pipelines/export_models.py", HINTS["response"]]
        if LAYERS in missing:
            steps.append(HINTS[LAYERS])
        st.code("\n".join(steps), language="powershell")
        st.stop()
    return s


def disclaimer() -> str:
    return " ".join(load_yaml("deployment")["api"]["disclaimer"].split())


@st.cache_data(show_spinner=False)
def geojson() -> dict:
    return store().districts_geojson


def district_map(df: pd.DataFrame, color: str, *, label: str, hover: dict | None = None,
                 discrete: dict | None = None, scale=SEQ, height: int = 560,
                 range_color=None) -> go.Figure:
    kw = dict(geojson=geojson(), locations="caza_code", featureidkey="properties.caza_code",
              center=CENTER, zoom=7.55, map_style="carto-darkmatter", opacity=0.82,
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
                                           bgcolor="rgba(11,18,32,0.85)"))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BG, font_color=INK,
                      legend=dict(title=None, bgcolor="rgba(11,18,32,0.85)", x=0.01, y=0.01))
    fig.update_traces(marker_line_width=0.8, marker_line_color=BG)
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
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=44, b=10),
                      font=dict(size=13, color=INK), title_font=dict(size=15))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    return fig


def deck(layers: list, *, zoom: float = 7.6, pitch: float = 40, lat: float = CENTER["lat"],
         lon: float = CENTER["lon"], tooltip: dict | None = None, height: int = 620,
         key: str | None = None) -> None:
    """Show deck.gl layers on the dark Carto basemap."""
    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=pitch, bearing=0)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                             map_style=pdk.map_styles.CARTO_DARK, tooltip=tooltip),
                    height=height, key=key)


def ramp(values: pd.Series, alpha: int = 200) -> list[list[int]]:
    """Map values to the RGBA ramp of the deck.gl layers by rank (quantiles).

    Crash counts are very skewed; a linear scale would paint almost every point in the
    lowest colour, so colours follow each value's percentile instead.
    """
    v = values.to_numpy(dtype=float)
    x = (pd.Series(v).rank(pct=True, method="average").fillna(0).to_numpy()
         if len(v) > 1 else np.ones_like(v))
    stops = np.linspace(0, 1, len(HEX_RANGE))
    rgb = np.array(HEX_RANGE, dtype=float)
    cols = np.stack([np.interp(x, stops, rgb[:, k]) for k in range(3)], axis=1)
    return [[int(r), int(g), int(b), alpha] for r, g, b in cols]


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
