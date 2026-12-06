"""Command map: where crash reports concentrate, by year, on a dark deck.gl map."""

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from components.ui import (
    RED,
    caveat,
    deck,
    page_header,
    pct,
    ramp,
    ranked_bars,
    require,
    style_fig,
)

from roadguard.geospatial.hexbin import hexbin
from roadguard.serving import response, risk

HEX_M = 2500

page_header("RoadGuard command map",
            "Where Lebanon's reported road crashes concentrate, how often they hurt or kill, "
            "and how well ambulances can reach them.")
s = require("risk", "analytics", "response", "layers")
places = s.places
years = sorted(places["year"].unique().tolist())

c1, c2, c3, c4 = st.columns([2.2, 1.6, 1.8, 0.8], vertical_alignment="bottom")
year = c1.segmented_control("Year", ["All", *years], default="All",
                            format_func=lambda y: "2016-2019" if y == "All" else str(y))
view = c2.segmented_control("View", ["Hexagons", "Points", "Districts"], default="Hexagons")
measure = c3.segmented_control("Show", ["Reports", "Casualty", "Fatal"], default="Reports",
                               help="Reports: every crash report. Casualty: someone was hurt "
                                    "or killed. Fatal: someone was killed.")
extrude = c4.toggle("3D", value=True)
year = year or "All"
view = view or "Hexagons"
measure = measure or "Reports"
col = {"Reports": "reports", "Casualty": "casualty", "Fatal": "fatal"}[measure]

sel = places if year == "All" else places[places["year"] == year]
pts = (sel.groupby("id_loc")
       .agg(name=("name", "first"), caza=("caza", "first"), caza_code=("caza_code", "first"),
            lon=("lon", "first"), lat=("lat", "first"), reports=("reports", "sum"),
            casualty=("casualty", "sum"), fatal=("fatal", "sum"))
       .reset_index())
pts = pts[pts[col] > 0]
n_years = len(years) if year == "All" else 1

cur = response.coverage(s, "current")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Crash reports", f"{int(sel['reports'].sum()):,}",
          help="LOCR reports, exact duplicate texts removed")
k2.metric("Casualty crashes", f"{int(sel['casualty'].sum()):,}")
k3.metric("Fatal crashes", f"{int(sel['fatal'].sum()):,}")
k4.metric("Places with reports", f"{int((sel.groupby('id_loc')['reports'].sum() > 0).sum()):,}")
k5.metric("Demand within 15 min", pct(cur["within_15_min"]),
          help="Severity-weighted crash demand within a 15-minute drive of a station "
               "mapped in OSM (free-flow speeds)")

left, right = st.columns([3, 1.25], gap="medium")
with left:
    tip = {"html": "<b>{name}</b><br/>{caza}<br/>reports {reports} · casualty {casualty} · "
                   "fatal {fatal}",
           "style": {"backgroundColor": "#131C2E", "color": "#E6EAF0", "fontSize": "12px"}}
    if view == "Hexagons":
        hexes = hexbin(pts, ["reports", "casualty", "fatal"], size_m=HEX_M)
        hexes = hexes.assign(color=ramp(hexes[col], 230),
                             # square root, so the few busiest cells don't flatten the rest
                             elev=(hexes[col] / hexes[col].max()) ** 0.5 * 18_000)
        layers = [pdk.Layer("ColumnLayer", hexes, get_position=["lon", "lat"],
                            get_elevation="elev" if extrude else 0, extruded=extrude,
                            radius=HEX_M * 0.92, disk_resolution=6, angle=90,
                            get_fill_color="color", pickable=True)]
        tip = {"html": f"<b>{{{col}}}</b> {measure.lower()} in this 2.5 km hexagon<br/>"
                       "{points} places · reports {reports} · casualty {casualty} · "
                       "fatal {fatal}", "style": tip["style"]}
    elif view == "Points":
        pts = pts.assign(radius=300 + 2200 * (pts[col] / pts[col].max()) ** 0.5,
                         color=ramp(pts[col], 220))
        layers = [pdk.Layer("ScatterplotLayer", pts, get_position=["lon", "lat"],
                            get_radius="radius", get_fill_color="color", pickable=True,
                            stroked=True, get_line_color=[11, 18, 32], line_width_min_pixels=1)]
    else:
        geo = s.districts_geojson
        by = pts.groupby("caza_code")[col].sum()
        roads = s.district_table.set_index("caza_code")["road_km"]
        rate = (by.reindex(roads.index, fill_value=0) / roads * 100 / n_years).fillna(0)
        colors = dict(zip(rate.index, ramp(rate, 190), strict=True))
        names = s.district_table.set_index("caza_code")["caza"]
        feats = []
        for f in geo["features"]:
            code = f["properties"]["caza_code"]
            feats.append({**f, "properties": {
                **f["properties"], "caza": names.get(code, code), "color": colors.get(code),
                "elev": float(rate.get(code, 0)), "rate": f"{rate.get(code, 0):.1f}",
                "count": int(by.get(code, 0))}})
        layers = [pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": feats},
                            get_fill_color="properties.color", get_line_color=[11, 18, 32],
                            line_width_min_pixels=1, pickable=True, extruded=extrude,
                            get_elevation=f"properties.elev * {300 if extrude else 0}",
                            opacity=0.9)]
        tip = {"html": f"<b>{{caza}}</b><br/>{{count}} {measure.lower()} · {{rate}} per 100 "
                       "road km per year", "style": tip["style"]}
    deck(layers, tooltip=tip, height=600, pitch=45 if extrude else 0)
    caveat("Each point is the centroid of the town or neighbourhood named in a LOCR report, "
           "not the exact crash site. Reports come from news and traffic-alert accounts and "
           "under-count rural areas. District view: per 100 km of road per year.")

with right:
    st.markdown(f"#### Top risk zones · {measure.lower()}")
    top = pts.sort_values(col, ascending=False).head(10)
    st.markdown(ranked_bars([(r["name"], r["caza"], float(r[col]), f"{int(r[col]):,}")
                             for _, r in top.iterrows()]), unsafe_allow_html=True)
    week = max(risk.weeks(s))
    f = risk.forecast_week(s, week).head(5)
    st.markdown(f"#### Forecast · week of {week:%d %b %Y}")
    st.markdown(ranked_bars([(r["caza"], f"{r['interval80_low']:.0f}-"
                                         f"{r['interval80_high']:.0f} likely",
                              float(r["expected_reports"]), f"{r['expected_reports']:.1f}")
                             for _, r in f.iterrows()]), unsafe_allow_html=True)
    st.caption("Expected crash reports in the last week of the 2019 test year, from the "
               "Task A model. Open *Risk forecast* for any week.")

panel = s.risk_panel
monthly = (panel.assign(month=panel["week"].dt.to_period("M").dt.to_timestamp())
           .groupby("month")["count"].sum().reset_index())
fig = go.Figure(go.Scatter(x=monthly["month"], y=monthly["count"], mode="lines",
                           line=dict(color=RED, width=2), fill="tozeroy",
                           fillcolor="rgba(244,98,58,0.15)",
                           hovertemplate="%{x|%b %Y}: %{y} reports<extra></extra>"))
if year != "All":
    fig.add_vrect(x0=pd.Timestamp(year, 1, 1), x1=pd.Timestamp(year, 12, 31),
                  fillcolor="rgba(61,139,253,0.14)", line_width=0)
fig.update_layout(title="Timeline: crash reports per month, all districts",
                  yaxis_title="reports", showlegend=False)
st.plotly_chart(style_fig(fig, 230), width="stretch")
st.caption("Weekly counts used by the forecast model (from April 2016, after its lag "
           "features start), summed by month. The shaded band is the selected year.")
