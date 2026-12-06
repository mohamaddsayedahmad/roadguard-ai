import plotly.graph_objects as go
import streamlit as st
from components.ui import (
    BLUE,
    CENTER,
    GREY,
    PLAN_LABELS,
    RED,
    caveat,
    page_header,
    pct,
    require,
    style_fig,
)

from roadguard.serving import response

page_header("Ambulance coverage",
            "How much serious-crash demand is within reach of an ambulance base, and how "
            "much better a planned set of bases would do.",
            badge="RoadGuard Response · Task C")
s = require("response")
meta = s.metadata("response")
n_current = len(s.response_plans["plans"]["current"]["sites"])
caveat(f"OpenStreetMap shows {n_current} ambulance, "
       "Red Cross and civil-defence stations; the Lebanese Red Cross alone reports 47 EMS "
       "centres. <b>Current</b> means stations mapped in OSM, not the real deployment. Drive "
       "times use fixed speeds per road type on the OSM 2026 network, without live traffic.")

plans = response.plan_ids(s)
c1, c2 = st.columns([3, 1])
plan = c1.selectbox("Base plan", plans, index=plans.index("relocate_pmedian"),
                    format_func=lambda p: PLAN_LABELS.get(p, p))
speed = c2.select_slider("Traffic", options=[1.0, 0.85, 0.7], value=1.0,
                         format_func=lambda f: {1.0: "free-flow", 0.85: "busy",
                                                0.7: "congested"}[f])
cur = response.coverage(s, "current", speed)
new = response.coverage(s, plan, speed)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bases", new["bases"], delta=new["bases"] - cur["bases"] or None)
c2.metric("Demand within 8 min", pct(new["within_8_min"]),
          delta=f"{(new['within_8_min'] - cur['within_8_min']) * 100:+.0f} pts vs current")
c3.metric("Demand within 15 min", pct(new["within_15_min"]),
          delta=f"{(new['within_15_min'] - cur['within_15_min']) * 100:+.0f} pts vs current")
c4.metric("Average drive to scene", f"{new['mean_minutes']:.1f} min",
          delta=f"{new['mean_minutes'] - cur['mean_minutes']:+.1f} min", delta_color="inverse")

left, right = st.columns([3, 2], gap="large")
with left:
    d = s.response_demand.copy()
    d["minutes"] = response.nearest_minutes(s, plan, speed)
    sites = response.plan_sites(s, plan)
    current_sites = response.plan_sites(s, "current")
    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lon=d["lon"], lat=d["lat"], mode="markers", name="crash demand",
        marker=dict(size=4 + 30 * (d["severity_weight"] / d["severity_weight"].max()) ** 0.5,
                    color=d["minutes"].clip(upper=30), colorscale="RdYlGn_r", cmin=0, cmax=30,
                    opacity=0.75, colorbar=dict(title="minutes to<br>nearest base",
                                                thickness=12, len=0.45, x=0.98,
                                                xanchor="right", y=0.98, yanchor="top",
                                                bgcolor="rgba(11,18,32,0.85)")),
        text=d["name"] + " (" + d["caza"] + ")",
        hovertemplate="%{text}<br>%{marker.color:.0f} min<extra></extra>"))
    if plan != "current":
        fig.add_trace(go.Scattermap(lon=current_sites["lon"], lat=current_sites["lat"],
                                    mode="markers", name="current base",
                                    marker=dict(size=9, color="#5B6B85")))
    for status, color in (("current", BLUE), ("new or moved", "#FFFFFF")):
        sub = sites[sites["status"] == status]
        fig.add_trace(go.Scattermap(lon=sub["lon"], lat=sub["lat"], mode="markers",
                                    name=f"plan base ({status})",
                                    marker=dict(size=14, color=color, opacity=0.95),
                                    text=sub["name"].replace("", "candidate site"),
                                    hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(map=dict(style="carto-darkmatter", center=CENTER, zoom=7.55), height=620,
                      paper_bgcolor="#0B1220", font_color="#E6EAF0",
                      margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(x=0.01, y=0.01, bgcolor="rgba(11,18,32,0.85)"))
    st.plotly_chart(fig, width="stretch")
with right:
    by = response.coverage_by_caza(s, plan, speed).merge(
        response.coverage_by_caza(s, "current", speed)[["caza_code", "within_15_min"]],
        on="caza_code", suffixes=("", "_current")).sort_values("within_15_min")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=by["caza"], x=by["within_15_min_current"], orientation="h",
                         name="current", marker_color=GREY))
    fig.add_trace(go.Bar(y=by["caza"], x=by["within_15_min"], orientation="h",
                         name="selected plan", marker_color=RED))
    fig.update_layout(title="Demand within 15 min, by district", barmode="group",
                      xaxis_tickformat=".0%",
                      legend=dict(orientation="h", y=-0.06, x=0, yanchor="top"))
    st.plotly_chart(style_fig(fig, 640), width="stretch")

st.subheader("Simulate a year of crash calls")
st.caption("Each call goes to the ambulance that can arrive first; it then drives the patient "
           "to the nearest hospital and returns to base. Response = call to arrival, "
           "including a 2-minute dispatch delay.")
c1, c2, c3, c4 = st.columns(4)
calls = c1.number_input("Crash calls per year", 500, 50_000,
                        meta["counts"]["annual_calls_cas_2016_2018"], 500,
                        help="Default: ISF injury crashes per year, 2016-2018 (CAS)")
units = c2.number_input("Ambulances per base", 1, 5, 1)
reps = c3.number_input("Replications", 1, 5, 2)
go_btn = c4.button("Run simulation", type="primary", width="stretch")
if go_btn:
    with st.spinner("Simulating current and selected plans..."):
        res = {p: response.run_simulation(s, p, int(calls), int(units), int(reps), 0, speed)
               for p in dict.fromkeys(["current", plan])}
    cols = st.columns(len(res))
    for col, (p, r) in zip(cols, res.items(), strict=True):
        m = r["mean"]
        col.markdown(f"**{PLAN_LABELS.get(p, p)}**")
        a, b, c = col.columns(3)
        a.metric("Median response", f"{m['median_min']:.1f} min")
        b.metric("90th percentile", f"{m['p90_min']:.0f} min")
        c.metric("Within 15 min", pct(m["within_15_min"]))
        col.caption(f"Calls that waited for a free unit: {pct(m['queued_share'], 1)} · "
                    f"unit utilisation {pct(m['mean_utilisation'], 1)}")
