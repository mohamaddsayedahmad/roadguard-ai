"""Dispatch replay: one simulated crash call, from the nearest base to the scene to hospital."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from components.dispatch_map import map_label, replay_html
from components.ui import (
    AMBER,
    BLUE,
    GREEN,
    PLAN_LABELS,
    RED,
    caveat,
    page_header,
    pct,
    require,
    style_fig,
)

from roadguard.serving import severity

page_header("Dispatch replay",
            "Pick a crash place and a base plan: see which ambulance would go, the route it "
            "would drive, how severe such a crash tends to be, and where the patient goes.",
            badge="RoadGuard Response · simulation")
s = require("response", "severity", "layers")
scenarios = s.dispatch_routes
assume = s.metadata("response")["assumptions"]
disp = assume["dispatch"]
caveat("A replay of one simulated call, not live vehicles. Routes are shortest drive times on "
       "the OSM 2026 road network at fixed speeds per road type; the ambulance's position "
       "along the route is interpolated by distance. Bases are stations mapped in OSM or "
       "candidate sites from the location study. The crash place is the busiest "
       "severity-weighted LOCR place of each district (2016-2019).")

labels = {i: f"{sc['caza']} · {sc['name']} ({sc['crashes']} crash reports)"
          for i, sc in enumerate(scenarios)}
st.markdown("**Quick scenarios**")
# Quick picks: the four districts where relocating bases saves the most drive time.
# (Only where the relocated base is not on the crash place itself, so there is a drive to see.)
gain = sorted(range(len(scenarios)), key=lambda i: -(
    scenarios[i]["plans"]["current"]["minutes"]
    - scenarios[i]["plans"].get("relocate_pmedian", scenarios[i]["plans"]["current"])["minutes"])
    if scenarios[i]["plans"].get("relocate_pmedian", {}).get("minutes", 0) >= 3 else 0)
quick = st.pills("Quick scenarios", gain[:4], format_func=lambda i: scenarios[i]["caza"],
                 default=gain[0], label_visibility="collapsed", key="quick")
c1, c2, c3 = st.columns([2.2, 2, 1])
idx = c1.selectbox("Crash place (one per district)", list(labels), format_func=labels.get,
                   index=quick if quick is not None else gain[0])
plans = [p for p in PLAN_LABELS if p in scenarios[idx]["plans"]]
plan = c2.selectbox("Base plan", plans, index=plans.index("relocate_pmedian"),
                    format_func=PLAN_LABELS.get)
speed = c3.select_slider("Traffic", options=[1.0, 0.85, 0.7], value=1.0,
                         format_func=lambda f: {1.0: "free-flow", 0.85: "busy",
                                                0.7: "congested"}[f])
sc = scenarios[idx]
p = sc["plans"][plan]
hosp = sc["hospital"]
provider_label = {"red_cross": "Red Cross centre", "civil_defence": "Civil Defence centre",
                  "fire_or_other_ems": "Fire / EMS station"}.get(p["base"]["provider"],
                                                                 "Candidate base site")
base_name = p["base"]["name"] or provider_label
compare = sc["plans"].get("current") if plan != "current" else None

to_scene = p["minutes"] / speed
to_hosp = hosp["minutes"] / speed
total = disp["dispatch_delay_min"] + to_scene + disp["on_scene_min"] + to_hosp
k1, k2, k3, k4 = st.columns(4)
k1.metric("Response time (call to scene)", f"{disp['dispatch_delay_min'] + to_scene:.1f} min",
          help=f"Includes a {disp['dispatch_delay_min']:.0f}-minute dispatch delay")
if compare:
    cur_resp = disp["dispatch_delay_min"] + compare["minutes"] / speed
    k1.caption(f"Current OSM bases: {cur_resp:.1f} min")
k2.metric("Drive to scene", f"{to_scene:.1f} min")
k2.caption(f"{p['km']:.1f} km on the road graph")
k3.metric("Scene to hospital", f"{to_hosp:.1f} min")
k3.caption(f"{hosp['km']:.1f} km to {hosp['name']}")
k4.metric("Call to hospital arrival", f"{total:.0f} min",
          help=f"Dispatch delay + drive + {disp['on_scene_min']:.0f} min on scene + transport")

if sc["plans"]["current"]["minutes"] > 30:
    caveat(f"OpenStreetMap maps no ambulance or civil-defence station near {sc['caza']}: the "
           f"nearest mapped one is {sc['plans']['current']['minutes']:.0f} minutes away. The "
           "Red Cross reports 47 EMS centres nationally, so this is first a gap in the map "
           "data; the pilot would replace it with the real station list.")
left, right = st.columns([2.6, 1.4], gap="medium")
with left:
    components.html(replay_html(sc, p, hosp, compare=compare,
                                dispatch_min=disp["dispatch_delay_min"],
                                on_scene_min=disp["on_scene_min"], speed=speed, height=560,
                                base_label=map_label(base_name, provider_label)), height=565)

with right:
    st.markdown("#### Severity assessment")
    groups = list(severity.CATEGORY_LABELS)
    a, b = st.columns(2)
    ctype = a.selectbox("Crash type", groups, index=groups.index("truck_motorcycle"),
                        format_func=severity.CATEGORY_LABELS.get)
    hour = b.slider("Hour", 0, 23, 22)
    vehicles = {"vehicle_vehicle": (2, 0, 0), "single_vehicle": (1, 0, 0),
                "pedestrian": (1, 0, 0), "motorcycle": (1, 1, 0), "truck": (1, 0, 1),
                "truck_motorcycle": (0, 1, 1), "other": (1, 0, 0)}[ctype]
    out = severity.predict(s, severity.CrashScenario(
        sc["caza_code"], ctype, hour, 5, pd.Timestamp.now().month, *vehicles,
        pedestrian=ctype == "pedestrian", barrier=ctype == "single_vehicle"))
    band_color = {"low": GREEN, "typical": BLUE, "elevated": AMBER, "high": RED}[out["band"]]
    st.markdown(
        f'<div class="rg-card"><h4>Chance a casualty crash like this is fatal</h4>'
        f'<div class="rg-big">{pct(out["p_fatal"], 1)}</div>'
        f'<span class="rg-pill" style="background:{band_color}33;color:{band_color}">'
        f'{out["band"].upper()}</span> <span class="rg-small">'
        f'{out["relative_to_average"]:.1f}× the average casualty crash</span></div>',
        unsafe_allow_html=True)
    con = pd.Series(out["contributions"]).head(5).sort_values()
    fig = go.Figure(go.Bar(x=con.values, y=con.index, orientation="h",
                           marker_color=[RED if v > 0 else BLUE for v in con.values]))
    fig.update_layout(title="Main factors (log-odds vs average)", margin=dict(l=0, r=0))
    st.plotly_chart(style_fig(fig, 210), width="stretch")
    st.markdown(
        f'<div class="rg-card"><h4>Assigned hospital</h4><div style="font-size:1.1rem;'
        f'font-weight:600">{hosp["name"]}</div><div class="rg-small">Nearest by drive time '
        f'among {s.metadata("response")["counts"]["hospitals"]} hospitals mapped in OSM · '
        f'{hosp["km"]:.1f} km · {to_hosp:.1f} min</div></div>'
        f'<div class="rg-card"><h4>Dispatched unit</h4><div style="font-size:1.1rem;'
        f'font-weight:600">{base_name}</div><div class="rg-small">'
        f'{PLAN_LABELS[plan]} · nearest base by drive time</div></div>',
        unsafe_allow_html=True)

st.subheader("Same call under each base plan")
rows = [{"Plan": PLAN_LABELS[k], "Base": (v["base"]["name"] or "candidate site"),
         "Drive to scene (min)": v["minutes"] / speed, "Distance (km)": v["km"],
         "Response incl. dispatch (min)": disp["dispatch_delay_min"] + v["minutes"] / speed}
        for k, v in sc["plans"].items() if k in PLAN_LABELS]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f")
                            for c in ("Drive to scene (min)", "Distance (km)",
                                      "Response incl. dispatch (min)")})
st.caption("Severity uses the Task B logistic model for the place's district with the crash "
           "type and hour you choose (a Saturday in the current month, no rain). It is a "
           "pattern estimate for planning, not triage. Hospital capacity and specialties are "
           "not modelled.")
