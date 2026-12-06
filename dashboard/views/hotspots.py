import pandas as pd
import plotly.express as px
import streamlit as st
from components.ui import HOT_COLORS, RED, caveat, district_map, page_header, require, style_fig

page_header("Hot spots and roads",
            "Where crashes cluster, where they are most often deadly, and which road "
            "characteristics go with each.", badge="RoadGuard Analytics · hot spots")
s = require("analytics")
d = s.district_table.copy()
rep = s.analytics_report
caveat("Rates use road length as exposure (no traffic counts exist per district) and are "
       "smoothed toward the national rate where crashes are few. Hot spots come from the "
       "Getis-Ord Gi* test with 9,999 permutations; with 26 districts, read 90% results as "
       "tentative.")

LAYERS = {
    "Crash reports per 100 road km per year": ("reports_per_100km_year_eb", None),
    "Hot spots: crash report rate (Gi*)": ("gi_class_reports_per_100km_year_eb", HOT_COLORS),
    "Fatal share of casualty crashes": ("fatal_share_eb", None),
    "Hot spots: fatal share (Gi*)": ("gi_class_fatal_share_eb", HOT_COLORS),
    "Junctions per road km (OSM 2016)": ("junctions_per_road_km", None),
}
layer = st.radio("Map layer", list(LAYERS), horizontal=True)
col, discrete = LAYERS[layer]
hover = {"reports_per_100km_year_eb": ":.1f", "fatal_share_eb": ":.1%",
         "junctions_per_road_km": ":.2f", "caza_code": False}
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.plotly_chart(district_map(d, col, label=layer.split("(")[0].strip(), hover=hover,
                                 discrete=discrete, height=600), width="stretch")
with c2:
    hot = rep["hotspots"]
    st.markdown("**What the test finds**")
    for key, name in (("reports_per_100km_year_eb", "Crash report rate"),
                      ("fatal_share_eb", "Fatal share")):
        h = [c for c, v in hot[key].items() if v["class"].startswith("hot")]
        cold = [c for c, v in hot[key].items() if v["class"].startswith("cold")]
        st.markdown(f"- **{name}**: hot spots {', '.join(h) or 'none'}; "
                    f"cold spots {', '.join(cold) or 'none'}.")
    st.markdown("Busy urban districts report the most crashes per km of road, but a crash "
                "in the rural north-east or south-east is more often fatal.")
    nb = rep["road_nb_model"]["terms"]
    rows = pd.DataFrame([{"Road characteristic (per 1 SD)": k.replace("_", " "),
                          "Rate ratio": v["irr_per_sd"],
                          "95% CI": f"{v['ci95'][0]:.2f} to {v['ci95'][1]:.2f}"}
                         for k, v in nb.items()])
    st.markdown("**Crash reports vs road network** (negative binomial, road km as exposure)")
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Rate ratio": st.column_config.NumberColumn(format="%.2f")})

st.subheader("Road characteristics against crash outcomes")
xvars = {"Junctions per road km": "junctions_per_road_km",
         "Road km per km²": "road_density_km_per_km2",
         "Share motorway or trunk": "share_motorway_trunk",
         "Share on bridges or in tunnels": "share_bridge_tunnel"}
c1, c2 = st.columns(2)
xname = c1.selectbox("Road characteristic", list(xvars))
yname = c2.selectbox("Outcome", ["Crash reports per 100 road km per year",
                                 "Fatal share of casualty crashes"])
ycol = "reports_per_100km_year_eb" if yname.startswith("Crash") else "fatal_share_eb"
assoc = rep["road_association"]["reports_per_100km_year" if ycol.startswith("reports")
                                else "fatal_share_eb"][xvars[xname]]
fig = px.scatter(d, x=xvars[xname], y=ycol, text="caza", size="casualty_crashes",
                 color_discrete_sequence=[RED], labels={xvars[xname]: xname, ycol: yname},
                 log_y=ycol.startswith("reports"))
fig.update_traces(textposition="top center", textfont_size=10, marker_opacity=0.6)
fig.update_layout(title=f"Spearman rho {assoc['rho']:+.2f} (p = {assoc['p']:.3f}), 26 districts")
st.plotly_chart(style_fig(fig, 460), width="stretch")
st.caption("Bubble size: casualty crashes 2016-2019. Correlations across districts do not "
           "describe individual roads. Speed limits are tagged on only "
           f"{rep['maxspeed_tagged_share_national']:.1%} of road km and street lighting is not "
           "in the 2016 OSM extract, so neither is shown.")

with st.expander("District table"):
    show = d[["caza", "road_km", "reports", "reports_per_100km_year_eb", "casualty_crashes",
              "fatal_crashes", "fatal_share_eb", "junctions_per_road_km",
              "gi_class_reports_per_100km_year_eb", "gi_class_fatal_share_eb"]]
    st.dataframe(show.sort_values("reports_per_100km_year_eb", ascending=False),
                 hide_index=True, width="stretch",
                 column_config={"road_km": st.column_config.NumberColumn("Road km", format="%d"),
                                "reports_per_100km_year_eb": st.column_config.NumberColumn(
                                    "Reports / 100 km / yr", format="%.1f"),
                                "fatal_share_eb": st.column_config.NumberColumn(
                                    "Fatal share", format="percent"),
                                "junctions_per_road_km": st.column_config.NumberColumn(
                                    "Junctions / km", format="%.2f")})
