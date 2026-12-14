import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.ui import BLUE, GREY, RED, caveat, district_map, page_header, require, style_fig

from roadguard.serving import risk

page_header("Risk forecast",
            "Expected crash reports per district for a chosen week, using only what was "
            "known the week before.", badge="RoadGuard Intelligence · Task A")
s = require("risk")
meta = s.metadata("risk")
weeks = risk.weeks(s)
test_label = meta.get("test_label", "2019")
train_years = (f"{pd.Timestamp(meta['train_start']).year}-"
               f"{(pd.Timestamp(meta['train_end']) - pd.Timedelta(days=1)):%b %Y}")
excluded = meta.get("excluded_periods", [])
skip = (" and leaves out " + ", ".join(f"{pd.Timestamp(a).year}" for a, _ in excluded)
        if excluded else "")
caveat(f"The model was trained on {train_years}{skip}. Weeks from {test_label} on are true "
       "out-of-sample forecasts; earlier weeks are shown for context. Counts are "
       "<b>reported</b> crashes (LOCR), which under-count rural districts and fall sharply "
       "after 2019 because far fewer crashes were posted, not because roads got safer.")

week = st.select_slider("Week", options=weeks, value=weeks[-1],
                        format_func=lambda w: pd.Timestamp(w).strftime("%d %b %Y"))
f = risk.forecast_week(s, week)
oos = bool(f["out_of_sample"].iloc[0])
st.caption(("Out-of-sample week" if oos else "In-sample week (model trained on it)")
           + f" · model {meta['version']}")

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.plotly_chart(district_map(f, "expected_reports", label="expected reports",
                                 hover={"expected_reports": ":.1f", "p_at_least_one": ":.0%",
                                        "observed_reports": True, "caza_code": False}),
                    width="stretch")
with c2:
    st.markdown("**All districts, ranked**")
    st.dataframe(
        f[["risk_rank", "caza", "expected_reports", "interval80_low", "interval80_high",
           "p_at_least_one", "observed_reports"]],
        hide_index=True, width="stretch", height=560,
        column_config={
            "risk_rank": st.column_config.NumberColumn("Rank", width="small"),
            "caza": "District",
            "expected_reports": st.column_config.NumberColumn("Expected", format="%.1f"),
            "interval80_low": st.column_config.NumberColumn("80% low", format="%d"),
            "interval80_high": st.column_config.NumberColumn("80% high", format="%d"),
            "p_at_least_one": st.column_config.ProgressColumn("P(at least 1)", format="%.0f%%",
                                                              min_value=0, max_value=1),
            "observed_reports": st.column_config.NumberColumn("Observed", format="%d"),
        })

st.subheader("One district over time")
names = dict(zip(f["caza"], f["caza_code"], strict=True))
pick = st.selectbox("District", sorted(names), index=sorted(names).index("Beirut"))
h = risk.caza_history(s, names[pick])
fig = go.Figure()
fig.add_vrect(x0=pd.Timestamp(meta["train_end"]), x1=h["week"].max(),
              fillcolor="rgba(61,139,253,0.10)",
              line_width=0,
              annotation_text=f"out-of-sample ({test_label})", annotation_position="top left")
for a, b in excluded:
    fig.add_vrect(x0=pd.Timestamp(a), x1=pd.Timestamp(b), fillcolor="rgba(120,120,120,0.12)",
                  line_width=0, annotation_text="left out", annotation_position="top left")
fig.add_trace(go.Bar(x=h["week"], y=h["observed"], name="observed reports",
                     marker_color=GREY, opacity=0.55))
fig.add_trace(go.Scatter(x=h["week"], y=h["expected"], name="model expectation",
                         line=dict(color=RED, width=2.2)))
fig.add_vline(x=pd.Timestamp(week), line_color=BLUE, line_dash="dot")
fig.update_layout(legend=dict(orientation="h", y=1.08, x=0), yaxis_title="reports per week",
                  bargap=0.05)
st.plotly_chart(style_fig(fig, 360), width="stretch")

t = meta.get("test", meta.get("test_2019"))
hm = meta.get("test_historical_mean", meta.get("test_2019_historical_mean"))
c1, c2, c3 = st.columns(3)
c1.metric(f"Poisson deviance, {test_label} (lower is better)", f"{t['poisson_deviance']:.3f}",
          delta=f"{t['poisson_deviance'] - hm['poisson_deviance']:+.3f} vs historical mean",
          delta_color="inverse")
c2.metric(f"Mean absolute error, {test_label}", f"{t['mae']:.2f} reports")
c3.metric("PR-AUC for any crash that week", f"{t['pr_auc']:.3f}")
