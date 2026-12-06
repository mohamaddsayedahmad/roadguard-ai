import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from components.ui import BLUE, GREEN, RED, caveat, page_header, pct, require, style_fig

from roadguard.ingestion.locr import CAZA_CODES
from roadguard.serving import severity

page_header("Crash severity",
            "Given that a crash injured someone, how likely is it that someone died? "
            "Try a scenario, then see what drives the model overall.")
s = require("severity", "analytics")
meta = s.metadata("severity")
caveat("Trained on LOCR casualty crashes 2016-2018 and tested on 2019. The hour is when the "
       "report was posted, not the exact crash time. This is a pattern model for planning, "
       "not a clinical triage tool.")

tab_what, tab_drivers, tab_quality = st.tabs(["What-if", "What drives severity",
                                              "Model quality"])
with tab_what:
    form, result = st.columns([2, 3], gap="large")
    with form:
        cazas = {v: k for k, v in CAZA_CODES.items()}
        caza = st.selectbox("District", sorted(cazas), index=sorted(cazas).index("Baalbek"))
        ctype = st.selectbox("Crash type", list(severity.CATEGORY_LABELS),
                             format_func=severity.CATEGORY_LABELS.get, index=5)
        c1, c2 = st.columns(2)
        hour = c1.slider("Hour posted", 0, 23, 4)
        dow = c2.selectbox("Day", range(7), index=5, format_func=lambda d: [
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][d])
        month = c1.selectbox("Month", range(1, 13), index=7,
                             format_func=lambda m: pd.Timestamp(2019, m, 1).strftime("%B"))
        rain = c2.number_input("Rain that day (mm)", 0.0, 200.0, 0.0, 1.0)
        c1, c2, c3 = st.columns(3)
        cars = c1.number_input("Cars", 0, 10, 0)
        bikes = c2.number_input("Motorcycles", 0, 10, 1)
        trucks = c3.number_input("Trucks", 0, 10, 1)
        c1, c2, c3 = st.columns(3)
        ped = c1.toggle("Pedestrian")
        barrier = c2.toggle("Hit a barrier")
        hwy = c3.toggle("On a highway", value=True)
    scen = severity.CrashScenario(cazas[caza], ctype, hour, dow, month, cars, bikes, trucks,
                                  ped, barrier, hwy, rain, 20.0)
    out = severity.predict(s, scen)
    with result:
        c1, c2 = st.columns(2)
        c1.metric("Chance the crash is fatal", pct(out["p_fatal"], 1))
        c2.metric("Compared with an average casualty crash",
                  f"{out['relative_to_average']:.1f}×", help=f"Average: {pct(out['base_rate'], 1)}")
        band_color = {"low": GREEN, "typical": BLUE, "elevated": "#D68910", "high": RED}
        st.markdown(f"Risk band: <b style='color:{band_color[out['band']]}'>"
                    f"{out['band'].upper()}</b>", unsafe_allow_html=True)
        con = pd.Series(out["contributions"]).sort_values()
        fig = go.Figure(go.Bar(x=con.values, y=con.index, orientation="h",
                               marker_color=[RED if v > 0 else BLUE for v in con.values]))
        fig.update_layout(title="Why: push toward fatal (red) or survivable (blue)",
                          xaxis_title="change in log-odds vs an average crash")
        st.plotly_chart(style_fig(fig, 380), width="stretch")

with tab_drivers:
    shap = s.analytics_report["severity_shap"]
    c1, c2 = st.columns(2, gap="large")
    imp = pd.Series(shap["mean_abs_shap"]).head(12).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=RED))
    fig.update_layout(title="Average impact on the prediction (mean |SHAP|)",
                      xaxis_title="log-odds")
    c1.plotly_chart(style_fig(fig, 420), width="stretch")
    cat = pd.Series(shap["category_group_mean_shap"]).rename(index=severity.CATEGORY_LABELS)
    cat = cat.sort_values()
    fig = go.Figure(go.Bar(x=cat.values, y=cat.index, orientation="h",
                           marker_color=[RED if v > 0 else BLUE for v in cat.values]))
    fig.update_layout(title="Crash type: average effect", xaxis_title="log-odds (SHAP)")
    c2.plotly_chart(style_fig(fig, 420), width="stretch")
    hrs = pd.Series(shap["post_hour_block_mean_shap"])
    fig = go.Figure(go.Bar(x=hrs.index, y=hrs.values,
                           marker_color=[RED if v > 0 else BLUE for v in hrs.values]))
    fig.update_layout(title="Time the report was posted: average effect",
                      yaxis_title="log-odds (SHAP)")
    c1.plotly_chart(style_fig(fig, 340), width="stretch")
    cz = pd.Series(shap["caza_mean_shap"]).sort_values()
    fig = go.Figure(go.Bar(x=cz.values, y=cz.index, orientation="h",
                           marker_color=[RED if v > 0 else BLUE for v in cz.values]))
    fig.update_layout(title="District: average effect", xaxis_title="log-odds (SHAP)")
    c2.plotly_chart(style_fig(fig, 620), width="stretch")
    st.caption(f"Permutation SHAP of the gradient-boosting model on {shap['n_explained']:,} "
               "2019 crashes. The what-if tab uses the logistic model, which scores the same "
               "on 2019 and gives exact contributions.")

with tab_quality:
    t, b = meta["test_2019"], meta["test_2019_base_rate"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PR-AUC, 2019", f"{t['pr_auc']:.3f}", delta=f"base rate {b['pr_auc']:.3f}",
              delta_color="off")
    c2.metric("ROC-AUC, 2019", f"{t['roc_auc']:.3f}")
    c3.metric("Calibration error (ECE)", f"{t['ece']:.3f}")
    c4.metric("Fatal crashes caught in riskiest 10%", pct(t["recall_top10"]))
    rel = pd.DataFrame(meta["reliability_2019"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, rel["mean_pred"].max() * 1.1],
                             y=[0, rel["mean_pred"].max() * 1.1], mode="lines",
                             line=dict(color="#9AA5B1", dash="dash"), name="perfect"))
    fig.add_trace(go.Scatter(x=rel["mean_pred"], y=rel["observed"], mode="lines+markers",
                             marker=dict(size=9, color=RED), name="model, 2019"))
    fig.update_layout(title="Reliability: predicted vs observed fatal share (10 bins)",
                      xaxis_title="predicted", yaxis_title="observed",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(style_fig(fig, 420), width="stretch")
