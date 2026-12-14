"""Model explainer for Task B (crash severity): importances, quality, single predictions and
feature dependence."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import (
    AMBER,
    BLUE,
    GREEN,
    GREY,
    INK,
    MUTED,
    RED,
    caveat,
    page_header,
    pct,
    require,
    style_fig,
)

from roadguard.ingestion.locr import CAZA_CODES
from roadguard.serving import severity

page_header("Model explainer: crash severity",
            "Given that a crash injured someone, how likely is it that someone died, and "
            "why does the model think so?", badge="RoadGuard Analytics · Task B")
s = require("severity", "analytics", "layers")
meta = s.metadata("severity")
ex = s.severity_explained.copy()
ex["crash type"] = ex["category_group"].map(severity.CATEGORY_LABELS)
ex["outcome"] = np.where(ex["fatal"] == 1, "fatal", "injury only")
groups = [c[2:] for c in ex.columns if c.startswith("c_")]
TL = meta.get("test_label", "2019")
_tw = meta.get("train_window", ["2016-01-01", "2019-01-01"])
_skip = ", ".join(str(pd.Timestamp(a).year) for a, _ in meta.get("excluded_periods", []))
TRAIN = (f"{pd.Timestamp(_tw[0]).year}-{pd.Timestamp(_tw[1]) - pd.Timedelta(days=1):%b %Y}"
         + (f" (without {_skip})" if _skip else ""))
caveat(f"Logistic regression trained on LOCR casualty crashes {TRAIN}; everything below is "
       f"scored on the {len(ex):,} casualty crashes of {TL}, which the model never saw. The "
       "hour is when the report was posted, not the crash time. After 2020 fewer crashes "
       "were posted and more of them fatal, so the model has a reporting-period factor. A "
       "pattern model for planning, not a triage tool.")

TYPE_COLORS = {"Vehicle with vehicle": BLUE, "Vehicle with barrier": "#8E9BB0",
               "Pedestrian hit": RED, "Motorcycle (not truck)": AMBER,
               "Truck involved": "#B07CF2", "Truck with motorcycle": "#FF4D8D",
               "Other": GREY}
tab_imp, tab_perf, tab_one, tab_dep = st.tabs(["Feature importances", "Model performance",
                                               "Individual predictions",
                                               "Feature dependence"])

with tab_imp:
    c1, c2 = st.columns(2, gap="large")
    imp = ex[[f"c_{g}" for g in groups]].abs().mean().rename(lambda c: c[2:]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=RED,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"Served model: mean |contribution|, {TL} crashes",
                      xaxis_title="average shift in log-odds of a fatal outcome")
    c1.plotly_chart(style_fig(fig, 420), width="stretch")
    shap = s.analytics_report["severity_shap"]
    sh = pd.Series(shap["mean_abs_shap"]).head(12).sort_values()
    fig = go.Figure(go.Bar(x=sh.values, y=sh.index, orientation="h", marker_color=BLUE))
    fig.update_layout(title="Cross-check: gradient boosting, mean |SHAP|",
                      xaxis_title="log-odds")
    c2.plotly_chart(style_fig(fig, 420), width="stretch")
    top_lr, top_gb = imp.index[::-1][:2].tolist(), sh.index[::-1][:2].tolist()
    st.caption("Left: exact contributions of the served logistic model, grouped into "
               f"factors and averaged over {TL}; it leans most on "
               f"{top_lr[0]} and {top_lr[1]}. Right: permutation SHAP of a gradient-boosting "
               f"model on {shap['n_explained']:,} 2019 crashes, per raw feature; its top two "
               f"are {top_gb[0]} and {top_gb[1]}. Grouping differs, so the two lists are a "
               "cross-check of direction, not a ranking contest.")
    st.markdown(f"##### Summary: every {TL} crash, every factor")
    long = ex.melt(id_vars=["outcome", "crash type"], value_vars=[f"c_{g}" for g in groups],
                   var_name="factor", value_name="contribution")
    long["factor"] = long["factor"].str[2:]
    order = imp.index[::-1].tolist()
    long["row"] = long["factor"].map({f: i for i, f in enumerate(order)})
    long["y"] = long["row"] + np.random.default_rng(0).uniform(-0.36, 0.36, len(long))
    fig = go.Figure()
    for outcome, color, size, alpha in (("injury only", "#5B6B8C", 3.5, 0.45),
                                        ("fatal", RED, 5, 0.9)):
        sub = long[long["outcome"] == outcome]
        fig.add_trace(go.Scattergl(x=sub["contribution"], y=sub["y"], mode="markers",
                                   name=outcome, marker=dict(size=size, color=color,
                                                             opacity=alpha),
                                   customdata=sub[["factor", "crash type"]],
                                   hovertemplate="%{customdata[0]}: %{x:+.2f}<br>"
                                                 "%{customdata[1]}<extra></extra>"))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.update_layout(title="Each dot is one crash: right of zero pushes toward fatal",
                      xaxis_title="contribution to log-odds",
                      yaxis=dict(tickvals=list(range(len(order))), ticktext=order,
                                 autorange="reversed", showgrid=False),
                      legend=dict(orientation="h", y=1.08, x=0, title=None))
    st.plotly_chart(style_fig(fig, 470), width="stretch")

with tab_perf:
    t = meta.get("test", meta.get("test_2019"))
    b = meta.get("test_base_rate", meta.get("test_2019_base_rate"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"PR-AUC, {TL}", f"{t['pr_auc']:.3f}", delta=f"chance {b['pr_auc']:.3f}",
              delta_color="off")
    c2.metric(f"ROC-AUC, {TL}", f"{t['roc_auc']:.3f}")
    c3.metric("Calibration error (ECE)", f"{t['ece']:.3f}")
    c4.metric("Fatal crashes in riskiest 10%", pct(t["recall_top10"]))
    c1, c2 = st.columns(2, gap="large")
    rel = pd.DataFrame(meta.get("reliability", meta.get("reliability_2019")))
    top = rel[["mean_pred", "observed"]].to_numpy().max() * 1.1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines",
                             line=dict(color=GREY, dash="dash"), name="perfect"))
    fig.add_trace(go.Scatter(x=rel["mean_pred"], y=rel["observed"], mode="lines+markers",
                             marker=dict(size=9, color=RED), line=dict(color=RED),
                             name=f"model, {TL}"))
    fig.update_layout(title="Calibration: predicted vs observed fatal share",
                      xaxis_title="predicted (tenths of crashes)", yaxis_title="observed",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      legend=dict(x=0.02, y=0.98))
    c1.plotly_chart(style_fig(fig, 400), width="stretch")
    ranked = ex.sort_values("p_fatal", ascending=False).reset_index(drop=True)
    ranked["share"] = (np.arange(len(ranked)) + 1) / len(ranked)
    ranked["caught"] = ranked["fatal"].cumsum() / max(ranked["fatal"].sum(), 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color=GREY, dash="dash"), name="random order"))
    fig.add_trace(go.Scatter(x=ranked["share"], y=ranked["caught"], mode="lines",
                             line=dict(color=GREEN, width=2.5), name="model ranking"))
    fig.update_layout(title="Gain: fatal crashes found when checking the riskiest first",
                      xaxis_title=f"share of {TL} casualty crashes, riskiest first",
                      yaxis_title="share of fatal crashes found", xaxis_tickformat=".0%",
                      yaxis_tickformat=".0%", legend=dict(x=0.55, y=0.1))
    c2.plotly_chart(style_fig(fig, 400), width="stretch")
    st.caption(f"{TL}: {int(ex['fatal'].sum())} fatal out of {len(ex):,} casualty crashes "
               f"({ex['fatal'].mean():.1%}). PR-AUC is the headline because fatal crashes are "
               "rare; a model that ranked at random would score the base rate.")

with tab_one:
    real = f"A real {TL} crash"
    mode = st.segmented_control("Explain", [real, "A what-if scenario"],
                                default=real, label_visibility="collapsed")
    if mode == "A what-if scenario":
        form, result = st.columns([2, 3], gap="large")
        with form:
            cazas = {v: k for k, v in CAZA_CODES.items()}
            caza = st.selectbox("District", sorted(cazas), index=sorted(cazas).index("Baalbek"))
            ctype = st.selectbox("Crash type", list(severity.CATEGORY_LABELS),
                                 format_func=severity.CATEGORY_LABELS.get, index=5)
            c1, c2 = st.columns(2)
            hour = c1.slider("Hour posted", 0, 23, 4)
            dow = c2.selectbox("Day", range(7), index=5, format_func=lambda d: [
                "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                "Sunday"][d])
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
        p, con, actual = out["p_fatal"], pd.Series(out["contributions"]), None
        title = f"What-if: {severity.CATEGORY_LABELS[ctype]} in {caza} at {hour:02d}:00"
    else:
        form, result = st.columns([2, 3], gap="large")
        with form:
            ex["label"] = (ex["posted_at"].dt.strftime("%d %b %Y %H:%M") + " · "
                           + ex["caza"] + " · " + ex["crash type"])
            pick_from = st.radio("Show", ["Highest predicted risk", "Fatal crashes",
                                          f"All {TL} crashes"], horizontal=True)
            pool = ex.sort_values("p_fatal", ascending=False)
            if pick_from == "Fatal crashes":
                pool = pool[pool["fatal"] == 1]
            elif pick_from == "Highest predicted risk":
                pool = pool.head(60)
            i = st.selectbox("Crash", pool.index.tolist(), format_func=ex["label"].get)
            row = ex.loc[i]
            st.markdown(
                f'<div class="rg-card"><h4>What the report says</h4>'
                f'<div class="rg-small">Cars {int(row["n_cars"])} · motorcycles '
                f'{int(row["n_bikes"])} · trucks {int(row["n_trucks"])} · pedestrian '
                f'{"yes" if row["has_pedestrian"] else "no"} · rain '
                f'{row.get("precip_mm_day", float("nan")):.1f} mm<br>Outcome recorded: '
                f'<b style="color:{RED if row["fatal"] else INK}">{row["outcome"]}</b></div>'
                f"</div>", unsafe_allow_html=True)
        p, actual = float(row["p_fatal"]), row["outcome"]
        con = pd.Series({g: row[f"c_{g}"] for g in groups})
        title = f"{row['label']}"
    with result:
        c1, c2 = st.columns(2)
        c1.metric("Predicted chance of a fatal outcome", pct(p, 1))
        c2.metric("Compared with an average casualty crash",
                  f"{p / meta['base_rate']:.1f}×", help=f"Average: {pct(meta['base_rate'], 1)}")
        base_logit = np.log(p / (1 - p)) - con.sum()
        con = con.reindex(con.abs().sort_values(ascending=False).index)
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute", *["relative"] * len(con), "total"],
            y=["average crash", *con.index, "this crash"],
            x=[base_logit, *con.values, 0], connector=dict(line=dict(color=GREY, width=1)),
            increasing=dict(marker_color=RED), decreasing=dict(marker_color=BLUE),
            totals=dict(marker_color=AMBER),
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        fig.update_layout(title=f"How the model builds the prediction · {title}",
                          xaxis_title="log-odds of a fatal outcome", yaxis_autorange="reversed")
        st.plotly_chart(style_fig(fig, 430), width="stretch")
        st.caption("Starts from the average training crash, adds each factor's exact "
                   "contribution (red raises the risk, blue lowers it), and ends at this "
                   "crash's log-odds; the chance above is that value through the logistic "
                   "function.")

with tab_dep:
    XCOL = {"post time of day": ("hour", "hour the report was posted"),
            "month": ("month", "month"),
            "weather that day": ("precip_mm_day", "rain that day (mm)"),
            "vehicles involved": ("n_bikes", "motorcycles in the report"),
            "district": ("caza", "district"),
            "crash type": ("crash type", "crash type"),
            "reporting outlet": ("source_acc", "reporting outlet"),
            "road words in report": ("mentions_highway", "report mentions a highway"),
            "weekend": ("weekend", "weekend")}
    ex["weekend"] = np.where(ex["posted_at"].dt.day_of_week >= 5, "weekend", "weekday")
    opts = [g for g in groups if g in XCOL]
    c1, c2 = st.columns([2, 3])
    g = c1.selectbox("Factor", opts, index=opts.index("post time of day"))
    xcol, xlabel = XCOL[g]
    d = ex.assign(y=ex[f"c_{g}"])
    numeric = pd.api.types.is_numeric_dtype(d[xcol]) and d[xcol].nunique() > 3
    if numeric:
        rng = np.random.default_rng(0)
        jit = 0.35 if d[xcol].nunique() < 40 else 0
        d["x"] = d[xcol] + rng.uniform(-jit, jit, len(d))
        fig = px.scatter(d, x="x", y="y", color="crash type", color_discrete_map=TYPE_COLORS,
                         opacity=0.7, hover_data={"caza": True, "x": False,
                                                  "p_fatal": ":.1%"},
                         labels={"x": xlabel, "y": f"contribution of {g}"})
        fig.update_traces(marker_size=5)
    else:
        order = d.groupby(xcol)["y"].median().sort_values().index.tolist()
        fig = px.strip(d, x="y", y=xcol, color="crash type", color_discrete_map=TYPE_COLORS,
                       category_orders={xcol: order},
                       labels={"y": f"contribution of {g}", xcol: xlabel})
        fig.update_traces(marker=dict(size=4, opacity=0.7), jitter=0.8)
    fig.update_layout(title=f"Dependence: how {g} moves the prediction, {TL} crashes",
                      legend=dict(title=None))
    st.plotly_chart(style_fig(fig, 520 if not numeric else 440), width="stretch")
    st.caption(f"Like a SHAP dependence plot: each dot is a {TL} casualty crash, placed by the "
               "factor's value and its contribution to the log-odds; colour shows the crash "
               "type. The logistic model gives exact contributions, so no sampling is "
               "involved.")
