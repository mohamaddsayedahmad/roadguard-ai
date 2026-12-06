import streamlit as st
from components.ui import (
    caveat,
    disclaimer,
    district_map,
    page_header,
    pct,
    require,
)

from roadguard.serving import response, risk

page_header("RoadGuard AI",
            "Where crashes are likely, how severe they tend to be, and how fast help can "
            "arrive: three separate models for Lebanon's 26 districts.")
caveat(disclaimer() + " Crash data are LOCR news and traffic-alert reports for 2016-2019, "
       "placed at district (caza) level.")
s = require("risk", "analytics", "response")

table = s.district_table
week = max(risk.weeks(s))
f = risk.forecast_week(s, week)
cur = response.coverage(s, "current")
best = response.coverage(s, "relocate_pmedian")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Crash reports, 2016-2019", f"{int(table['reports'].sum()):,}")
c2.metric("Casualty crashes that were fatal",
          pct(table["fatal_crashes"].sum() / table["casualty_crashes"].sum(), 1))
c3.metric("Serious-crash demand within 15 min", pct(cur["within_15_min"]),
          help="Severity-weighted crash demand reachable within a 15-minute drive of a "
               "currently mapped ambulance or civil-defence station")
c4.metric("Same, with relocated bases", pct(best["within_15_min"]),
          delta=f"+{(best['within_15_min'] - cur['within_15_min']) * 100:.0f} points")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader(f"Expected crash reports, week of {week:%d %b %Y}")
    st.plotly_chart(district_map(f, "expected_reports", label="expected reports",
                                 hover={"expected_reports": ":.1f",
                                        "observed_reports": True, "caza_code": False}),
                    width="stretch")
with right:
    st.subheader("Highest expected this week")
    top = f.head(8)[["caza", "expected_reports", "interval80_low", "interval80_high",
                     "observed_reports"]]
    st.dataframe(top.rename(columns={"caza": "District", "expected_reports": "Expected",
                                     "interval80_low": "80% low", "interval80_high": "80% high",
                                     "observed_reports": "Observed"}),
                 hide_index=True, width="stretch",
                 column_config={"Expected": st.column_config.NumberColumn(format="%.1f")})
    st.markdown("**Three problems, three models**")
    st.markdown(
        "- **Risk** (Task A): weekly crash reports per district, negative binomial model.\n"
        "- **Severity** (Task B): chance a casualty crash is fatal, logistic regression.\n"
        "- **Response** (Task C): ambulance base locations and dispatch simulation on the "
        "OSM road network.")
