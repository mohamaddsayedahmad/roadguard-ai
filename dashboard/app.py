"""RoadGuard AI dashboard. Run: streamlit run dashboard/app.py"""

import streamlit as st

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide",
                   initial_sidebar_state="expanded")

pages = {
    "Overview": [st.Page("views/overview.py", title="Overview", icon=":material/dashboard:",
                         default=True)],
    "Intelligence and analytics": [
        st.Page("views/risk.py", title="Risk forecast", icon=":material/insights:"),
        st.Page("views/hotspots.py", title="Hot spots and roads", icon=":material/map:"),
        st.Page("views/severity.py", title="Crash severity", icon=":material/emergency:"),
    ],
    "Response": [st.Page("views/response.py", title="Ambulance coverage",
                         icon=":material/local_hospital:")],
    "About": [st.Page("views/models.py", title="Models and data", icon=":material/info:")],
}
with st.sidebar:
    st.markdown("### RoadGuard AI")
    st.caption("Road-safety risk intelligence and emergency response for Lebanon. "
               "Research prototype built on LOCR crash reports 2016-2019.")
st.navigation(pages).run()
