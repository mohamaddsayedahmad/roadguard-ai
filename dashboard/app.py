"""RoadGuard AI dashboard. Run: python -m streamlit run dashboard/app.py"""

import streamlit as st

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide",
                   initial_sidebar_state="expanded")

pages = {
    "Command center": [
        st.Page("views/overview.py", title="Command map", icon=":material/public:",
                default=True),
        st.Page("views/assistant.py", title="Ask RoadGuard", icon=":material/forum:"),
    ],
    "Intelligence": [
        st.Page("views/risk.py", title="Risk forecast", icon=":material/insights:"),
    ],
    "Analytics": [
        st.Page("views/hotspots.py", title="Hot spots and roads", icon=":material/map:"),
        st.Page("views/severity.py", title="Model explainer", icon=":material/psychology:"),
    ],
    "Response": [
        st.Page("views/dispatch.py", title="Dispatch replay", icon=":material/ambulance:"),
        st.Page("views/response.py", title="Ambulance coverage",
                icon=":material/local_hospital:"),
    ],
    "About": [st.Page("views/models.py", title="Models and data", icon=":material/hub:")],
}
with st.sidebar:
    st.markdown('<div class="rg-brand">Road<span>Guard</span> AI</div>',
                unsafe_allow_html=True)
    st.caption("Road-safety risk intelligence and emergency response for Lebanon. Research "
               "prototype on LOCR crash reports 2016-2024 (2020 left out), OpenStreetMap and "
               "ERA5-Land. "
               "Not live data.")
st.navigation(pages).run()
