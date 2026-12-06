"""Ask RoadGuard: suggested and typed questions answered from the model artifacts."""

import pandas as pd
import streamlit as st
from components.assistant import SUGGESTED, Answer, answer
from components.ui import caveat, district_map, page_header, require

page_header("Ask RoadGuard",
            "Quick analysis in plain language: ask a question, see the answer, the numbers "
            "and how they were computed.", badge="Command center · data assistant")
s = require("risk", "analytics", "response", "severity", "layers")
caveat("Rule-based: questions are matched to a fixed set of analyses by keywords and district "
       "names, and every number comes from the RoadGuard models. No language model is used "
       "and nothing leaves this machine.")

if "rg_chat" not in st.session_state:
    st.session_state.rg_chat = []
    # A question in the link (?q=...) is answered on arrival, so questions can be shared.
    if q := st.query_params.get("q"):
        st.session_state.rg_chat.append((q, answer(s, q)))

st.markdown("**Suggested questions**")
cols = st.columns(4)
asked = None
for i, (key, text) in enumerate(SUGGESTED.items()):
    if cols[i % 4].button(text, key=f"q_{key}", width="stretch"):
        asked = text
typed = st.chat_input("Ask about crash risk, severity, ambulance coverage or a district")
asked = typed or asked
if asked:
    st.session_state.rg_chat.append((asked, answer(s, asked)))
if st.button("Clear conversation", type="tertiary"):
    st.session_state.rg_chat = []


def show(a: Answer, key: str) -> None:
    st.markdown(f"**{a.title}**")
    st.markdown(a.text)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        if a.table is not None:
            st.dataframe(a.table, hide_index=True, width="stretch")
        if a.steps:
            with st.expander("How this was computed"):
                st.markdown("".join(f'<div class="rg-step"><b>{n}</b><span>{t}</span></div>'
                                    for n, t in enumerate(a.steps, 1)),
                            unsafe_allow_html=True)
    with right:
        if a.highlight:
            df = pd.DataFrame({"caza_code": list(a.highlight),
                               "value": list(a.highlight.values())})
            names = s.district_table.set_index("caza_code")["caza"]
            df["caza"] = df["caza_code"].map(names)
            if len(df) == 1:  # one district: show it against the rest, not on a scale
                df = s.district_table[["caza_code", "caza"]].assign(
                    value=lambda d: d["caza_code"].isin(a.highlight).map(
                        {True: "selected", False: "other districts"}))
                fig = district_map(df, "value", label=a.measure, height=330,
                                   discrete={"selected": "#F4623A",
                                             "other districts": "#2A3346"},
                                   hover={"value": False, "caza_code": False})
            else:
                fig = district_map(df, "value", label=a.measure, height=330,
                                   hover={"value": ":.2f", "caza_code": False})
            st.plotly_chart(fig, width="stretch", key=f"map_{key}")


if not st.session_state.rg_chat:
    with st.chat_message("assistant"):
        st.markdown("Pick a suggested question or type your own. Naming a district, for "
                    "example *Tell me about Baalbek*, gives its full profile.")
for n, (q, a) in enumerate(reversed(st.session_state.rg_chat)):
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        show(a, str(len(st.session_state.rg_chat) - n))
