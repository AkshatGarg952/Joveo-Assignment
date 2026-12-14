from __future__ import annotations

import os
import uuid

import streamlit as st
from langgraph.types import Command

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

# Streamlit Community Cloud exposes configured secrets through st.secrets, not
# automatically as environment variables. Populate them before graph.py reads os.environ.
try:
    for secret_name, secret_value in st.secrets.items():
        if isinstance(secret_value, (str, int, float, bool)):
            os.environ.setdefault(secret_name, str(secret_value))
except Exception:
    # Local development can rely on the project's .env file instead.
    pass

from talent_scout.graph import missing_runtime_configuration, scout_graph
from talent_scout.schemas import HiringRequest

st.title("Talent Market Scout")
st.caption("Evidence-backed market briefs from live job postings")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending" not in st.session_state:
    st.session_state.pending = None
if "result" not in st.session_state:
    st.session_state.result = None

with st.form("request"):
    role = st.text_input("Role", placeholder="Data Analyst")
    location = st.text_input("Location", placeholder="Bengaluru, India")
    col1, col2 = st.columns(2)
    seniority = col1.text_input("Seniority (optional)")
    currency = col2.text_input("Currency (leave blank to reuse your profile preference)")
    profile_id = st.text_input("Preference profile ID", value="default", help="Used to remember your currency within this app process.")
    arrangement = st.text_input("Remote, hybrid, or on-site (optional)")
    details = st.text_area("Other details (optional)")
    submitted = st.form_submit_button("Scout the market", type="primary")

config = {"configurable": {"thread_id": st.session_state.thread_id}}
if submitted:
    st.session_state.result = None
    st.session_state.pending = None
    missing = missing_runtime_configuration()
    if missing:
        st.error("Configure these values in the project .env file, then restart Streamlit: " + ", ".join(missing))
    else:
        request = HiringRequest(role=role, location=location, seniority=seniority or None,
                                currency=currency or None, work_arrangement=arrangement or None,
                                extra_details=details or None)
        with st.spinner("Planning the search and gathering live job postings..."):
            st.session_state.result = scout_graph.invoke({"request": request.model_dump(), "user_id": profile_id}, config=config)
        st.session_state.pending = st.session_state.result.get("__interrupt__")

if st.session_state.pending:
    pause = st.session_state.pending[0].value
    if pause.get("kind") == "clarification":
        st.subheader("A couple of clarifications")
        answers = {}
        with st.form("clarify"):
            for index, question in enumerate(pause.get("questions", [])):
                answer = st.text_input(question, key=f"answer_{index}")
                if "what kind of" in question.lower():
                    answers["role"] = answer
                elif "particular city" in question.lower():
                    answers["location"] = answer
                else:
                    answers["details"] = answer
            resume = st.form_submit_button("Continue", type="primary")
        if resume:
            response = {key: value for key, value in answers.items() if value}
            with st.spinner("Applying your answers and planning the search..."):
                st.session_state.result = scout_graph.invoke(Command(resume=response), config=config)
            st.session_state.pending = st.session_state.result.get("__interrupt__")
    elif pause.get("kind") == "search_plan_approval":
        st.subheader("Review the proposed search plan")
        plan = pause["plan"]
        st.json(plan)
        with st.form("approve_plan"):
            edit = st.checkbox("Edit this search plan")
            titles = st.text_input("Title variants (comma separated)", value=", ".join(plan["titles"]))
            search_location = st.text_input("Search location", value=plan["location"])
            days = st.number_input("Look-back days", min_value=1, max_value=365, value=plan["days_back"])
            target = st.number_input("Target postings", min_value=5, max_value=100, value=plan["target_postings"])
            submit_plan = st.form_submit_button("Approve and search", type="primary")
        if submit_plan:
            if edit:
                response = {"action": "edit", "plan": {"titles": [x.strip() for x in titles.split(",") if x.strip()],
                    "location": search_location, "days_back": int(days), "target_postings": int(target)}}
            else:
                response = {"action": "approve"}
            with st.spinner("Searching job postings and preparing your market brief..."):
                st.session_state.result = scout_graph.invoke(Command(resume=response), config=config)
            st.session_state.pending = st.session_state.result.get("__interrupt__")

result = st.session_state.result
if result and not result.get("__interrupt__") and result.get("brief"):
    st.success("Market brief ready.")
    st.markdown(result["markdown"])
    st.download_button("Download JSON", data=__import__("json").dumps(result["brief"], indent=2),
                       file_name="talent-market-brief.json", mime="application/json")
    st.download_button("Download Markdown", data=result["markdown"],
                       file_name="talent-market-brief.md", mime="text/markdown")
elif result and not result.get("__interrupt__"):
    st.warning("The graph finished without a brief. Check the run output above or restart and try again.")
