"""Minimal web UI (Streamlit) that handles both pauses.

    streamlit run app.py

The compiled graph and its checkpointer are cached for the server's lifetime,
so a thread that pauses on one page render resumes on the next one.
"""

from __future__ import annotations

import json
import uuid

import streamlit as st

from talent_scout.config import missing_keys
from talent_scout.graph import build_graph
from talent_scout.memory import clear_preferences, load_preferences, open_store
from talent_scout.runner import NODE_LABELS, resume_payload, start_payload, step
from talent_scout.state import ScoutContext

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_graph_and_store():
    store = open_store()
    return build_graph(store=store), store


graph, store = get_graph_and_store()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("pending", None)      # interrupt payload waiting for the user
ss.setdefault("result", None)
ss.setdefault("transcript", [])

# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User id (for remembered preferences)", value="default")
    review = st.toggle("Let me review the search plan", value=True)
    prefs = load_preferences(store, user_id)
    st.caption("🧠 Remembered: " + (json.dumps(prefs) if prefs else "nothing yet"))
    if prefs and st.button("Forget my preferences"):
        clear_preferences(store, user_id)
        st.rerun()

ctx = ScoutContext(user_id=user_id, review_plan=review)


def run(payload) -> None:
    with st.status("Working...", expanded=True) as status:
        def progress(node, update):
            extra = f" ({update.get('relevant_count')} title-matched)" if node == "check_results" else ""
            status.write(f"• {NODE_LABELS.get(node, node)}{extra}")

        kind, value = step(graph, payload, ss.thread_id, ctx, progress)
        status.update(label="Waiting for you" if kind == "interrupt" else "Done", state="complete")
    ss.pending, ss.result = (value, None) if kind == "interrupt" else (None, value)
    st.rerun()


st.title("🔎 Talent Market Scout")
if missing_keys():
    st.warning(f"Missing secrets: {', '.join(missing_keys())}. Add them to .env (local) or the app's Secrets (Streamlit Cloud).")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings (JSearch / Google for Jobs).")

# --- New request -------------------------------------------------------------
with st.form("request"):
    c1, c2 = st.columns([3, 1])
    request = c1.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  |  Engineer, Texas")
    details = c2.text_input("Optional details", placeholder="senior, remote, USD")
    if st.form_submit_button("Scout the market", type="primary") and request.strip():
        ss.thread_id, ss.pending, ss.result, ss.transcript = str(uuid.uuid4()), None, None, []
        run(start_payload(f"{request}. {details}" if details.strip() else request))

# --- Pause 1: clarifying questions ------------------------------------------
p = ss.pending
if p and p["type"] == "clarify":
    st.info(f"I need a bit more detail about **{p['request']}**")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{i}_{ss.thread_id}_{len(ss.transcript)}") for i, q in enumerate(p["questions"])]
        if st.form_submit_button("Continue", type="primary"):
            ss.transcript.append({"type": "clarify", "questions": p["questions"], "answers": answers})
            run(resume_payload(answers))

# --- Pause 2: approve / edit plan ------------------------------------------
if p and p["type"] == "review_plan":
    plan = p["plan"]
    st.info("Here's the search plan. Approve it or edit before I call the jobs API.")
    st.caption(plan.get("rationale", ""))
    with st.form("plan"):
        titles = st.text_input("Title variants (comma-separated)", ", ".join(plan["title_variants"]))
        location = st.text_input(f"Location in {plan['country_code'].upper()} (blank = whole country)", plan["location"])
        days = st.slider("Only postings from the last N days", 7, 90, int(plan["max_days_old"]))
        if st.form_submit_button("Approve and search", type="primary"):
            edits = {"action": "edit", "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                     "location": location.strip(), "max_days_old": days}
            unchanged = (edits["title_variants"] == plan["title_variants"] and edits["location"] == plan["location"]
                         and days == plan["max_days_old"])
            reply = {"action": "approve"} if unchanged else edits
            ss.transcript.append({"type": "review_plan", "plan": plan, "reply": reply})
            run(resume_payload(reply))

# --- Result -------------------------------------------------------------------
if ss.result:
    state = ss.result
    brief = state["brief"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relevant postings", brief["run_notes"]["relevant_postings"])
    band = brief["recommendations"]["salary_band"]
    m2.metric("Median annual pay", f"{band['currency']} {band['median']:,.0f}" if band else "n/a")
    m3.metric("Hiring outlook", brief["hiring_outlook"]["rating"])
    m4.metric("Fetch attempts", brief["run_notes"]["fetch_attempts"])
    st.markdown(state["brief_markdown"])
    d1, d2 = st.columns(2)
    d1.download_button("Download brief.json", json.dumps(brief, indent=2), "brief.json", "application/json")
    d2.download_button("Download brief.md", state["brief_markdown"], "brief.md", "text/markdown")
    with st.expander(f"Evidence: {len(state.get('postings', []))} postings fetched"):
        ext = {e["posting_id"]: e for e in state.get("extractions", [])}
        st.dataframe([{"title": x["title"], "company": x["company"], "location": x["location"], "created": x["created"],
                       "salary_min": x["salary_min"], "salary_max": x["salary_max"],
                       "salary_period": x.get("salary_period"), "relevant": ext.get(x["id"], {}).get("is_relevant"),
                       "skills": ", ".join(ext.get(x["id"], {}).get("skills", []) or []), "url": x["url"]}
                      for x in state.get("postings", [])],
                     column_config={"url": st.column_config.LinkColumn("url")}, use_container_width=True)
