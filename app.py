"""
app.py
Streamlit entry point. Lets the user enter a topic, runs the LangGraph pipeline,
displays the final report, and shows a history of past sessions/reports from Postgres.
"""

import logging

import streamlit as st
from dotenv import load_dotenv

from db import init_db, create_session, update_session_status, save_report, get_all_sessions, get_report_by_session
from graph import research_graph
from helpers.logging_utils import LOGGER_NAME

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

st.set_page_config(page_title="AI Research Assistant", layout="wide")

# Ensure tables exist
init_db()

st.title("🔎 AI Research Assistant")
st.caption("Multi-agent research pipeline: Orchestrator → Search → Critic → Writer (LangGraph)")

tab_new, tab_history = st.tabs(["New Research", "History"])

with tab_new:
    topic = st.text_input("Enter a research topic", placeholder="e.g. Impact of AI on the job market")

    if st.button("Run Research", type="primary", disabled=not topic):
        session_id = create_session(topic)

        with st.status("Running multi-agent research pipeline...", expanded=True) as status:
            st.write("🧠 Orchestrator: breaking topic into sub-questions...")

            initial_state = {
                "session_id": session_id,
                "topic": topic,
            }

            try:
                final_state = research_graph.invoke(initial_state)

                # Show the trace of what happened, for transparency / demo value
                st.write("📋 Sub-questions generated:")
                for sq in final_state["sub_questions"]:
                    st.write(f"  - **{sq['question']}** → `{sq['status']}` ({sq.get('critic_reason', '')})")

                st.write("✍️ Writer: compiling final report...")

                final_report = final_state["final_report"]
                save_report(session_id, final_report)
                update_session_status(session_id, "completed")

                status.update(label="Research complete ✅", state="complete")

            except Exception as e:
                update_session_status(session_id, "failed")
                status.update(label="Research failed ❌", state="error")
                st.error(f"Something went wrong: {e}")
                st.exception(e)
                final_report = None

        if final_report:
            st.markdown("---")
            st.markdown(final_report)
            st.download_button(
                "Download Report (.md)",
                data=final_report,
                file_name=f"report_session_{session_id}.md",
                mime="text/markdown",
            )

with tab_history:
    st.subheader("Past Research Sessions")
    sessions = get_all_sessions()

    if not sessions:
        st.info("No past sessions yet. Run a research query in the 'New Research' tab.")
    else:
        for s in sessions:
            with st.expander(f"#{s['id']} — {s['topic']} ({s['status']}) — {s['created_at']}"):
                report = get_report_by_session(s["id"])
                if report:
                    st.markdown(report["final_markdown"])
                    st.download_button(
                        "Download Report (.md)",
                        data=report["final_markdown"],
                        file_name=f"report_session_{s['id']}.md",
                        mime="text/markdown",
                        key=f"download_{s['id']}",
                    )
                else:
                    st.write("No report saved for this session (it may have failed).")
