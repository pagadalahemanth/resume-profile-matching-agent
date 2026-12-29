"""Streamlit Conversational Interface for Resume Matching & Screening Agent."""

import uuid
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from matching_agent import build_agent_graph, export_state_diagram

st.set_page_config(page_title="Resume Matching & Screening Agent", layout="wide")
st.title("Resume Matching & Screening Agent (LangGraph)")


@st.cache_resource
def get_app():
    graph = build_agent_graph()
    export_state_diagram(graph)
    return graph


graph_app = get_app()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui_{uuid.uuid4().hex[:6]}"
    st.session_state.started = False
    st.session_state.latest_state = {}
    st.session_state.messages = []

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- Sidebar: Sample Prompts, Requirements, State Diagram ---
with st.sidebar:
    st.header("Controls & Live State")
    if st.button("New Screening Session"):
        st.session_state.thread_id = f"ui_{uuid.uuid4().hex[:6]}"
        st.session_state.started = False
        st.session_state.latest_state = {}
        st.session_state.messages = []
        st.rerun()

    st.subheader("Quick Sample Prompts")
    st.code("Find me candidates with React and 3+ years experience", language=None)
    st.code("jds/frontend_react_senior.txt", language=None)
    st.code("Compare the top 3 matches side by side", language=None)
    st.code("Why did John rank higher than Jane?", language=None)
    st.code("Actually make TypeScript and Next.js must-have and raise minimum experience to 5 years", language=None)
    st.code("Generate screening interview questions for John Carter", language=None)

    reqs = st.session_state.latest_state.get("requirements")
    if reqs:
        st.subheader("Current Job Requirements")
        st.json(reqs)

    mmd_file = Path("workspace/output/state_diagram.mmd")
    png_file = Path("workspace/output/state_diagram.png")
    with st.expander("LangGraph State Machine Diagram", expanded=True):
        if png_file.exists():
            st.image(str(png_file), use_container_width=True)
        elif mmd_file.exists():
            mmd_code = mmd_file.read_text(encoding="utf-8")
            components.html(
                f"""
                <div class="mermaid" style="background:#fff;padding:8px;border-radius:8px;">
                    {mmd_code}
                </div>
                <script type="module">
                    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
                    mermaid.initialize({{startOnLoad:true}});
                </script>
                """,
                height=420,
                scrolling=True,
            )

# --- Main Two-Column Layout: Left = Chat, Right = Screening Results & Agent Reasoning ---
chat_col, detail_col = st.columns([1.2, 1.0])

with chat_col:
    st.subheader("Conversational Screening Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt_hint = (
        "Paste a JD, a workspace JD path (e.g. jds/frontend_react_senior.txt), or a query..."
        if not st.session_state.started
        else "Refine requirements, compare candidates, ask why X beat Y, or request interview questions..."
    )
    user_input = st.chat_input(prompt_hint)

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("Agent is thinking and screening resumes..."):
            if not st.session_state.started:
                res = graph_app.invoke(
                    {"jd_text": user_input, "chat_history": [], "reasoning_trace": []},
                    config=config,
                )
                st.session_state.started = True
            else:
                graph_app.update_state(config, {"human_feedback": user_input})
                res = graph_app.invoke(None, config=config)

        st.session_state.latest_state = res
        reply = res.get("response_text", "Session completed.")
        if res.get("next_action") == "end":
            reply = "Session finalized! Report saved at `workspace/output/match_report.md`."
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

with detail_col:
    state = st.session_state.latest_state
    tab1, tab2, tab3 = st.tabs(["Ranked Shortlist (R2 & R3)", "Initial Top 10 (R1)", "Agent Reasoning"])

    with tab1:
        ranked = state.get("ranked_candidates", [])
        if ranked:
            if state.get("ranking_changes"):
                st.info("Rankings updated after requirement refinement!")
                st.markdown(state["ranking_changes"])
            df = pd.DataFrame([
                {
                    "Rank": f"#{c['rank']}",
                    "Name": c["name"],
                    "Exp": c["years_experience"],
                    "Score": c["score"],
                    "Decision": c["decision"],
                }
                for c in ranked
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

            for c in ranked:
                with st.expander(f"#{c['rank']} {c['name']} — {c['decision']} ({c['score']}/100)"):
                    st.write(f"**Strengths:** {', '.join(c.get('strengths', []))}")
                    st.write(f"**Gaps:** {', '.join(c.get('gaps', []))}")
                    st.write(f"**Reasoning:** {c.get('reasoning', '')}")
                    if c.get("improvement_suggestions"):
                        st.warning(f"**Improvement Suggestions:** {'; '.join(c['improvement_suggestions'])}")
        else:
            st.info("Submit a Job Description or search query to start Round 1–3 screening.")

    with tab2:
        top10 = state.get("initial_top_10", [])
        if top10:
            df_r1 = pd.DataFrame([
                {
                    "Name": c["name"],
                    "File": c["filepath"],
                    "RRF": c["rrf_score"],
                    "Semantic": c["semantic_score"],
                    "BM25": c["bm25_score"],
                }
                for c in top10
            ])
            st.dataframe(df_r1, use_container_width=True, hide_index=True)
        else:
            st.info("Round 1 Hybrid RAG candidates will appear here.")

    with tab3:
        trace = state.get("reasoning_trace", [])
        if trace:
            for idx, step in enumerate(trace, start=1):
                st.text(f"{idx}. {step}")
        else:
            st.info("Step-by-step LangGraph node & tool reasoning will appear here.")
