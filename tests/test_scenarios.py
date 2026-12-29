"""Automated Test Suite: 6 Real Conversation Scenarios for the LangGraph Matching Agent."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matching_agent import build_agent_graph, export_state_diagram
from rag_tools import get_rag_index


def run_all_scenarios():
    # Ensure 100-resume FAISS + BM25 index is built
    rag = get_rag_index()
    if not rag.candidates or len(rag.candidates) < 50:
        rag.build()

    app = build_agent_graph()
    mmd, png = export_state_diagram(app)
    print(f"[Setup] State diagram exported -> {mmd} (png={png}) | Indexed resumes={len(rag.candidates)}")

    # --- Scenario 1 & 2: Natural Language React + 3+ Yrs Screening (Multi-Round 100 -> 10 -> Hire/Borderline/No-Hire) ---
    print("\n=== SCENARIO 1 & 2: Natural Language React + 3+ Yrs Screening (Multi-Round) ===")
    cfg1 = {"configurable": {"thread_id": "test_flow_react"}}
    s1 = app.invoke(
        {"jd_text": "Find me candidates with React and 3+ years experience", "chat_history": [], "reasoning_trace": []},
        config=cfg1,
    )
    assert len(s1["initial_top_10"]) == 10, "Round 1 must shortlist top 10 from 100 resumes"
    assert len(s1["ranked_candidates"]) == 10, "Round 2 must evaluate all 10 candidates"
    assert Path(ROOT / "workspace" / s1["report_filepath"]).exists(), "Match report must be written via fs_tools"
    print(f"Top 3: {[(c['name'], c['score'], c['decision']) for c in s1['ranked_candidates'][:3]]}")

    # --- Scenario 3: Side-by-Side Comparison of Top 3 ---
    print("\n=== SCENARIO 3: Compare Top 3 Side by Side ===")
    app.update_state(cfg1, {"human_feedback": "Compare the top 3 matches side by side"})
    s3 = app.invoke(None, config=cfg1)
    print(s3["response_text"][:500] + "...\n")
    assert len(s3["response_text"]) > 50

    # --- Scenario 4: Why did John rank higher than Jane? ---
    print("\n=== SCENARIO 4: Explain Ranking ('Why did John rank higher than Jane?') ===")
    app.update_state(cfg1, {"human_feedback": "Why did John rank higher than Jane?"})
    s4 = app.invoke(None, config=cfg1)
    print(s4["response_text"][:500] + "...\n")
    assert "john" in s4["response_text"].lower() and "jane" in s4["response_text"].lower()

    # --- Scenario 5: Iterative Refinement Mid-Conversation + Explain Ranking Changes ---
    print("\n=== SCENARIO 5: Iterative Refinement & Rank-Change Explanation ===")
    app.update_state(
        cfg1,
        {"human_feedback": "Actually make TypeScript and Next.js must-have and raise minimum experience to 5 years"},
    )
    s5 = app.invoke(None, config=cfg1)
    assert s5["requirements"]["min_years_exp"] >= 5
    assert s5.get("ranking_changes"), "Refinement must produce ranking_changes explanation"
    print("Ranking Changes:\n" + s5["ranking_changes"])

    # --- Scenario 6: Generate Tailored Interview Questions + Clean Session End ---
    print("\n=== SCENARIO 6: Tailored Interview Questions + Clean Exit ===")
    top_name = s5["ranked_candidates"][0]["name"]
    app.update_state(cfg1, {"human_feedback": f"Generate screening interview questions for {top_name}"})
    s6 = app.invoke(None, config=cfg1)
    print(s6["response_text"][:500] + "...\n")

    app.update_state(cfg1, {"human_feedback": "done"})
    s_end = app.invoke(None, config=cfg1)
    assert s_end["next_action"] == "end"

    # --- Bonus Check: Full Workspace JD File Flow (Python + AI Backend) ---
    print("\n=== BONUS FLOW: Full JD File (jds/python_ai_backend.txt) ===")
    cfg2 = {"configurable": {"thread_id": "test_flow_python"}}
    s_jd = app.invoke(
        {"jd_text": "jds/python_ai_backend.txt", "chat_history": [], "reasoning_trace": []},
        config=cfg2,
    )
    print(f"Python JD Top 3: {[(c['name'], c['score'], c['decision']) for c in s_jd['ranked_candidates'][:3]]}")
    print("\nALL 6 CONVERSATION SCENARIOS PASSED!")


if __name__ == "__main__":
    run_all_scenarios()
