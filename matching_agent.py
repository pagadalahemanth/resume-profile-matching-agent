"""Part A/B/C: LangGraph Resume Matching & Candidate Screening Agent."""

import argparse
from pathlib import Path
from typing import Any, Literal
from typing_extensions import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from pydantic import BaseModel, Field

from agent_tools import (
    AGENT_TOOLS,
    JobRequirements,
    execute_agent_tool,
    extract_requirements,
    get_llm,
)
from fs_tools import read_file, write_file
from rag_tools import get_rag_index, search_resumes_rag

ROOT = Path(__file__).resolve().parent


# --- 1. LangGraph Agent State Design ---
class AgentState(TypedDict, total=False):
    chat_history: list[dict[str, str]]
    jd_text: str
    requirements: dict[str, Any]
    previous_requirements: dict[str, Any]
    initial_top_10: list[dict[str, Any]]
    ranked_candidates: list[dict[str, Any]]
    previous_ranking: list[dict[str, Any]]
    ranking_changes: str
    report_markdown: str
    report_filepath: str
    human_feedback: str
    next_action: Literal["refine", "followup", "end"]
    response_text: str
    reasoning_trace: list[str]


# --- 2. Pydantic Schemas for Round 2/3 Screening & Feedback Routing ---
class CandidateEvaluation(BaseModel):
    candidate_id: str
    name: str
    score: int = Field(ge=0, le=100, description="Overall match score 0-100")
    decision: Literal["HIRE", "BORDERLINE", "NO_HIRE"]
    years_experience: int = Field(ge=0)
    matched_must_have: list[str] = Field(default_factory=list)
    missing_must_have: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable upskilling/verification steps, especially for BORDERLINE candidates",
    )
    reasoning: str = Field(description="Concise justification for score and hire decision")


class BatchEvaluation(BaseModel):
    evaluations: list[CandidateEvaluation]


class FeedbackClassification(BaseModel):
    action: Literal["refine", "followup", "end"] = Field(
        description=(
            "'refine' if user changes/adds/removes job requirements or skills; "
            "'followup' if asking questions, comparing candidates, asking why X beat Y, or requesting interview questions; "
            "'end' if user says done, exit, quit, approve, or stop."
        )
    )
    reason: str


# --- 3. LangGraph Nodes ---
@traceable(name="parse_jd")
def parse_jd(state: AgentState) -> dict[str, Any]:
    """Node 1: Load JD from file if a path was given, or normalize natural language query."""
    raw_input = state.get("jd_text", "").strip()
    trace = list(state.get("reasoning_trace", []))

    if raw_input.endswith((".txt", ".pdf", ".docx")) and "\n" not in raw_input:
        file_res = read_file(raw_input)
        if file_res.get("success"):
            raw_input = file_res["content"]
            trace.append(f"[parse_jd] Loaded JD from workspace file: {file_res['filepath']}")
        else:
            trace.append(f"[parse_jd] Used input text as query/JD ({len(raw_input)} chars).")
    else:
        trace.append(f"[parse_jd] Received JD / natural query ({len(raw_input)} chars).")

    history = list(state.get("chat_history", []))
    history.append({"role": "user", "content": state.get("jd_text", "")})

    return {
        "jd_text": raw_input,
        "chat_history": history,
        "reasoning_trace": trace,
    }


@traceable(name="extract_requirements")
def extract_requirements_node(state: AgentState) -> dict[str, Any]:
    """Node 2: Extract initial requirements OR merge mid-conversation refinement feedback."""
    trace = list(state.get("reasoning_trace", []))
    feedback = state.get("human_feedback", "").strip()
    prev_req = state.get("requirements")

    if feedback and prev_req:
        llm = get_llm()
        messages = [
            {
                "role": "system",
                "content": (
                    "Update the existing JSON job requirements using the user's feedback. "
                    "Keep unchanged fields intact and strictly apply additions, removals, or experience changes. "
                    "Keep must_have and nice_to_have items concise (2-5 words max)."
                ),
            },
            {
                "role": "user",
                "content": f"Current Requirements:\n{prev_req}\n\nUser Adjustment:\n{feedback}",
            },
        ]
        updated = llm.chat_json(messages, JobRequirements).model_dump()
        trace.append(
            f"[extract_requirements] Refined requirements -> must_have={updated['must_have']}, "
            f"nice_to_have={updated['nice_to_have']}, min_years={updated['min_years_exp']}"
        )
        return {
            "previous_requirements": prev_req,
            "requirements": updated,
            "human_feedback": "",
            "reasoning_trace": trace,
        }

    reqs = extract_requirements(state["jd_text"])
    trace.append(
        f"[extract_requirements] Parsed must_have={reqs['must_have']}, "
        f"nice_to_have={reqs['nice_to_have']}, min_years={reqs['min_years_exp']}"
    )
    return {"requirements": reqs, "reasoning_trace": trace}


@traceable(name="search_resumes")
def search_resumes(state: AgentState) -> dict[str, Any]:
    """Node 3 (Round 1 Screening): Hybrid RAG search retrieves top 10 from 100 resumes."""
    reqs = state["requirements"]
    trace = list(state.get("reasoning_trace", []))
    rag = get_rag_index()
    total_pool = len(rag.candidates) if rag.candidates else 100

    query = (
        f"{reqs['role_title']} "
        f"{' '.join(reqs.get('must_have', []))} "
        f"{' '.join(reqs.get('nice_to_have', []))} "
        f"{reqs.get('min_years_exp', 0)} years experience"
    ).strip()

    top_10 = search_resumes_rag(query=query, top_k=10)

    # Load full resume text using Milestone 1 read_file for deep Round 2 analysis
    enriched_top_10: list[dict[str, Any]] = []
    for item in top_10:
        full = read_file(item["filepath"])
        enriched_top_10.append({
            **item,
            "full_text": full.get("content", item["snippet"]) if full.get("success") else item["snippet"],
        })

    names = [c["name"] for c in enriched_top_10]
    trace.append(f"[search_resumes | Round 1] Screened {total_pool} resumes -> Top 10: {names}")
    return {"initial_top_10": enriched_top_10, "reasoning_trace": trace}


@traceable(name="rank_candidates")
def rank_candidates(state: AgentState) -> dict[str, Any]:
    """Node 4 (Round 2 & 3): Deeply evaluate Top 10, score, decide HIRE/BORDERLINE/NO_HIRE, and track rank deltas."""
    reqs = state["requirements"]
    top_10 = state["initial_top_10"]
    prev_ranking = state.get("previous_ranking", [])
    trace = list(state.get("reasoning_trace", []))
    llm = get_llm()

    evaluations: list[dict[str, Any]] = []
    # Process in 2 batches of 5 to keep output sharp and stay safely within free-trial RPM limits
    for batch_start in range(0, len(top_10), 5):
        batch = top_10[batch_start : batch_start + 5]
        resumes_block = "\n\n===\n\n".join(
            f"CANDIDATE_ID: {c['candidate_id']} | NAME: {c['name']}\n{c['full_text'][:1800]}"
            for c in batch
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a senior hiring committee evaluator performing Round 2 & Round 3 screening. "
                    "Score each candidate 0-100 strictly against the Requirements:\n"
                    "- Missing a must_have skill or being below min_years_exp significantly lowers the score.\n"
                    "- Decision rules: HIRE (score >= 75 and all must-haves met), BORDERLINE (55-74 or 1 minor gap), NO_HIRE (< 55).\n"
                    "- Highlight concrete strengths and gaps for every candidate.\n"
                    "- For BORDERLINE candidates, provide specific actionable improvement_suggestions."
                ),
            },
            {
                "role": "user",
                "content": f"REQUIREMENTS:\n{reqs}\n\nCANDIDATES:\n{resumes_block}",
            },
        ]
        batch_res = llm.chat_json(messages, BatchEvaluation)
        evaluations.extend(e.model_dump() for e in batch_res.evaluations)

    # Deterministic sort by score descending and assign final rank
    evaluations.sort(key=lambda x: x["score"], reverse=True)
    for idx, cand in enumerate(evaluations, start=1):
        cand["rank"] = idx

    # Explain ranking changes if this is an iterative refinement pass
    ranking_changes = ""
    if prev_ranking:
        old_pos = {c["candidate_id"]: (c["rank"], c["score"]) for c in prev_ranking}
        deltas = []
        for c in evaluations:
            cid = c["candidate_id"]
            if cid in old_pos:
                old_r, old_s = old_pos[cid]
                diff = old_r - c["rank"]
                arrow = f"+{diff}" if diff > 0 else (str(diff) if diff < 0 else "0")
                deltas.append(
                    f"- **{c['name']}**: Rank #{old_r} -> #{c['rank']} ({arrow}) | Score {old_s} -> {c['score']} ({c['decision']}) — {c['reasoning']}"
                )
            else:
                deltas.append(f"- **{c['name']}**: Newly entered Top 10 at #{c['rank']} (Score {c['score']}) — {c['reasoning']}")
        ranking_changes = "\n".join(deltas)
        trace.append("[rank_candidates | Refinement] Computed rank deltas vs previous shortlist.")

    hire_cnt = sum(1 for c in evaluations if c["decision"] == "HIRE")
    border_cnt = sum(1 for c in evaluations if c["decision"] == "BORDERLINE")
    trace.append(
        f"[rank_candidates | Round 2 & 3] Evaluated {len(evaluations)} candidates -> "
        f"HIRE={hire_cnt}, BORDERLINE={border_cnt}, NO_HIRE={len(evaluations) - hire_cnt - border_cnt}"
    )
    return {
        "ranked_candidates": evaluations,
        "ranking_changes": ranking_changes,
        "reasoning_trace": trace,
    }


@traceable(name="generate_report")
def generate_report(state: AgentState) -> dict[str, Any]:
    """Node 5: Build detailed explainable match report and save via Milestone 1 write_file."""
    reqs = state["requirements"]
    ranked = state["ranked_candidates"]
    changes = state.get("ranking_changes", "")
    trace = list(state.get("reasoning_trace", []))

    lines = [
        f"# Candidate Screening & Match Report — {reqs['role_title']}",
        f"**Summary:** {reqs['summary']}",
        f"- **Must-Have:** {', '.join(reqs.get('must_have', [])) or 'None'}",
        f"- **Nice-to-Have:** {', '.join(reqs.get('nice_to_have', [])) or 'None'}",
        f"- **Minimum Experience:** {reqs.get('min_years_exp', 0)}+ years\n",
    ]

    if changes:
        lines.append("## Ranking Changes After Requirement Refinement")
        lines.append(changes + "\n")

    lines.append("## Final Shortlist Summary (Top 10 Screened from 100 Resumes)")
    lines.append("| Rank | Candidate | Exp (yrs) | Score | Decision | Matched Must-Haves | Missing Must-Haves |") 
    lines.append("|---|---|---|---|---|---|---|")
    for c in ranked:
        matched = ", ".join(c.get("matched_must_have", [])) or "-"
        missing = ", ".join(c.get("missing_must_have", [])) or "None"
        lines.append(
            f"| #{c['rank']} | {c['name']} (`{c['candidate_id']}`) | {c['years_experience']} | {c['score']}/100 | **{c['decision']}** | {matched} | {missing} |"
        )

    lines.append("\n## Detailed Candidate Explainability & Recommendations")
    for c in ranked:
        lines.append(f"### #{c['rank']} {c['name']} — {c['decision']} ({c['score']}/100)")
        lines.append(f"- **Strengths:** {'; '.join(c.get('strengths', [])) or 'None'}")
        lines.append(f"- **Gaps:** {'; '.join(c.get('gaps', [])) or 'None'}")
        lines.append(f"- **Reasoning:** {c.get('reasoning', '')}")
        if c["decision"] == "BORDERLINE" or c.get("improvement_suggestions"):
            sugg = "; ".join(c.get("improvement_suggestions", [])) or "Verify project depth during screening."
            lines.append(f"- **Improvement Suggestions (Borderline Guidance):** {sugg}")
        lines.append("")

    report_md = "\n".join(lines)
    saved = write_file("output/match_report.md", report_md)
    report_path = saved.get("filepath", "output/match_report.md")
    trace.append(f"[generate_report] Saved match report to {report_path} via fs_tools.write_file.")

    history = list(state.get("chat_history", []))
    history.append({"role": "assistant", "content": report_md})

    return {
        "report_markdown": report_md,
        "report_filepath": report_path,
        "response_text": report_md,
        "chat_history": history,
        "reasoning_trace": trace,
    }


@traceable(name="human_feedback_loop")
def human_feedback_loop(state: AgentState) -> dict[str, Any]:
    """Node 6: Classify human feedback to route to requirement refinement, follow-up Q&A, or END."""
    feedback = state.get("human_feedback", "").strip()
    trace = list(state.get("reasoning_trace", []))

    if not feedback or feedback.lower() in {"done", "exit", "quit", "stop", "approve", "looks good"}:
        trace.append("[human_feedback_loop] User finished session -> routing to END.")
        return {"next_action": "end", "reasoning_trace": trace}

    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "Classify the user's message in a candidate-screening conversation:\n"
                "- 'refine': User wants to add/remove/change required skills, experience years, or re-rank with new criteria.\n"
                "- 'followup': User asks a question, wants to compare candidates, asks why X ranked higher than Y, "
                "wants interview questions, or wants to read/search a resume.\n"
                "- 'end': User wants to finish or exit."
            ),
        },
        {"role": "user", "content": feedback},
    ]
    cls = llm.chat_json(messages, FeedbackClassification)
    trace.append(f"[human_feedback_loop] Classified feedback as '{cls.action}' ({cls.reason})")

    updates: dict[str, Any] = {"next_action": cls.action, "reasoning_trace": trace}
    if cls.action == "refine":
        updates["previous_ranking"] = state.get("ranked_candidates", [])
    return updates


@traceable(name="answer_followup")
def answer_followup(state: AgentState) -> dict[str, Any]:
    """Node 7: Handle interactive conversational queries using all 8 agent & file tools."""
    feedback = state.get("human_feedback", "").strip()
    reqs = state.get("requirements", {})
    ranked = state.get("ranked_candidates", [])
    changes = state.get("ranking_changes", "")
    trace = list(state.get("reasoning_trace", []))

    # Provide compact shortlist context so 'Why did John rank higher than Jane?' is super accurate
    shortlist_summary = [
        {
            "rank": c["rank"],
            "candidate_id": c["candidate_id"],
            "name": c["name"],
            "score": c["score"],
            "decision": c["decision"],
            "years_experience": c["years_experience"],
            "matched_must_have": c["matched_must_have"],
            "missing_must_have": c["missing_must_have"],
            "strengths": c["strengths"],
            "gaps": c["gaps"],
            "reasoning": c["reasoning"],
        }
        for c in ranked
    ]

    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an interactive AI recruiting assistant. Answer the user's question using the "
                "current shortlisted candidates AND your available tools.\n"
                "- For 'Compare top 3 side by side', call compare_candidates with the top 3 candidate_ids and format a Markdown table.\n"
                "- For 'Why did X rank higher than Y?', use the shortlist reasoning + compare_candidates([X, Y]) if helpful.\n"
                "- For 'Generate interview questions for X', call generate_interview_questions(candidate_id=X).\n"
                "- For searching/reading specific files, use search_resumes_rag, read_file, list_files, or search_in_file.\n\n"
                f"CURRENT REQUIREMENTS: {reqs}\n"
                f"CURRENT SHORTLIST: {shortlist_summary}\n"
                f"RECENT RANKING CHANGES: {changes or 'None'}"
            ),
        },
        {"role": "user", "content": feedback},
    ]

    answer, tool_logs = llm.run_tool_loop(messages, AGENT_TOOLS, execute_agent_tool)
    for log in tool_logs:
        trace.append(f"[answer_followup tool] {log}")
    trace.append("[answer_followup] Answered conversational query -> returning to human_feedback_loop.")

    history = list(state.get("chat_history", []))
    history.append({"role": "user", "content": feedback})
    history.append({"role": "assistant", "content": answer})

    return {
        "response_text": answer,
        "human_feedback": "",
        "chat_history": history,
        "reasoning_trace": trace,
    }


def route_feedback(state: AgentState) -> Literal["extract_requirements", "answer_followup", "__end__"]:
    action = state.get("next_action", "end")
    if action == "refine":
        return "extract_requirements"
    if action == "followup":
        return "answer_followup"
    return END


# --- 4. Build & Compile LangGraph ---
def build_agent_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("parse_jd", parse_jd)
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("search_resumes", search_resumes)
    workflow.add_node("rank_candidates", rank_candidates)
    workflow.add_node("generate_report", generate_report)
    workflow.add_node("human_feedback_loop", human_feedback_loop)
    workflow.add_node("answer_followup", answer_followup)

    workflow.add_edge(START, "parse_jd")
    workflow.add_edge("parse_jd", "extract_requirements")
    workflow.add_edge("extract_requirements", "search_resumes")
    workflow.add_edge("search_resumes", "rank_candidates")
    workflow.add_edge("rank_candidates", "generate_report")
    workflow.add_edge("generate_report", "human_feedback_loop")
    workflow.add_conditional_edges("human_feedback_loop", route_feedback)
    workflow.add_edge("answer_followup", "human_feedback_loop")

    return workflow.compile(checkpointer=MemorySaver(), interrupt_before=["human_feedback_loop"])


def export_state_diagram(app) -> tuple[str, str | None]:
    """Save LangGraph Mermaid text and (when online) PNG diagram to workspace/output/."""
    out_dir = ROOT / "workspace" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    mermaid_text = app.get_graph().draw_mermaid()
    mmd_path = out_dir / "state_diagram.mmd"
    mmd_path.write_text(mermaid_text, encoding="utf-8")

    png_path = out_dir / "state_diagram.png"
    try:
        png_bytes = app.get_graph().draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        return str(mmd_path), str(png_path)
    except Exception:
        return str(mmd_path), None


# --- 5. Simple CLI Chat Loop ---
def run_cli():
    app = build_agent_graph()
    config = {"configurable": {"thread_id": "cli_session_1"}}

    print("=== Resume Matching & Screening Agent (LangGraph CLI) ===")
    jd_input = input("Enter a Job Description, workspace JD file (e.g. jds/frontend_react.txt), or query:\n> ").strip()
    if not jd_input:
        return

    result = app.invoke({"jd_text": jd_input, "chat_history": [], "reasoning_trace": []}, config=config)
    print("\n" + result["response_text"])

    while True:
        feedback = input("\nFeedback / Follow-up (or 'done' to exit):\n> ").strip()
        app.update_state(config, {"human_feedback": feedback})
        result = app.invoke(None, config=config)
        if result.get("next_action") == "end" or feedback.lower() in {"done", "exit", "quit"}:
            print("Session ended. Report saved at:", result.get("report_filepath"))
            break
        print("\n" + result["response_text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume Matching & Screening LangGraph Agent")
    parser.add_argument("--diagram", action="store_true", help="Export Mermaid & PNG state machine diagram")
    args = parser.parse_args()

    if args.diagram:
        graph_app = build_agent_graph()
        mmd, png = export_state_diagram(graph_app)
        print(f"Saved Mermaid diagram: {mmd}")
        print(f"Saved PNG diagram: {png or 'Skipped (offline), use state_diagram.mmd'}")
    else:
        run_cli()
