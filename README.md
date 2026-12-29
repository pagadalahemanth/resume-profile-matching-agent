# Resume Matching & Candidate Screening Agent (LangGraph)

A simple, modular **LangGraph** multi-round candidate screening agent combining Milestone 1 file-system tools (`fs_tools.py`), Milestone 2-style Hybrid RAG (`FAISS + BM25 + RRF` over 100 resumes), Pydantic structured outputs, iterative requirement refinement, explainable match reports, and a Streamlit conversational UI.

## State Machine Diagram
```mermaid
flowchart TD
    START([START]) --> parse_jd[Parse JD / Natural Query]
    parse_jd --> extract_requirements[Extract Requirements]
    extract_requirements --> search_resumes[Round 1: Hybrid RAG Top 10 of 100]
    search_resumes --> rank_candidates[Round 2 & 3: Deep Rank & Hire Decision]
    rank_candidates --> generate_report[Generate Explainable Report]
    generate_report --> human_feedback_loop{Human Feedback Loop}
    human_feedback_loop -->|refine| extract_requirements
    human_feedback_loop -->|followup| answer_followup[Answer via Agent Tools]
    answer_followup --> human_feedback_loop
    human_feedback_loop -->|end| END([END])
```

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env          # Add COHERE_API_KEY (or OPENROUTER_API_KEY)

python scripts/generate_resumes.py   # Creates 100 resumes + 3 sample JDs
python rag_tools.py --build          # Indexes all 100 resumes in FAISS + BM25
python matching_agent.py --diagram   # Exports state_diagram.mmd / .png
streamlit run app.py                 # Launches Chat UI
python tests/test_scenarios.py       # Runs all 6 test scenarios
```

---

## Part 6: 5–6 Minute Demo Video Checklist
1. **0:00 – 0:45 (Architecture & Diagram):** Show `workspace/resumes/` (100 PDF/DOCX/TXT resumes), open the **LangGraph State Machine Diagram** in the Streamlit sidebar, and briefly explain `AgentState` and the conditional feedback loop.
2. **0:45 – 2:15 (Multi-Round Screening):** Paste `jds/frontend_react_senior.txt` (or `Find me candidates with React and 3+ years experience`). Show **Tab 2 (Round 1: Top 10 of 100)**, **Tab 1 (Round 2 & 3: `HIRE` / `BORDERLINE` / `NO_HIRE`, Strengths, Gaps, Borderline Improvement Suggestions)**, and **Tab 3 (Agent Reasoning Trail)**.
3. **2:15 – 3:45 (Conversational Tool Calling):** Ask `Compare the top 3 matches side by side`, then `Why did John rank higher than Jane?`, then `Generate screening interview questions for John Carter`. Highlight **Agent Reasoning** showing `compare_candidates` and `generate_interview_questions` being invoked.
4. **3:45 – 5:15 (Iterative Refinement Mid-Conversation):** Type `Actually make TypeScript and Next.js must-have and raise minimum experience to 5 years`. Show the **Requirements** JSON update in the sidebar, the new **Ranking Changes** delta explanation (`#old -> #new`), and the updated saved file `workspace/output/match_report.md`.
5. **5:15 – 5:45 (Automated Test Flows):** Briefly run or show the terminal output of `python tests/test_scenarios.py` passing all 6 conversation scenarios."}
