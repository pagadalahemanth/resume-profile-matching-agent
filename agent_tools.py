"""Agent tools for requirement extraction, candidate comparison, screening questions, RAG, and files."""

import json
from typing import Any, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fs_tools import list_files, read_file, search_in_file, write_file
from llm_helper import LLMClient
from rag_tools import get_rag_index, search_resumes_rag

_LLM: LLMClient | None = None


def get_llm() -> LLMClient:
    global _LLM
    if _LLM is None:
        _LLM = LLMClient()
    return _LLM


# --- Pydantic Output Schemas ---
class JobRequirements(BaseModel):
    role_title: str = Field(description="Short job title or search focus")
    min_years_exp: int = Field(default=0, ge=0, description="Minimum years of experience requested")
    must_have: list[str] = Field(default_factory=list, description="Mandatory skills/qualifications")
    nice_to_have: list[str] = Field(default_factory=list, description="Preferred or bonus skills")
    summary: str = Field(description="One-sentence summary of the hiring requirements")


class CandidateComparisonResult(BaseModel):
    compared_candidates: list[dict[str, Any]] = Field(
        description="List of dicts with name, candidate_id, years_experience, key_skills, strengths, gaps"
    )
    winner: str = Field(description="Name of the stronger overall match")
    comparison_summary: str = Field(description="Clear side-by-side explanation of why one ranks higher")


class InterviewGuide(BaseModel):
    candidate_name: str
    technical_questions: list[str] = Field(description="4-5 technical questions targeting skills and gaps")
    behavioral_questions: list[str] = Field(description="2-3 behavioral/experience verification questions")
    focus_areas: list[str] = Field(description="Key gaps or claims to verify during screening")


# --- Helper to resolve candidate_id OR partial candidate name like 'John' or 'Jane' ---
def _resolve_candidate_profile(identifier: str) -> dict[str, Any] | None:
    rag = get_rag_index()
    if not rag.candidates:
        rag.build()
    needle = identifier.strip().lower()
    if needle in rag.candidates:
        return rag.candidates[needle]
    for cid, profile in rag.candidates.items():
        if needle in cid or needle in profile["name"].lower():
            return profile
    return None


# --- Core Part A Tools ---
def extract_requirements(jd: str) -> dict[str, Any]:
    """Parse a Job Description or natural language query into must-have vs nice-to-have requirements."""
    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert technical recruiter. Extract structured requirements from the job "
                "description or hiring query. Separate mandatory skills (must_have) from preferred/bonus "
                "skills (nice_to_have). Keep each item concise (2-5 words max, e.g., 'Python or Java', "
                "'MongoDB', 'AWS', 'System Design', 'Secure Coding'). "
                "If the user specifies years like '3+ years', set min_years_exp=3."
            ),
        },
        {"role": "user", "content": f"Job Description / Query:\n{jd}"},
    ]
    parsed = llm.chat_json(messages, JobRequirements)
    return parsed.model_dump()


def compare_candidates(candidate_ids: list[str]) -> dict[str, Any]:
    """Compare 2 or more candidates head-to-head using their full resumes."""
    profiles = []
    missing = []
    for cid in candidate_ids:
        prof = _resolve_candidate_profile(cid)
        if prof:
            profiles.append(prof)
        else:
            missing.append(cid)

    if len(profiles) < 2:
        return {
            "success": False,
            "error": f"Need at least 2 valid candidates to compare. Could not find: {missing}",
        }

    resumes_blob = "\n\n---\n\n".join(
        f"CANDIDATE_ID: {p['candidate_id']} | NAME: {p['name']}\n{p['content'][:2200]}"
        for p in profiles
    )
    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "Compare these candidates side by side strictly using facts in their resumes. "
                "Highlight years of experience, core technical skills, strengths, and gaps."
            ),
        },
        {"role": "user", "content": f"Candidates to compare:\n\n{resumes_blob}"},
    ]
    res = llm.chat_json(messages, CandidateComparisonResult)
    return {"success": True, **res.model_dump()}


def generate_interview_questions(candidate_id: str) -> dict[str, Any]:
    """Generate tailored technical and behavioral screening questions for a specific candidate."""
    prof = _resolve_candidate_profile(candidate_id)
    if not prof:
        return {"success": False, "error": f"Candidate not found: {candidate_id}"}

    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "Generate practical screening interview questions tailored to this candidate's resume. "
                "Probe depth on their listed projects/skills AND verify areas that look shallow or missing."
            ),
        },
        {
            "role": "user",
            "content": f"Candidate: {prof['name']}\nResume:\n{prof['content'][:2500]}",
        },
    ]
    guide = llm.chat_json(messages, InterviewGuide)
    return {"success": True, "candidate_id": prof["candidate_id"], **guide.model_dump()}


# --- Pydantic Input Validation Schemas for LLM Tool Calling ---
class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractReqInput(_ToolInput):
    jd: str = Field(min_length=1, description="Job description text or search request")


class SearchRagInput(_ToolInput):
    query: str = Field(min_length=1, description="Semantic + keyword search query for resumes")
    top_k: int = Field(default=10, ge=1, le=20, description="Number of candidates to retrieve")


class CompareInput(_ToolInput):
    candidate_ids: list[str] = Field(min_length=2, description="List of candidate IDs or names to compare")


class InterviewQInput(_ToolInput):
    candidate_id: str = Field(min_length=1, description="Candidate ID or name (e.g., john_carter or John)")


class ReadFileInput(_ToolInput):
    filepath: str = Field(min_length=1, description="Workspace-relative path such as resumes/riya_sharma.pdf")


class ListFilesInput(_ToolInput):
    directory: str = Field(min_length=1, description="Directory inside workspace, e.g., resumes")
    extension: str | None = Field(default=None, description="Optional extension filter like .pdf or .txt")


class SearchInFileInput(_ToolInput):
    filepath: str = Field(min_length=1)
    keyword: str = Field(min_length=1)


class WriteFileInput(_ToolInput):
    filepath: str = Field(min_length=1, description="Output path inside workspace, e.g., output/notes.txt")
    content: str


def _tool_schema(name: str, description: str, model: Type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": model.model_json_schema(),
        },
    }


TOOL_REGISTRY: dict[str, tuple[Type[BaseModel], Any]] = {
    "extract_requirements": (ExtractReqInput, extract_requirements),
    "search_resumes_rag": (SearchRagInput, search_resumes_rag),
    "compare_candidates": (CompareInput, compare_candidates),
    "generate_interview_questions": (InterviewQInput, generate_interview_questions),
    "read_file": (ReadFileInput, read_file),
    "list_files": (ListFilesInput, list_files),
    "search_in_file": (SearchInFileInput, search_in_file),
    "write_file": (WriteFileInput, write_file),
}

AGENT_TOOLS = [
    _tool_schema("extract_requirements", "Parse must-have vs nice-to-have requirements from a JD.", ExtractReqInput),
    _tool_schema("search_resumes_rag", "Hybrid RAG search across all 100 resumes returning top matches.", SearchRagInput),
    _tool_schema("compare_candidates", "Compare 2 or more candidates side by side using their full resumes.", CompareInput),
    _tool_schema("generate_interview_questions", "Create tailored technical and behavioral screening questions for a candidate.", InterviewQInput),
    _tool_schema("read_file", "Read full text and metadata of a resume or file inside workspace.", ReadFileInput),
    _tool_schema("list_files", "List files in a workspace directory such as resumes or output.", ListFilesInput),
    _tool_schema("search_in_file", "Case-insensitive keyword search inside a specific resume file.", SearchInFileInput),
    _tool_schema("write_file", "Save text or reports inside workspace/output/.", WriteFileInput),
]


def execute_agent_tool(tool_name: str, arguments_json: str) -> Any:
    """Validate tool arguments with Pydantic and execute the requested tool safely."""
    if tool_name not in TOOL_REGISTRY:
        return {"success": False, "error": f"Unknown tool: {tool_name}"}
    model_cls, fn = TOOL_REGISTRY[tool_name]
    try:
        args = json.loads(arguments_json or "{}")
        validated = model_cls.model_validate(args)
        return fn(**validated.model_dump())
    except ValidationError as exc:
        return {"success": False, "error": f"Invalid tool arguments: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
