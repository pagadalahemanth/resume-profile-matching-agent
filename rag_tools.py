"""Milestone 2-style Hybrid RAG tool (FAISS + BM25 + RRF) over workspace/resumes/."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from fs_tools import list_files, read_file

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "faiss_index"
FAISS_PATH = INDEX_DIR / "resumes.faiss"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
CANDIDATES_PATH = INDEX_DIR / "candidates.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric + hyphen tokenizer (keeps terms like Next.js or React-Native)."""
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


def _extract_candidate_name(content: str, filename_stem: str) -> str:
    """Extract human-readable candidate name from resume header lines or filename."""
    for line in content.splitlines():
        clean = line.strip()
        if not clean or "DEMO RESUME" in clean.upper() or clean.startswith("#"):
            continue
        if 2 <= len(clean.split()) <= 4 and "@" not in clean:
            return clean
    return filename_stem.replace("_", " ").title()


def _chunk_resume(text: str, max_chars: int = 900) -> list[str]:
    """Split a resume into clean paragraph chunks while keeping sections together."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


class ResumeRAGIndex:
    """Hybrid FAISS + BM25 + RRF search index over all resumes in workspace/resumes/."""

    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.index: faiss.Index | None = None
        self.chunks: list[dict[str, Any]] = []
        self.candidates: dict[str, dict[str, Any]] = {}
        self.bm25: BM25Okapi | None = None
        self._load_if_exists()

    def _load_if_exists(self):
        faiss_file = self.index_dir / "resumes.faiss"
        chunks_file = self.index_dir / "chunks.json"
        cand_file = self.index_dir / "candidates.json"
        if faiss_file.exists() and chunks_file.exists() and cand_file.exists():
            self.index = faiss.read_index(str(faiss_file))
            self.chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
            self.candidates = json.loads(cand_file.read_text(encoding="utf-8"))
            self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def build(self) -> int:
        """Load every resume using Milestone 1 fs_tools and build FAISS + BM25 indexes."""
        files = list_files("resumes")
        chunk_records: list[dict[str, Any]] = []
        candidate_map: dict[str, dict[str, Any]] = {}

        for f in files:
            if "error" in f:
                continue
            res = read_file(f["filepath"])
            if not res.get("success") or not res.get("content"):
                continue

            stem = Path(f["name"]).stem
            candidate_id = stem.lower()
            name = _extract_candidate_name(res["content"], stem)
            content = res["content"]

            candidate_map[candidate_id] = {
                "candidate_id": candidate_id,
                "name": name,
                "filepath": res["filepath"],
                "content": content,
            }

            for idx, chunk_text in enumerate(_chunk_resume(content), start=1):
                chunk_records.append({
                    "chunk_id": f"{candidate_id}:{idx}",
                    "candidate_id": candidate_id,
                    "name": name,
                    "filepath": res["filepath"],
                    "text": f"Candidate: {name}\n{chunk_text}",
                })

        if not chunk_records:
            raise RuntimeError("No resumes found in workspace/resumes/. Run scripts/generate_resumes.py first.")

        embeddings = self.embedder.encode([c["text"] for c in chunk_records], normalize_embeddings=True)
        emb_matrix = np.array(embeddings, dtype="float32")

        index = faiss.IndexFlatIP(emb_matrix.shape[1])
        index.add(emb_matrix)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_dir / "resumes.faiss"))
        (self.index_dir / "chunks.json").write_text(json.dumps(chunk_records, indent=2), encoding="utf-8")
        (self.index_dir / "candidates.json").write_text(json.dumps(candidate_map, indent=2), encoding="utf-8")

        self._load_if_exists()
        print(f"Indexed {len(candidate_map)} resumes ({len(chunk_records)} chunks) into FAISS & BM25.")
        return len(candidate_map)

    def search(self, query: str, top_k: int = 10, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Hybrid FAISS + BM25 + RRF search returning top_k unique candidates."""
        if self.index is None or self.bm25 is None:
            self.build()

        pool_n = min(len(self.chunks), max(top_k * 5, 40))

        # 1. Semantic search via FAISS Inner Product (cosine similarity on normalized vectors)
        q_emb = np.array(self.embedder.encode([query], normalize_embeddings=True), dtype="float32")
        sem_scores, sem_indices = self.index.search(q_emb, pool_n)
        sem_ranks: dict[int, tuple[int, float]] = {}
        for rank, (idx, score) in enumerate(zip(sem_indices[0], sem_scores[0]), start=1):
            if idx >= 0:
                sem_ranks[int(idx)] = (rank, float(score))

        # 2. Lexical search via BM25Okapi
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_order = np.argsort(bm25_scores)[::-1][:pool_n]
        kw_ranks: dict[int, tuple[int, float]] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            if bm25_scores[idx] > 0:
                kw_ranks[int(idx)] = (rank, float(bm25_scores[idx]))

        # 3. Reciprocal Rank Fusion aggregated per unique candidate_id
        candidate_hits: dict[str, dict[str, Any]] = {}
        all_chunk_indices = set(sem_ranks.keys()) | set(kw_ranks.keys())

        for idx in all_chunk_indices:
            ch = self.chunks[idx]
            cid = ch["candidate_id"]
            rrf = 0.0
            s_score = 0.0
            b_score = 0.0
            if idx in sem_ranks:
                r, s_score = sem_ranks[idx]
                rrf += 1.0 / (rrf_k + r)
            if idx in kw_ranks:
                r, b_score = kw_ranks[idx]
                rrf += 1.0 / (rrf_k + r)

            if cid not in candidate_hits:
                candidate_hits[cid] = {
                    "candidate_id": cid,
                    "name": ch["name"],
                    "filepath": ch["filepath"],
                    "rrf_score": rrf,
                    "semantic_score": round(s_score, 4),
                    "bm25_score": round(b_score, 4),
                    "snippet": ch["text"][:300],
                }
            else:
                candidate_hits[cid]["rrf_score"] = max(candidate_hits[cid]["rrf_score"], rrf)
                candidate_hits[cid]["semantic_score"] = max(candidate_hits[cid]["semantic_score"], round(s_score, 4))
                candidate_hits[cid]["bm25_score"] = max(candidate_hits[cid]["bm25_score"], round(b_score, 4))

        ranked = sorted(candidate_hits.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
        for item in ranked:
            item["rrf_score"] = round(item["rrf_score"], 5)
        return ranked


_INDEX_INSTANCE: ResumeRAGIndex | None = None


def get_rag_index() -> ResumeRAGIndex:
    global _INDEX_INSTANCE
    if _INDEX_INSTANCE is None:
        _INDEX_INSTANCE = ResumeRAGIndex()
    return _INDEX_INSTANCE


def search_resumes_rag(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Search all indexed resumes using hybrid FAISS + BM25 + RRF retrieval."""
    return get_rag_index().search(query=query, top_k=top_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or test Resume Hybrid RAG Index")
    parser.add_argument("--build", action="store_true", help="Index all resumes from workspace/resumes/")
    parser.add_argument("--query", type=str, help="Test a hybrid search query")
    args = parser.parse_args()

    idx = get_rag_index()
    if args.build:
        idx.build()
    if args.query:
        print(json.dumps(idx.search(args.query, top_k=10), indent=2))
