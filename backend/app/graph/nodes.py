"""Graph nodes. `make_nodes(llm, retriever)` closes over the providers so tests can inject fakes."""
import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import UUID

from app.citations import validate_from_db
from app.core.config import get_settings
from app.core.providers import RAG_ANSWER_SCHEMA, REWRITE_SCHEMA, LLMProvider
from app.db.models import Conversation, Message
from app.db.session import session_scope
from app.retrieval import RetrievalFilters, RetrievedChunk, is_relevant
from app.retrieval import retrieve as default_retrieve

from . import prompts
from .state import RagState

log = logging.getLogger("graph")

FALLBACK_MESSAGE = "I couldn't find this in the uploaded documents."
_WS = re.compile(r"\s+")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


# --- (de)serialisation of retrieval results -------------------------------------------------------------------------
def chunk_to_dict(c: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": str(c.chunk_id), "document_id": str(c.document_id), "document_name": c.document_name,
        "page_number": c.page_number, "page_label": c.page_label, "sheet_name": c.sheet_name,
        "cell_range": c.cell_range, "section_path": c.section_path, "source_type": c.source_type, "text": c.text,
        "scores": {"vector": c.vector_score, "fts": c.fts_score, "fused": c.fused_score, "rerank": c.rerank_score},
    }


def filters_from_dict(d: dict[str, Any] | None) -> RetrievalFilters:
    d = d or {}
    def dt(v):
        return datetime.fromisoformat(v) if isinstance(v, str) else v
    return RetrievalFilters(
        document_ids=[UUID(str(x)) for x in d["document_ids"]] if d.get("document_ids") else None,
        file_types=d.get("file_types") or None, created_from=dt(d.get("created_from")),
        created_to=dt(d.get("created_to")), tags=d.get("tags") or None)


def _as_retrieved(d: dict[str, Any]) -> RetrievedChunk:
    s = d.get("scores", {})
    return RetrievedChunk(
        chunk_id=UUID(d["chunk_id"]), document_id=UUID(d["document_id"]), document_name=d["document_name"],
        page_number=d["page_number"], page_label=d.get("page_label"), sheet_name=d.get("sheet_name"),
        cell_range=d.get("cell_range"), section_path=d.get("section_path"), source_type=d.get("source_type", "text"),
        text=d["text"], vector_score=s.get("vector"), fts_score=s.get("fts"), fused_score=s.get("fused") or 0.0,
        rerank_score=s.get("rerank"))


# --- pure helpers (unit-tested without DB) ----------------------------------------------------------------------------
def prepare_context(retrieved: list[dict[str, Any]], *, max_chunks: int, token_budget: int) -> list[dict[str, Any]]:
    """Dedupe (same chunk id or identical normalised text), keep the best-ranked chunks within the token budget,
    order them for reading (documents by best rank, then page), and label them S1..Sn."""
    seen_ids, seen_text, picked, used = set(), set(), [], 0
    for rank, c in enumerate(retrieved):
        key = _WS.sub(" ", c["text"]).strip().casefold()
        if c["chunk_id"] in seen_ids or key in seen_text:
            continue
        cost = estimate_tokens(c["text"])
        if picked and (len(picked) >= max_chunks or used + cost > token_budget):
            continue
        seen_ids.add(c["chunk_id"])
        seen_text.add(key)
        used += cost
        picked.append((rank, c))
    doc_rank: dict[str, int] = {}
    for rank, c in picked:
        doc_rank.setdefault(c["document_id"], rank)
    picked.sort(key=lambda rc: (doc_rank[rc[1]["document_id"]], rc[1]["page_number"] or 0, rc[0]))
    return [{"label": f"S{i}", **{k: c[k] for k in ("chunk_id", "document_name", "page_number", "page_label",
                                                      "sheet_name", "text")}}
            for i, (_, c) in enumerate(picked, 1)]


def format_sources(context: list[dict[str, Any]]) -> str:
    lines = []
    for c in context:
        meta = f"document: {c['document_name']}"
        if c.get("sheet_name"):
            meta += f", sheet: {c['sheet_name']}"
        if c.get("page_number") is not None:
            meta += f", page: {c['page_number']}"
        lines.append(f"[{c['label']}] ({meta}) {c['text']}")
    return "\n".join(lines)


def suggest_documents(retrieved: list[dict[str, Any]], limit: int = 3) -> list[str]:
    names: list[str] = []
    for c in retrieved:
        if c["document_name"] not in names:
            names.append(c["document_name"])
    return names[:limit]


def parse_draft(raw: str) -> dict[str, Any]:
    """Parse the LLM's JSON; anything unusable becomes an 'unanswerable' draft."""
    try:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```\w*\s*|\s*```$", "", text)
        data = json.loads(text)
        return data if isinstance(data, dict) else {"answerable": False}
    except (ValueError, AttributeError):
        return {"answerable": False, "parse_error": True}


def persist_turn(conversation_id: str, question: str, answer: str, status: str, citations: list[dict],
                 trace: dict[str, Any]) -> None:
    """Store the user question and the assistant answer (with citations) in `messages`."""
    now = datetime.now(timezone.utc)
    with session_scope() as s:
        s.add(Message(conversation_id=UUID(conversation_id), role="user", content=question, created_at=now))
        s.add(Message(conversation_id=UUID(conversation_id), role="assistant", content=answer, status=status,
                      citations=citations, trace=trace, created_at=now + timedelta(milliseconds=1)))


def build_trace(state: RagState) -> dict[str, Any]:
    return {
        "standalone_query": state.get("standalone_query"),
        "retrieved": [{"chunk_id": c["chunk_id"], "scores": c["scores"]} for c in state.get("retrieved", [])],
        "decision_node": state.get("decision_node"),
        "context_sources": state.get("context_sources", {}),
        "suggestions": state.get("suggestions", []),
        "validation": state.get("validation", {}),
    }


# --- nodes ------------------------------------------------------------------------------------------------------------
def make_nodes(llm: LLMProvider, retriever: Callable[..., list[RetrievedChunk]] = default_retrieve) -> dict[str, Callable]:
    cfg = get_settings

    def load_history(state: RagState) -> dict:
        n = cfg().CHAT_HISTORY_MESSAGES
        with session_scope() as s:
            conv = s.get(Conversation, UUID(state["conversation_id"]))
            msgs = list(conv.messages[-n:]) if conv and n > 0 else []
            history = [{"role": m.role, "content": m.content} for m in msgs]
        # also resets everything left over from the previous turn in the checkpoint
        return {"messages": history, "standalone_query": state["question"], "retrieved": [], "context_sources": {},
                "context": [], "draft": {}, "answer": "", "citations": [], "status": "", "decision_node": "",
                "suggestions": [], "validation": {}}

    def rewrite_query(state: RagState) -> dict:
        hist = "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"])
        prompt = f"Conversation history:\n{hist}\nFollow-up Question: {state['question']}"
        raw = llm.complete([{"role": "system", "content": prompts.REWRITE_SYSTEM},
                            {"role": "user", "content": prompt}], REWRITE_SCHEMA)
        try:
            q = str(json.loads(raw).get("standalone_query") or "").strip()
        except ValueError:
            q = ""
        return {"standalone_query": q or state["question"]}

    def retrieve(state: RagState) -> dict:
        found = retriever(state["standalone_query"], filters_from_dict(state.get("filters")), k=cfg().RETRIEVAL_K)
        return {"retrieved": [chunk_to_dict(c) for c in found]}

    def rerank(state: RagState) -> dict:
        """Final ordering. Cross-encoder / LLM reranking already ran inside retrieve() (RERANKER setting); here the
        list is ordered by rerank score (when present) then fused score, and cut to what the context can hold."""
        items = sorted(state["retrieved"], key=lambda c: (c["scores"]["rerank"] is None,
                                                          -(c["scores"]["rerank"] or 0), -(c["scores"]["fused"] or 0)))
        return {"retrieved": items[: max(cfg().CONTEXT_MAX_CHUNKS * 2, 1)]}

    def check_relevance(state: RagState) -> dict:
        if is_relevant([_as_retrieved(c) for c in state["retrieved"]]):
            return {}
        return {"decision_node": "check_relevance", "suggestions": suggest_documents(state["retrieved"])}

    def prepare(state: RagState) -> dict:
        ctx = prepare_context(state["retrieved"], max_chunks=cfg().CONTEXT_MAX_CHUNKS,
                              token_budget=cfg().CONTEXT_TOKEN_BUDGET)
        return {"context": ctx, "context_sources": {c["label"]: c["chunk_id"] for c in ctx}}

    def generate_answer(state: RagState) -> dict:
        user = f"Sources:\n{format_sources(state['context'])}\nQuestion: {state['standalone_query']}"
        raw = llm.complete([{"role": "system", "content": prompts.ANSWER_SYSTEM},
                            {"role": "user", "content": user}], RAG_ANSWER_SCHEMA)
        return {"draft": parse_draft(raw)}

    def validate_citations(state: RagState) -> dict:
        with session_scope() as s:
            res = validate_from_db(state["draft"], state["context_sources"], s)
        info = {"ok": res.ok, "reason": res.reason, "rejected": res.rejected, "sentences_total": res.sentences_total,
                "sentences_kept": res.sentences_kept}
        if res.ok:
            return {"answer": res.answer, "citations": res.citations, "status": "answered", "validation": info}
        return {"decision_node": "validate_citations", "validation": info,
                "suggestions": suggest_documents(state["retrieved"])}

    def finalize(state: RagState) -> dict:
        out = {"decision_node": "finalize", "status": "answered"}
        persist_turn(state["conversation_id"], state["question"], state["answer"], "answered", state["citations"],
                     build_trace({**state, **out}))
        return out

    def fallback(state: RagState) -> dict:
        out = {"answer": FALLBACK_MESSAGE, "status": "fallback", "citations": []}
        persist_turn(state["conversation_id"], state["question"], FALLBACK_MESSAGE, "fallback", [],
                     build_trace({**state, **out}))
        return out

    return {"load_history": load_history, "rewrite_query": rewrite_query, "retrieve": retrieve, "rerank": rerank,
            "check_relevance": check_relevance, "prepare_context": prepare, "generate_answer": generate_answer,
            "validate_citations": validate_citations, "finalize": finalize, "fallback": fallback}
