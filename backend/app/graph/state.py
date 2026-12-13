from typing import Any, TypedDict


class RagState(TypedDict, total=False):
    """State of one chat turn. Only JSON-serialisable values (it is stored by the checkpointer)."""
    conversation_id: str
    messages: list[dict[str, str]]  # history [{role, content}], oldest first (without the current question)
    question: str
    standalone_query: str
    filters: dict[str, Any]  # RetrievalFilters fields
    retrieved: list[dict[str, Any]]  # [{chunk_id, document_id, document_name, ..., text, scores}]
    context_sources: dict[str, str]  # {"S1": chunk_id}: the ONLY chunks the answer may cite this turn
    context: list[dict[str, Any]]  # [{label, chunk_id, document_name, page_number, text}] sent to the LLM
    draft: dict[str, Any]  # raw LLM JSON
    answer: str
    citations: list[dict[str, Any]]
    status: str  # answered | fallback
    # trace / bookkeeping
    decision_node: str
    suggestions: list[str]
    validation: dict[str, Any]
