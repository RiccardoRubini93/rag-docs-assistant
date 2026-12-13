from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

DocumentStatus = Literal["queued", "processing", "ready", "ready_with_warnings", "failed"]


class Document(BaseModel):
    id: UUID
    name: str
    mime_type: str | None = None
    size_bytes: int | None = None
    page_count: int | None = None
    status: DocumentStatus
    warnings: list[str] = []
    error: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class DocumentList(BaseModel):
    items: list[Document]
    total: int


class PageInfo(BaseModel):
    document_id: UUID
    page_number: int
    page_label: str | None = None
    text: str
    image_url: str | None = None


class OcrPage(BaseModel):
    page_number: int
    page_label: str | None = None
    is_scanned: bool
    ocr_confidence: float | None = None  # 0-100, only for pages read by OCR
    text: str
    suspicious: list[str] = []  # tokens worth re-checking by eye (e.g. a broken number such as "2./5")


class OcrResult(BaseModel):
    document_id: UUID
    document_name: str
    pages: list[OcrPage]


class Citation(BaseModel):
    document_id: UUID
    document_name: str
    page_number: int | None = None
    page_label: str | None = None
    sheet_name: str | None = None
    cell_range: str | None = None
    section: str | None = None
    excerpt: str
    chunk_id: str


class ChatFilters(BaseModel):
    """Optional retrieval filters; all combined with AND."""
    document_ids: list[UUID] | None = Field(default=None, description="Restrict to these documents")
    file_types: list[Literal["pdf", "docx", "xlsx"]] | None = Field(default=None, description="Restrict to file types")
    created_from: datetime | None = Field(default=None, description="Documents uploaded at or after this time")
    created_to: datetime | None = Field(default=None, description="Documents uploaded before this time")
    tags: list[str] | None = Field(default=None, description="Documents having ALL of these tags")


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={"examples": [
            {"message": "When must invoices be paid?"},
            {"message": "And what happens if it is late?", "conversation_id": "3f1f6b0e-2b5e-4f43-9a52-0d3c7b8a1c11",
             "filters": {"file_types": ["docx"]}},
        ]})
    question: str = Field(
        min_length=1, max_length=4000, validation_alias=AliasChoices("message", "question"),
        description="The user's question. `question` is accepted as an alias.")
    conversation_id: UUID | None = Field(
        default=None, description="Continue this conversation (follow-ups are rewritten into standalone queries). "
                                  "Omit to start a new one; the new id is returned.")
    filters: ChatFilters | None = Field(default=None, description="Retrieval filters")
    document_ids: list[UUID] | None = Field(
        default=None, description="Shortcut for `filters.document_ids` (kept for the web UI)")


class ChatResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "conversation_id": "3f1f6b0e-2b5e-4f43-9a52-0d3c7b8a1c11",
        "answer": "Invoices must be paid within thirty days of receipt. [1]",
        "status": "answered",
        "citations": [{
            "document_id": "0b9f7c0e-5f3a-4f0e-8d7e-2f6a9d3c1b22", "document_name": "finance_policy.docx",
            "page_number": 1, "page_label": None, "sheet_name": None, "cell_range": None, "section": "Invoices",
            "excerpt": "Invoices must be paid within thirty days of receipt, otherwise a late fee applies.",
            "chunk_id": "7c1d4a52-9f0b-4b1c-a1d2-6e3f5a7b8c90"}],
        "suggestions": [],
        "trace": {"standalone_query": "When must invoices be paid?",
                  "retrieved": [{"chunk_id": "7c1d4a52-9f0b-4b1c-a1d2-6e3f5a7b8c90",
                                 "scores": {"vector": 0.61, "fts": 0.2, "fused": 0.032, "rerank": None}}],
                  "decision_node": "finalize"}}]})
    conversation_id: UUID
    answer: str = Field(description="Answer text with [n] markers matching `citations[n-1]`; or the fixed fallback message")
    status: Literal["answered", "fallback"] = Field(
        description="`fallback` = nothing reliable found: fixed message, no citations")
    citations: list[Citation] = Field(default=[], description="Verified against the database; empty on fallback")
    suggestions: list[str] = Field(default=[], description="On fallback: names of the closest documents, if any")
    trace: dict[str, Any] = Field(
        default_factory=dict,
        description="Debug info: standalone_query, retrieved[{chunk_id, scores}], decision_node "
                    "(check_relevance | validate_citations | finalize), validation details")


class Message(BaseModel):
    id: UUID
    role: Literal["user", "assistant"]
    content: str
    status: Literal["answered", "fallback"] | None = None
    citations: list[Citation] = []
    created_at: datetime


class Conversation(BaseModel):
    """`messages` is empty in list responses; use GET /conversations/{id} for the full history."""
    id: UUID
    title: str | None = None
    created_at: datetime
    messages: list[Message] = []


class ConversationList(BaseModel):
    items: list[Conversation]
    total: int


class Error(BaseModel):
    detail: str


class Health(BaseModel):
    status: Literal["ok"]
    database: Literal["ok"]
