from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True)
class RetrievalFilters:
    """All fields optional; combined with AND.

    document_ids: restrict to these documents.      file_types: e.g. ["pdf", "docx"].
    created_from / created_to: documents.created_at >= from, < to (half-open).
    tags: document must have ALL of these tags, stored in documents.metadata->'tags' (JSON array of strings).
    """
    document_ids: list[UUID] | None = None
    file_types: list[str] | None = None
    created_from: datetime | None = None
    created_to: datetime | None = None
    tags: list[str] | None = None


@dataclass
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    document_name: str
    page_number: int | None
    page_label: str | None
    sheet_name: str | None
    cell_range: str | None
    section_path: str | None
    source_type: str
    text: str
    vector_score: float | None = None   # cosine similarity (1 - distance); None if not in vector top-N
    fts_score: float | None = None      # ts_rank_cd; None if not in FTS top-N
    fused_score: float = 0.0            # RRF score
    rerank_score: float | None = None   # [0,1] when a reranker ran
    extra: dict = field(default_factory=dict)
