"""Process one document: extract -> chunk -> embed -> store. No queue logic here (see worker.py)."""
import logging
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.core.providers import EmbeddingProvider, get_embedding_provider
from app.db.models import Chunk, Document, Page

from .chunker import chunk_pages
from .extractors import extract

log = logging.getLogger("ingestion")
EMBED_BATCH = 64


def process_document(session: Session, doc: Document, embedder: EmbeddingProvider | None = None) -> str:
    """Rebuilds pages/chunks for `doc` and returns the final status (ready | ready_with_warnings).
    Raises on failure; the caller records the error."""
    embedder = embedder or get_embedding_provider()
    extracted = extract(Path(doc.storage_path), doc.file_type)
    chunks = chunk_pages(extracted.pages)

    session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    session.execute(delete(Page).where(Page.document_id == doc.id))
    for p in extracted.pages:
        session.add(Page(document_id=doc.id, page_number=p.page_number, page_label=p.page_label,
                         sheet_name=p.sheet_name, text=p.text, is_scanned=p.is_scanned,
                         ocr_confidence=p.ocr_confidence))
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        vectors = embedder.embed([c.text for c in batch])
        for c, v in zip(batch, vectors):
            session.add(Chunk(
                document_id=doc.id, page_number=c.page_number, page_label=c.page_label, sheet_name=c.sheet_name,
                cell_range=c.cell_range, section_path=c.section_path, paragraph_index=c.paragraph_index,
                bbox=c.bbox, source_type=c.source_type, char_start=c.char_start, char_end=c.char_end,
                text=c.text, token_count=c.token_count, embedding=v, meta=c.meta))
    warnings = list(extracted.warnings)
    if not any(p.text.strip() or p.tables for p in extracted.pages):
        warnings.append("no extractable text found")
    doc.page_count = len(extracted.pages)
    doc.meta = {**extracted.metadata, "warnings": warnings}
    doc.error = None
    return "ready_with_warnings" if warnings else "ready"
