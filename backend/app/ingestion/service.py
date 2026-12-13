"""Repository/service functions used by the API routers. All take an open SQLAlchemy Session; the caller commits
(use `app.db.session_scope()`)."""
import hashlib
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document, IngestionJob, Page

MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


class UnsupportedFileType(ValueError):
    pass


def _safe_name(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/")) or "upload"
    return re.sub(r"[^\w.\- ]", "_", base)


def create_document(session: Session, filename: str, content: bytes | BinaryIO,
                    mime_type: str | None = None) -> Document:
    """Store the file under UPLOAD_DIR/<id>/, insert the document (queued) and enqueue an ingestion job."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in MIME:
        raise UnsupportedFileType(f"Unsupported file type '.{ext}'. Supported: pdf, docx, xlsx")
    data = content if isinstance(content, bytes) else content.read()
    doc_id = uuid.uuid4()
    dest = Path(get_settings().UPLOAD_DIR) / str(doc_id) / _safe_name(filename)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        doc = Document(id=doc_id, filename=_safe_name(filename), file_type=ext, mime_type=mime_type or MIME[ext],
                       size=len(data), sha256=hashlib.sha256(data).hexdigest(), storage_path=str(dest),
                       status="queued", meta={})
        session.add(doc)
        session.flush()
        session.add(IngestionJob(document_id=doc_id, status="queued", attempts=0))
        session.flush()
    except Exception:
        shutil.rmtree(dest.parent, ignore_errors=True)
        raise
    return doc


def list_documents(session: Session, limit: int = 100, offset: int = 0) -> tuple[list[Document], int]:
    total = session.scalar(select(func.count()).select_from(Document)) or 0
    items = session.scalars(select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)).all()
    return list(items), total


def get_document(session: Session, document_id: uuid.UUID) -> Document | None:
    return session.get(Document, document_id)


def get_pages(session: Session, document_id: uuid.UUID) -> list[Page]:
    return list(session.scalars(select(Page).where(Page.document_id == document_id).order_by(Page.page_number)))


def get_page(session: Session, document_id: uuid.UUID, page_number: int) -> Page | None:
    return session.get(Page, (document_id, page_number))


def delete_document(session: Session, document_id: uuid.UUID) -> bool:
    """Delete the document row (pages, chunks incl. vectors and jobs go via ON DELETE CASCADE) and its file.
    Returns False if it does not exist. The file is removed after the DB flush; if the caller's commit later
    fails an orphan-less DB row may point to a missing file (acceptable for local use)."""
    doc = session.get(Document, document_id)
    if doc is None:
        return False
    folder = Path(doc.storage_path).parent
    session.delete(doc)
    session.flush()
    if folder.name == str(document_id):
        shutil.rmtree(folder, ignore_errors=True)
    else:
        Path(doc.storage_path).unlink(missing_ok=True)
    return True


def reprocess_document(session: Session, document_id: uuid.UUID) -> Document | None:
    """Clear pages and chunks, reset status and enqueue a new job."""
    doc = session.get(Document, document_id, with_for_update=True)
    if doc is None:
        return None
    session.query(Chunk).filter(Chunk.document_id == document_id).delete()
    session.query(Page).filter(Page.document_id == document_id).delete()
    doc.status, doc.error, doc.page_count, doc.meta = "queued", None, None, {}
    session.add(IngestionJob(document_id=document_id, status="queued", attempts=0))
    session.flush()
    return doc
