import logging
from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.dbcheck import check_database
from app.core.providers import ProviderError
from app.db.models import Conversation as ConversationRow
from app.db.models import Message as MessageRow
from app.db.session import session_scope
from app.ingestion import service as docs
from app.ingestion.ocr.quality import find_suspicious_numbers

from . import schemas
from .deps import require_api_key

log = logging.getLogger("api")
router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])

ERR = {"model": schemas.Error}
R401 = {401: {**ERR, "description": "Missing/invalid `X-API-Key` (only when API_KEY is configured)"}}
R404 = {404: {**ERR, "description": "Not found"}}
MAGIC = {"pdf": (b"%PDF",), "docx": (b"PK\x03\x04",), "xlsx": (b"PK\x03\x04",)}


def _doc_out(d) -> schemas.Document:
    return schemas.Document(
        id=d.id, name=d.filename, mime_type=d.mime_type, size_bytes=d.size, page_count=d.page_count, status=d.status,
        warnings=[str(w) for w in (d.meta or {}).get("warnings", [])], error=d.error, created_at=d.created_at,
        updated_at=d.updated_at)


def _404(what: str = "Document"):
    raise HTTPException(status_code=404, detail=f"{what} not found")


# --- system ---------------------------------------------------------------------------------------------------------
@router.get("/health", response_model=schemas.Health, responses={503: {**ERR, "description": "Database unreachable"}},
            tags=["system"], summary="Health check")
def health():
    """Liveness + DB check. 503 when the database is unreachable."""
    if not check_database():
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok", "database": "ok"}


# --- documents ------------------------------------------------------------------------------------------------------
@router.post("/documents", response_model=schemas.Document, status_code=202, tags=["documents"],
             summary="Upload a document",
             responses={**R401, 413: {**ERR, "description": "File larger than MAX_UPLOAD_MB"},
                        415: {**ERR, "description": "Not a PDF, DOCX or XLSX file (by extension or content)"},
                        422: {**ERR, "description": "No `file` part"}})
async def upload_document(file: UploadFile = File(..., description="PDF, DOCX or XLSX file")):
    """Upload one file (multipart field `file`). Accepts **PDF, DOCX, XLSX** up to `MAX_UPLOAD_MB` (default 50 MB).
    Returns 202 immediately with `status: queued`; the worker extracts, chunks and embeds it asynchronously.
    Poll `GET /documents/{id}` until the status is `ready`, `ready_with_warnings` or `failed`."""
    limit = get_settings().MAX_UPLOAD_MB * 1024 * 1024
    name = file.filename or "upload"
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in MAGIC:
        raise HTTPException(status_code=415, detail=f"Unsupported file type '.{ext}'. Supported: pdf, docx, xlsx")
    buf = bytearray()
    while chunk := await file.read(1024 * 1024):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(status_code=413, detail=f"File too large (max {get_settings().MAX_UPLOAD_MB} MB)")
    if not buf.startswith(MAGIC[ext]):
        raise HTTPException(status_code=415, detail=f"File content is not a valid .{ext} file")
    with session_scope() as s:
        doc = docs.create_document(s, name, bytes(buf))
        return _doc_out(doc)


@router.get("/documents", response_model=schemas.DocumentList, tags=["documents"], summary="List documents",
            responses=R401)
def list_documents(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Newest first, with processing status and warnings."""
    with session_scope() as s:
        items, total = docs.list_documents(s, limit, offset)
        return {"items": [_doc_out(d) for d in items], "total": total}


@router.get("/documents/{document_id}", response_model=schemas.Document, tags=["documents"],
            summary="Get a document", responses={**R401, **R404})
def get_document(document_id: UUID):
    """Status (`queued|processing|ready|ready_with_warnings|failed`), page count, warnings (e.g. low OCR confidence)
    and the error message when `failed`."""
    with session_scope() as s:
        d = docs.get_document(s, document_id)
        if d is None:
            _404()
        return _doc_out(d)


@router.delete("/documents/{document_id}", status_code=204, tags=["documents"], summary="Delete a document",
               responses={**R401, **R404})
def delete_document(document_id: UUID):
    """Deletes the document, its pages, chunks/vectors, jobs and the stored file."""
    with session_scope() as s:
        if not docs.delete_document(s, document_id):
            _404()


@router.post("/documents/{document_id}/reprocess", response_model=schemas.Document, status_code=202,
             tags=["documents"], summary="Reprocess a document", responses={**R401, **R404})
def reprocess_document(document_id: UUID):
    """Drops pages and chunks and queues the file for ingestion again (e.g. after a failure)."""
    with session_scope() as s:
        d = docs.reprocess_document(s, document_id)
        if d is None:
            _404()
        return _doc_out(d)


@router.get("/documents/{document_id}/file", tags=["documents"], summary="Original file (inline)",
            responses={**R401, **R404, 200: {"description": "The original bytes, `Content-Disposition: inline` so "
                                                            "browsers can show it and honour `#page=N` for PDFs",
                                             "content": {"application/octet-stream": {}}}})
def download_document_file(document_id: UUID):
    with session_scope() as s:
        d = docs.get_document(s, document_id)
        if d is None:
            _404()
        path, name, mime = Path(d.storage_path), d.filename, d.mime_type
    if not path.is_file():
        _404("File")
    return FileResponse(path, media_type=mime or "application/octet-stream", filename=name,
                        content_disposition_type="inline")


@router.get("/documents/{document_id}/pages/{n}", response_model=schemas.PageInfo, tags=["documents"],
            summary="Extracted text of one page", responses={**R401, **R404})
def get_document_page(document_id: UUID, n: int):
    """Page `n` (1-based; PDF page, XLSX sheet, DOCX = page 1) as stored after extraction — the text citations
    point into."""
    with session_scope() as s:
        p = docs.get_page(s, document_id, n) if n >= 1 else None
        if p is None:
            _404("Page")
        return schemas.PageInfo(document_id=p.document_id, page_number=p.page_number, page_label=p.page_label,
                                text=p.text)


@router.get("/documents/{document_id}/ocr", response_model=schemas.OcrResult, tags=["documents"],
            summary="OCR result per page", responses={**R401, **R404})
def get_document_ocr(document_id: UUID):
    """Extracted text of every page with its OCR flag and confidence (0-100). Pages read from the text layer have
    `is_scanned=false` and no confidence. `suspicious` lists tokens that look like OCR mistakes."""
    with session_scope() as s:
        d = docs.get_document(s, document_id)
        if d is None:
            _404()
        pages = [schemas.OcrPage(page_number=p.page_number, page_label=p.page_label, is_scanned=p.is_scanned,
                                 ocr_confidence=p.ocr_confidence, text=p.text,
                                 suspicious=find_suspicious_numbers(p.text) if p.is_scanned else [])
                 for p in docs.get_pages(s, document_id)]
        return schemas.OcrResult(document_id=d.id, document_name=d.filename, pages=pages)


# --- chat -----------------------------------------------------------------------------------------------------------
def _filters_dict(body: schemas.ChatRequest) -> dict:
    f = body.filters.model_dump(mode="json", exclude_none=True) if body.filters else {}
    if body.document_ids and "document_ids" not in f:
        f["document_ids"] = [str(i) for i in body.document_ids]
    return f


@router.post("/chat", response_model=schemas.ChatResponse, tags=["chat"], summary="Ask a question",
             responses={**R401, **R404, 503: {**ERR, "description": "LLM/embedding provider unavailable"}})
def chat(body: schemas.ChatRequest):
    """Runs the RAG graph: (rewrite follow-up) → hybrid retrieval → relevance check → answer → **citation validation**.
    Every citation is verified against the database (the quote exists in the cited chunk); unverifiable claims are
    dropped. When nothing reliable is found, `status` is `fallback`, the answer is
    *"I couldn't find this in the uploaded documents."* and `citations` is empty.
    Pass the returned `conversation_id` back for follow-up questions."""
    from app.graph import run_chat_turn

    with session_scope() as s:
        if body.conversation_id is None:
            conv = ConversationRow(title=body.question.strip()[:60])
            s.add(conv)
            s.flush()
        else:
            conv = s.get(ConversationRow, body.conversation_id)
            if conv is None:
                _404("Conversation")
        cid = str(conv.id)
    try:
        state = run_chat_turn(cid, body.question, _filters_dict(body))
    except ProviderError as e:
        raise HTTPException(status_code=503, detail=str(e))
    trace = {"standalone_query": state.get("standalone_query"),
             "retrieved": [{"chunk_id": c["chunk_id"], "scores": c["scores"]} for c in state.get("retrieved", [])],
             "decision_node": state.get("decision_node"), "validation": state.get("validation", {})}
    return schemas.ChatResponse(
        conversation_id=UUID(cid), answer=state["answer"], status=state["status"], citations=state["citations"],
        suggestions=state.get("suggestions", []) if state["status"] == "fallback" else [], trace=trace)


def _msg_out(m: MessageRow) -> schemas.Message:
    return schemas.Message(id=m.id, role=m.role, content=m.content, status=m.status, citations=m.citations or [],
                           created_at=m.created_at)


@router.get("/conversations", response_model=schemas.ConversationList, tags=["chat"], summary="List conversations",
            responses=R401)
def list_conversations(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    """Newest first; `messages` is empty here (fetch one conversation for its history)."""
    with session_scope() as s:
        total = s.scalar(select(func.count()).select_from(ConversationRow)) or 0
        rows = s.scalars(select(ConversationRow).order_by(ConversationRow.created_at.desc())
                         .limit(limit).offset(offset)).all()
        return {"items": [schemas.Conversation(id=c.id, title=c.title, created_at=c.created_at) for c in rows],
                "total": total}


@router.get("/conversations/{conversation_id}", response_model=schemas.Conversation, tags=["chat"],
            summary="Get a conversation with its messages", responses={**R401, **R404})
def get_conversation(conversation_id: UUID):
    """Messages oldest first; assistant messages carry their verified citations."""
    with session_scope() as s:
        c = s.get(ConversationRow, conversation_id)
        if c is None:
            _404("Conversation")
        return schemas.Conversation(id=c.id, title=c.title, created_at=c.created_at,
                                    messages=[_msg_out(m) for m in c.messages])
