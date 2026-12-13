"""Needs a real Postgres with pgvector (compose `db`); skipped automatically when unreachable.
Run in the api container: `docker compose exec api pytest tests/unit/ingestion/test_job_lifecycle.py`."""
import pytest
from sqlalchemy import select, text

from app.core.config import get_settings
from app.db.models import Chunk, Document, IngestionJob, Page
from app.db.session import get_engine, session_scope
from app.ingestion import service, worker
from tests.fixtures.builders import make_docx, make_pdf, make_xlsx


@pytest.fixture(scope="module", autouse=True)
def migrated():
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres not reachable")
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "UPLOAD_DIR", str(tmp_path / "uploads"))
    with session_scope() as s:  # isolate: only our jobs should be in the queue
        s.execute(text("DELETE FROM ingestion_jobs WHERE status='queued'"))


def _add(tmp_path, name, builder):
    p = builder(tmp_path / name)
    with session_scope() as s:
        return service.create_document(s, name, p.read_bytes()).id


@pytest.mark.parametrize("name,builder", [("a.pdf", make_pdf), ("a.docx", make_docx), ("a.xlsx", make_xlsx)])
def test_lifecycle_ready(tmp_path, name, builder):
    doc_id = _add(tmp_path, name, builder)
    with session_scope() as s:
        assert s.get(Document, doc_id).status == "queued"
        job = s.scalars(select(IngestionJob).where(IngestionJob.document_id == doc_id)).one()
        assert job.status == "queued" and job.attempts == 0
    assert worker.run_once() is True
    with session_scope() as s:
        d = s.get(Document, doc_id)
        assert d.status == "ready" and d.page_count >= 1 and d.error is None
        job = s.scalars(select(IngestionJob).where(IngestionJob.document_id == doc_id)).one()
        assert job.status == "ready" and job.attempts == 1 and job.finished_at is not None
        chunks = s.scalars(select(Chunk).where(Chunk.document_id == doc_id)).all()
        assert chunks and all(c.embedding is not None for c in chunks)
        pages = {p.page_number: p for p in s.scalars(select(Page).where(Page.document_id == doc_id))}
        for c in chunks:
            if c.source_type == "text":
                assert pages[c.page_number].text[c.char_start:c.char_end] == c.text
    assert worker.run_once() is False  # queue drained


def test_failure_is_recorded_and_reprocess_recovers(tmp_path):
    with session_scope() as s:
        doc_id = service.create_document(s, "bad.pdf", b"not a pdf").id
    assert worker.run_once() is True
    with session_scope() as s:
        d = s.get(Document, doc_id)
        assert d.status == "failed" and d.error
        assert s.scalars(select(IngestionJob).where(IngestionJob.document_id == doc_id)).one().status == "failed"
    good = make_pdf(tmp_path / "g.pdf").read_bytes()
    with session_scope() as s:
        d = s.get(Document, doc_id)
        open(d.storage_path, "wb").write(good)
        service.reprocess_document(s, doc_id)
    worker.run_once()
    with session_scope() as s:
        assert s.get(Document, doc_id).status == "ready"


def test_delete_removes_rows_vectors_and_file(tmp_path):
    from pathlib import Path

    doc_id = _add(tmp_path, "a.docx", make_docx)
    worker.run_once()
    with session_scope() as s:
        path = Path(s.get(Document, doc_id).storage_path)
        assert path.exists()
        assert service.delete_document(s, doc_id)
    assert not path.exists()
    with session_scope() as s:
        assert s.scalar(select(Chunk).where(Chunk.document_id == doc_id).limit(1)) is None
        assert s.scalar(select(Page).where(Page.document_id == doc_id).limit(1)) is None


def test_stale_processing_job_is_requeued(tmp_path):
    doc_id = _add(tmp_path, "a.docx", make_docx)
    with session_scope() as s:
        job = s.scalars(select(IngestionJob).where(IngestionJob.document_id == doc_id)).one()
        job.status = "processing"
        s.flush()
        s.execute(text("UPDATE ingestion_jobs SET updated_at = now() - interval '1 hour' WHERE id=:i"), {"i": job.id})
    assert worker.run_once() is True
    with session_scope() as s:
        assert s.get(Document, doc_id).status == "ready"
