"""Needs a real Postgres with pgvector (compose `db`); skipped when unreachable.
Documents are ingested through the real pipeline (docx/xlsx fixtures, fake embeddings)."""
import pytest
from datetime import datetime, timedelta, timezone

from sqlalchemy import text

from app.core.config import get_settings
from app.db.models import Document
from app.db.session import get_engine, session_scope
from app.ingestion import service, worker
from app.retrieval import RetrievalFilters, is_relevant, retrieve


def _docx(path, title, paras):
    import docx
    d = docx.Document()
    d.add_heading(title, 1)
    for p in paras:
        d.add_paragraph(p)
    d.save(str(path))
    return path


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres not reachable")
    from alembic import command
    from alembic.config import Config
    command.upgrade(Config("alembic.ini"), "head")

    tmp = tmp_path_factory.mktemp("retr")
    get_settings().UPLOAD_DIR = str(tmp / "uploads")
    with session_scope() as s:
        s.execute(text("DELETE FROM ingestion_jobs WHERE status='queued'"))
    specs = {
        "bio": ("bio_notes.docx", "Photosynthesis", [
            "Photosynthesis happens in the chloroplast where chlorophyll absorbs sunlight.",
            "The Calvin cycle fixes carbon dioxide into glucose."]),
        "fin": ("finance_policy.docx", "Invoices", [
            "Invoices must be paid within thirty days of receipt, otherwise a late fee applies.",
            "Refunds are processed by the accounting department."]),
        "geo": ("geography.docx", "Mountains", [
            "Mount Everest is the highest mountain above sea level, located in the Himalayas."]),
    }
    ids = {}
    with session_scope() as s:
        for key, (fn, title, paras) in specs.items():
            ids[key] = service.create_document(s, fn, _docx(tmp / fn, title, paras).read_bytes()).id
    while worker.run_once():
        pass
    xl = None
    with session_scope() as s:
        from tests.fixtures.builders import make_xlsx
        xl = service.create_document(s, "sales.xlsx", make_xlsx(tmp / "sales.xlsx").read_bytes()).id
    while worker.run_once():
        pass
    ids["xlsx"] = xl
    with session_scope() as s:
        s.get(Document, ids["bio"]).meta = {"tags": ["science", "draft"]}
        s.get(Document, ids["fin"]).meta = {"tags": ["policy"]}
        s.get(Document, ids["geo"]).meta = {"tags": ["science"]}
        s.get(Document, ids["geo"]).created_at = datetime(2020, 1, 1, tzinfo=timezone.utc)
        for k in ("bio", "fin", "geo", "xlsx"):
            assert s.get(Document, ids[k]).status in ("ready", "ready_with_warnings")
    yield ids
    with session_scope() as s:
        for i in ids.values():
            service.delete_document(s, i)


def _scope(ids, **kw):
    return RetrievalFilters(document_ids=list(ids.values()), **kw)


def test_keyword_question_finds_expected_chunk(corpus):
    res = retrieve("When must invoices be paid?", _scope(corpus), k=5)
    top_docs = [r.document_id for r in res]
    assert corpus["fin"] in top_docs and top_docs[0] == corpus["fin"]
    r = res[0]
    assert "thirty days" in r.text and r.document_name == "finance_policy.docx"
    assert r.fused_score > 0 and r.fts_score and r.vector_score is not None and r.rerank_score is None
    assert r.source_type in ("text", "table")


def test_results_sorted_by_fused_score_and_k_respected(corpus):
    res = retrieve("sunlight chloroplast glucose", _scope(corpus), k=2)
    assert len(res) <= 2
    assert [r.fused_score for r in res] == sorted((r.fused_score for r in res), reverse=True)
    assert res[0].document_id == corpus["bio"]


def test_filter_document_ids(corpus):
    res = retrieve("highest mountain Himalayas", RetrievalFilters(document_ids=[corpus["bio"]]), k=8)
    assert res and all(r.document_id == corpus["bio"] for r in res)


def test_filter_file_types(corpus):
    res = retrieve("Region R5 total", _scope(corpus, file_types=["xlsx"]), k=8)
    assert res and all(r.document_id == corpus["xlsx"] for r in res)
    assert all(r.sheet_name for r in res) and res[0].cell_range
    res = retrieve("Region R5 total", _scope(corpus, file_types=["docx"]), k=8)
    assert all(r.document_id != corpus["xlsx"] for r in res)


def test_filter_tags_all_required(corpus):
    res = retrieve("mountain chloroplast invoices", _scope(corpus, tags=["science"]), k=20)
    assert {r.document_id for r in res} == {corpus["bio"], corpus["geo"]}
    res = retrieve("mountain chloroplast invoices", _scope(corpus, tags=["science", "draft"]), k=20)
    assert {r.document_id for r in res} == {corpus["bio"]}
    assert retrieve("anything", _scope(corpus, tags=["nope"]), k=5) == []


def test_filter_date_range(corpus):
    cutoff = datetime(2021, 1, 1, tzinfo=timezone.utc)
    old = retrieve("mountain chloroplast invoices", _scope(corpus, created_to=cutoff), k=20)
    assert {r.document_id for r in old} == {corpus["geo"]}
    new = retrieve("mountain chloroplast invoices", _scope(corpus, created_from=cutoff), k=20)
    assert corpus["geo"] not in {r.document_id for r in new} and new


def test_only_ready_documents_searched(corpus):
    with session_scope() as s:
        s.get(Document, corpus["fin"]).status = "processing"
    try:
        res = retrieve("Invoices must be paid within thirty days", _scope(corpus), k=8)
        assert all(r.document_id != corpus["fin"] for r in res)
    finally:
        with session_scope() as s:
            s.get(Document, corpus["fin"]).status = "ready"


def test_unrelated_question_not_relevant(corpus):
    res = retrieve("zebra quantum helicopter", _scope(corpus), k=5)
    assert all((r.fts_score or 0) == 0 for r in res)
    assert all((r.vector_score or 0) < 0.3 for r in res)
    assert not is_relevant(res)
    assert is_relevant(retrieve("When must invoices be paid?", _scope(corpus), k=5))


def test_empty_query_and_websearch_operators(corpus):
    assert retrieve("   ", _scope(corpus)) == []
    res = retrieve('"late fee" -chloroplast', _scope(corpus), k=5)
    assert res and res[0].document_id == corpus["fin"]
