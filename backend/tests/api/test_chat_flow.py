"""End to end: upload -> worker -> chat -> citations that resolve to real chunks. Fake LLM + embeddings."""
import uuid

import pytest
from sqlalchemy import select

from app.db.models import Chunk, Message
from app.db.session import session_scope
from app.graph import FALLBACK_MESSAGE

API = "/api/v1"


def _chat(client, q, cid=None, **kw):
    body = {"message": q, **kw}
    if cid:
        body["conversation_id"] = cid
    r = client.post(f"{API}/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _assert_citations_real(citations):
    assert citations
    with session_scope() as s:
        for c in citations:
            chunk = s.get(Chunk, uuid.UUID(c["chunk_id"]))
            assert chunk is not None
            assert str(chunk.document_id) == c["document_id"]
            assert " ".join(c["excerpt"].split()).casefold() in " ".join(chunk.text.split()).casefold()
            assert c["page_number"] == chunk.page_number


def test_answer_with_resolvable_citations(client, corpus):
    r = _chat(client, "When must invoices be paid?")
    assert r["status"] == "answered"
    assert r["citations"][0]["document_name"] == "finance_policy.docx"
    assert "thirty days" in r["citations"][0]["excerpt"]
    assert "[1]" in r["answer"]
    _assert_citations_real(r["citations"])
    t = r["trace"]
    assert t["standalone_query"] == "When must invoices be paid?" and t["decision_node"] == "finalize"
    assert t["retrieved"] and set(t["retrieved"][0]) == {"chunk_id", "scores"}


def test_pdf_citation_has_page_and_file_endpoint(client, corpus):
    r = _chat(client, "What must forklift operators wear?")
    assert r["status"] == "answered"
    c = r["citations"][0]
    assert c["document_name"] == "warehouse.pdf" and c["page_number"] == 2
    _assert_citations_real(r["citations"])
    page = client.get(f"{API}/documents/{c['document_id']}/pages/2").json()
    assert c["excerpt"] in page["text"]
    f = client.get(f"{API}/documents/{c['document_id']}/file")
    assert f.status_code == 200 and f.headers["content-type"] == "application/pdf"
    assert f.headers["content-disposition"].startswith("inline") and f.content.startswith(b"%PDF")


def test_followup_is_rewritten_and_answered(client, corpus):
    first = _chat(client, "When must invoices be paid?")
    cid = first["conversation_id"]
    second = _chat(client, "And what happens if it is late?", cid)
    assert second["conversation_id"] == cid
    sq = second["trace"]["standalone_query"]
    assert sq != "And what happens if it is late?" and "invoices" in sq.lower()
    assert second["status"] == "answered"
    assert "late fee" in second["citations"][0]["excerpt"]
    _assert_citations_real(second["citations"])
    conv = client.get(f"{API}/conversations/{cid}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "user", "assistant"]
    assert conv["messages"][3]["citations"][0]["chunk_id"] == second["citations"][0]["chunk_id"]
    assert any(c["id"] == cid for c in client.get(f"{API}/conversations").json()["items"])


def test_unanswerable_question_falls_back(client, corpus):
    r = _chat(client, "What is the airspeed velocity of an unladen swallow?")
    assert r["status"] == "fallback" and r["answer"] == FALLBACK_MESSAGE
    assert r["citations"] == [] and r["trace"]["decision_node"] in ("check_relevance", "validate_citations")
    cid = r["conversation_id"]
    msgs = client.get(f"{API}/conversations/{cid}").json()["messages"]
    assert msgs[-1]["status"] == "fallback" and msgs[-1]["citations"] == []


def test_adversarial_llm_is_rejected(client, corpus, monkeypatch):
    from app.core.config import get_settings
    from app.graph import builder
    monkeypatch.setattr(get_settings(), "FAKE_LLM_MODE", "adversarial")
    builder.get_graph.cache_clear()
    try:
        r = _chat(client, "When must invoices be paid?")
    finally:
        builder.get_graph.cache_clear()
    assert r["status"] == "fallback" and r["citations"] == [] and r["answer"] == FALLBACK_MESSAGE
    assert r["trace"]["decision_node"] == "validate_citations"
    reasons = {x["reason"] for x in r["trace"]["validation"]["rejected"]}
    assert "source_not_in_context" in reasons


def test_filters_restrict_documents(client, corpus):
    r = _chat(client, "When must invoices be paid?", filters={"document_ids": [corpus["hr_handbook.docx"]]})
    assert r["status"] == "fallback"
    r = _chat(client, "When must invoices be paid?", document_ids=[corpus["finance_policy.docx"]])
    assert r["status"] == "answered"


def test_checkpoint_and_messages_persisted(client, corpus):
    from app.graph import get_checkpointer
    r = _chat(client, "How many vacation days do employees accrue?")
    cid = r["conversation_id"]
    cp = get_checkpointer().get_tuple({"configurable": {"thread_id": cid}})
    assert cp is not None and cp.checkpoint["channel_values"]["status"] == "answered"
    with session_scope() as s:
        n = s.scalars(select(Message).where(Message.conversation_id == uuid.UUID(cid))).all()
        assert len(n) == 2


def test_chat_unknown_conversation_404_and_validation(client, corpus):
    assert client.post(f"{API}/chat", json={"message": "hi", "conversation_id": str(uuid.uuid4())}).status_code == 404
    assert client.post(f"{API}/chat", json={"message": ""}).status_code == 422
    assert client.post(f"{API}/chat", json={"question": "legacy field name works"}).status_code == 200
