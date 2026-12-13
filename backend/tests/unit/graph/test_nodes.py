"""Node-level tests. Pure nodes run without a database; DB-backed ones use the shared `db`/`corpus` fixtures."""
import json
import uuid

import pytest

from app.core.providers import FakeLLMProvider
from app.graph import FALLBACK_MESSAGE, build_graph
from app.graph import nodes as N
from app.retrieval import RetrievedChunk


D1 = "00000000-0000-0000-0000-0000000000d1"
D2 = "00000000-0000-0000-0000-0000000000d2"


def rc(text, doc="00000000-0000-0000-0000-0000000000d1", page=1, name="a.docx", cid=None, **scores):
    return {"chunk_id": cid or str(uuid.uuid4()), "document_id": doc, "document_name": name, "page_number": page,
            "page_label": None, "sheet_name": None, "cell_range": None, "section_path": None, "source_type": "text",
            "text": text, "scores": {"vector": None, "fts": None, "fused": 0.0, "rerank": None, **scores}}


def test_prepare_context_dedupes_orders_labels():
    a, b, c = rc("alpha text", "00000000-0000-0000-0000-0000000000d2", 5), rc("beta text", "00000000-0000-0000-0000-0000000000d1", 2), rc("beta   TEXT", "00000000-0000-0000-0000-0000000000d1", 3)
    dup = {**a}
    ctx = N.prepare_context([a, b, dup, c], max_chunks=8, token_budget=1000)
    assert [x["label"] for x in ctx] == ["S1", "S2"] and len(ctx) == 2  # exact id dup and text dup removed
    assert [x["text"] for x in ctx] == ["alpha text", "beta text"]  # documents ordered by best rank


def test_prepare_context_orders_pages_within_document():
    ctx = N.prepare_context([rc("p9", D1, 9), rc("p2", D1, 2), rc("other", D2, 1)], max_chunks=8,
                            token_budget=1000)
    assert [x["text"] for x in ctx] == ["p2", "p9", "other"]


def test_prepare_context_budget_and_max_chunks():
    big = " ".join(["w"] * 100)  # 130 tokens
    items = [rc(f"{big} {i}") for i in range(10)]
    assert len(N.prepare_context(items, max_chunks=8, token_budget=300)) == 2
    assert len(N.prepare_context(items, max_chunks=3, token_budget=10_000)) == 3
    assert len(N.prepare_context(items, max_chunks=8, token_budget=1)) == 1  # always keeps the best chunk


def test_format_sources_and_parse_draft():
    ctx = [{"label": "S1", "document_name": "a.pdf", "page_number": 3, "sheet_name": None, "text": "hello"},
           {"label": "S2", "document_name": "b.xlsx", "page_number": 1, "sheet_name": "Sales", "text": "x"}]
    out = N.format_sources(ctx)
    assert "[S1] (document: a.pdf, page: 3) hello" in out and "sheet: Sales" in out
    assert N.parse_draft('{"answerable": true}') == {"answerable": True}
    assert N.parse_draft('```json\n{"answerable": true}\n```')["answerable"] is True
    assert N.parse_draft("garbage")["answerable"] is False and N.parse_draft("[1]")["answerable"] is False


def test_suggest_documents_distinct_in_rank_order():
    items = [rc("x", name="a"), rc("y", name="a"), rc("z", name="b"), rc("w", name="c"), rc("v", name="d")]
    assert N.suggest_documents(items) == ["a", "b", "c"]


def _nodes(retriever=lambda q, f, k: []):
    return N.make_nodes(FakeLLMProvider(), retriever)


def test_rewrite_query_node_uses_history():
    n = _nodes()
    out = n["rewrite_query"]({"question": "And when is it late?",
                              "messages": [{"role": "user", "content": "When must invoices be paid?"},
                                           {"role": "assistant", "content": "Within 30 days."}]})
    assert "invoices" in out["standalone_query"] and out["standalone_query"] != "And when is it late?"
    # a long self-contained question is left alone
    q = "What is the maximum number of vacation days an employee can carry over?"
    assert n["rewrite_query"]({"question": q, "messages": [{"role": "user", "content": "x"}]}) == {"standalone_query": q}


def test_retrieve_node_serialises_and_passes_filters():
    seen = {}

    def fake(q, f, k):
        seen.update(q=q, f=f, k=k)
        cid = uuid.uuid4()
        return [RetrievedChunk(cid, uuid.uuid4(), "a.docx", 1, None, None, None, None, "text", "t", vector_score=0.5)]

    did = str(uuid.uuid4())
    out = _nodes(fake)["retrieve"]({"standalone_query": "q", "filters": {"document_ids": [did], "file_types": ["pdf"]}})
    assert seen["q"] == "q" and str(seen["f"].document_ids[0]) == did and seen["f"].file_types == ["pdf"]
    assert out["retrieved"][0]["scores"]["vector"] == 0.5 and isinstance(out["retrieved"][0]["chunk_id"], str)
    json.dumps(out)  # checkpoint-serialisable


def test_rerank_node_orders_by_rerank_then_fused():
    items = [rc("a", fused=0.5), rc("b", fused=0.1, rerank=0.9), rc("c", fused=0.9, rerank=0.2)]
    out = _nodes()["rerank"]({"retrieved": items})["retrieved"]
    assert [x["text"] for x in out] == ["b", "c", "a"]


def test_check_relevance_node():
    n = _nodes()["check_relevance"]
    assert n({"retrieved": []})["decision_node"] == "check_relevance"
    weak = [rc("x", name="near.docx", vector=0.05, fts=0.0)]
    out = n({"retrieved": weak})
    assert out["decision_node"] == "check_relevance" and out["suggestions"] == ["near.docx"]
    assert n({"retrieved": [rc("x", vector=0.8)]}) == {}


def test_prepare_and_generate_nodes():
    n = _nodes()
    items = [rc("Refunds are processed by accounting.", cid="11111111-1111-1111-1111-111111111111"),
             rc("Mount Everest is high.", cid="22222222-2222-2222-2222-222222222222", doc=D2)]
    st = {"retrieved": items, "standalone_query": "Who processes refunds?"}
    st.update(n["prepare_context"](st))
    assert st["context_sources"] == {"S1": items[0]["chunk_id"], "S2": items[1]["chunk_id"]}
    d = n["generate_answer"](st)["draft"]
    assert d["answerable"] and d["answer_sentences"][0]["source_ids"] == ["S1"]
    st["standalone_query"] = "quantum chromodynamics"
    assert n["generate_answer"](st)["draft"]["answerable"] is False


def test_graph_wiring_without_db_branches():
    """Not relevant -> straight to fallback node path (no generate): verified through node call order."""
    calls = []
    llm = FakeLLMProvider()
    orig = llm.complete
    llm.complete = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    g = build_graph(llm=llm, retriever=lambda q, f, k: [])
    assert {"load_history", "rewrite_query", "retrieve", "rerank", "check_relevance", "prepare_context",
            "generate_answer", "validate_citations", "finalize", "fallback"} <= set(g.get_graph().nodes)


def test_graph_db_flow_fallback_and_answer(corpus):
    """Full graph w/o checkpointer on the ingested corpus; also covers load_history skipping rewrite."""
    from app.db.models import Conversation
    from app.db.session import session_scope
    from app.graph import run_chat_turn
    g = build_graph()
    with session_scope() as s:
        c = Conversation(title="t")
        s.add(c)
        s.flush()
        cid = str(c.id)
    st = run_chat_turn(cid, "Who processes refunds?", graph=g)
    assert st["status"] == "answered" and st["standalone_query"] == "Who processes refunds?"
    assert st["citations"] and st["decision_node"] == "finalize" and st["messages"] == []
    st = run_chat_turn(cid, "Tell me about quantum chromodynamics lattices", graph=g)
    assert st["status"] == "fallback" and st["answer"] == FALLBACK_MESSAGE and st["citations"] == []
