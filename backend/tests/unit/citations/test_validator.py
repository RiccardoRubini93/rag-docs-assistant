"""Validator tests; no database needed (ChunkInfo objects stand in for DB rows)."""
import json

from app.citations.validator import ChunkInfo, find_quote, validate
from app.core.providers import RAG_ANSWER_SCHEMA, FakeLLMProvider

T1 = "Invoices must be paid within thirty days of receipt. A late fee of two percent applies after that."
T2 = "Vacation days expire on March 31.\nRemote work needs approval."
PAGE = "x" * 500


def chunks():
    return {
        "c1": ChunkInfo("c1", "d1", "policy.docx", T1, page_number=1, page_label="i", section="Invoices",
                        char_start=10, char_end=10 + len(T1), page_text=PAGE),
        "c2": ChunkInfo("c2", "d2", "hr.pdf", T2, page_number=4, sheet_name=None, page_text=PAGE),
    }


SRC = {"S1": "c1", "S2": "c2"}


def draft(sentences, quotes, answerable=True):
    return {"answerable": answerable, "answer_sentences": sentences, "quotes": quotes}


def test_valid_citation_metadata_from_db_only():
    d = draft([{"text": "Pay within thirty days.", "source_ids": ["S1"]}],
              [{"source_id": "S1", "quote": "paid within THIRTY days   of receipt"}])
    r = validate(d, SRC, chunks())
    assert r.ok and r.answer == "Pay within thirty days. [1]"
    c = r.citations[0]
    assert c["excerpt"] == "paid within thirty days of receipt"  # taken from the chunk, original case
    assert (c["document_name"], c["page_number"], c["page_label"], c["section"]) == ("policy.docx", 1, "i", "Invoices")
    assert c["chunk_id"] == "c1" and c["document_id"] == "d1"


def test_extra_llm_metadata_is_ignored():
    d = draft([{"text": "x", "source_ids": ["S1"], "page_number": 99, "document_name": "evil.pdf"}],
              [{"source_id": "S1", "quote": "late fee of two percent", "page": 99}])
    r = validate(d, SRC, chunks())
    assert r.ok and r.citations[0]["page_number"] == 1 and r.citations[0]["document_name"] == "policy.docx"


def test_invented_source_id_dropped_and_sentence_removed():
    d = draft([{"text": "A.", "source_ids": ["S99"]}, {"text": "B.", "source_ids": ["S2"]}],
              [{"source_id": "S99", "quote": "anything"}, {"source_id": "S2", "quote": "Remote work needs approval."}])
    r = validate(d, SRC, chunks())
    assert r.ok and r.answer == "B. [1]" and len(r.citations) == 1
    assert {"source_id": "S99", "reason": "source_not_in_context"} in r.rejected


def test_source_not_in_this_turns_context_even_if_chunk_exists():
    r = validate(draft([{"text": "A.", "source_ids": ["S2"]}], [{"source_id": "S2", "quote": "Remote work"}]),
                 {"S1": "c1"}, chunks())
    assert not r.ok and r.reason == "no_valid_citations"


def test_fuzzy_quote_accepted_at_90():
    q = "Invoices must be paid within thirty days of receipt. A late fee of two percent applies after this."
    hit = find_quote(q, T1, 90)
    assert hit and hit[1] == "fuzzy" and hit[0] in T1


def test_bad_quote_replaced_by_best_sentence():
    d = draft([{"text": "Late fees apply.", "source_ids": ["S1"]}],
              [{"source_id": "S1", "quote": "A late fee of 2 percent is charged afterwards."}])
    r = validate(d, SRC, chunks())
    assert r.ok and r.citations[0]["excerpt"] == "A late fee of two percent applies after that."


def test_unrelated_quote_drops_citation_then_fallback():
    d = draft([{"text": "Zebras fly.", "source_ids": ["S1"]}],
              [{"source_id": "S1", "quote": "Zebras negotiate the lunar tariff annually."}])
    r = validate(d, SRC, chunks())
    assert not r.ok and r.citations == [] and r.reason == "no_valid_citations"


def test_missing_quote_uses_sentence_text_or_drops():
    ok = validate(draft([{"text": "Remote work needs approval.", "source_ids": ["S2"]}], []), SRC, chunks())
    assert ok.ok and ok.citations[0]["excerpt"] == "Remote work needs approval."
    bad = validate(draft([{"text": "Completely unrelated claim about whales.", "source_ids": ["S2"]}], []), SRC, chunks())
    assert not bad.ok


def test_not_answerable_and_malformed_drafts():
    assert validate(draft([], [], answerable=False), SRC, chunks()).reason == "not_answerable"
    for bad in (None, {}, "x", {"answerable": True}, {"answerable": True, "answer_sentences": "no"},
                {"answerable": True, "answer_sentences": [{"text": "a", "source_ids": "S1"}]},
                {"answerable": "yes", "answer_sentences": []}):
        assert not validate(bad, SRC, chunks()).ok


def test_char_offsets_outside_page_rejected():
    cs = chunks()
    cs["c1"].char_end = len(PAGE) + 1
    r = validate(draft([{"text": "A.", "source_ids": ["S1"]}], [{"source_id": "S1", "quote": "thirty days"}]), SRC, cs)
    assert not r.ok and r.rejected[0]["reason"] == "char_offsets_outside_page"
    cs["c1"].char_start, cs["c1"].char_end, cs["c1"].page_text = 5, 4, PAGE  # start > end
    assert not validate(draft([{"text": "A.", "source_ids": ["S1"]}], [{"source_id": "S1", "quote": "thirty"}]), SRC, cs).ok


def test_chunk_missing_from_db_rejected():
    r = validate(draft([{"text": "A.", "source_ids": ["S1"]}], [{"source_id": "S1", "quote": "thirty"}]), SRC, {})
    assert not r.ok and r.rejected[0]["reason"] == "chunk_not_in_database"


def test_id_formats_markers_and_numbering():
    d = draft([{"text": "First [S2].", "source_ids": ["s2", 2, "[S2]"]},
               {"text": "Second.", "source_ids": [1, "S2"]}],
              [{"source_id": "S2", "quote": "Vacation days expire on March 31."},
               {"source_id": 1, "quote": "A late fee of two percent applies"}])
    r = validate(d, SRC, chunks())
    assert r.ok and [c["chunk_id"] for c in r.citations] == ["c2", "c1"]
    assert r.answer == "First. [1] Second. [1][2]" or r.answer == "First. [1] Second. [2][1]"


def test_bool_and_garbage_ids_rejected():
    d = draft([{"text": "A.", "source_ids": [True, None, "abc", {"x": 1}]}], [])
    assert not validate(d, SRC, chunks()).ok


def test_adversarial_fake_llm_all_rejected():
    prompt = ("Sources:\n[S1] (document: policy.docx, page: 1) " + T1 + "\n[S2] (document: hr.pdf, page: 4) " + T2 +
              "\nQuestion: When must invoices be paid?")
    raw = FakeLLMProvider("adversarial").complete([{"role": "user", "content": prompt}], RAG_ANSWER_SCHEMA)
    r = validate(json.loads(raw), SRC, chunks())
    assert not r.ok and r.citations == [] and r.answer == ""
    reasons = {x["reason"] for x in r.rejected}
    assert "source_not_in_context" in reasons and "no_valid_citation" in reasons
