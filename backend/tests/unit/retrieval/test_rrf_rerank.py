"""No DB needed."""
from uuid import uuid4

from app.core.providers import FakeLLMProvider
from app.retrieval import RetrievedChunk, is_relevant, rrf
from app.retrieval.rerank import LLMReranker, NoopReranker, get_reranker


def _c(text, **kw):
    return RetrievedChunk(chunk_id=uuid4(), document_id=uuid4(), document_name="d", page_number=1, page_label=None,
                          sheet_name=None, cell_range=None, section_path=None, source_type="text", text=text, **kw)


def test_rrf_ordering_and_scores():
    out = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [i for i, _ in out] == ["b", "c", "a", "d"]  # b: 1/62+1/61 ; c: 1/63+1/62 ; a: 1/61 ; d: 1/63
    scores = dict(out)
    assert abs(scores["b"] - (1 / 62 + 1 / 61)) < 1e-12
    assert abs(scores["a"] - 1 / 61) < 1e-12


def test_rrf_single_list_and_empty():
    assert [i for i, _ in rrf([["x", "y"]])] == ["x", "y"]
    assert rrf([[], []]) == []


def test_rrf_item_in_both_beats_item_top_of_one():
    out = rrf([["a", "m"], ["b", "m"]], k=60)
    assert out[0][0] == "m" or out[0][0] == "a"  # m: 1/62*2 = .03226 > a: 1/61 = .01639
    assert out[0][0] == "m"


def test_noop_and_factory():
    cs = [_c("x"), _c("y")]
    assert isinstance(get_reranker("none"), NoopReranker)
    assert get_reranker("none").rerank("q", cs) == cs


class _LLM(FakeLLMProvider):
    def __init__(self, reply):
        self.reply = reply

    def complete(self, messages, json_schema=None):
        return self.reply


def test_llm_reranker_reorders():
    cs = [_c("a"), _c("b"), _c("c")]
    out = LLMReranker(_LLM('{"scores": [1, 9, 5]}')).rerank("q", cs)
    assert [c.text for c in out] == ["b", "c", "a"]
    assert out[0].rerank_score == 0.9


def test_llm_reranker_degrades_on_garbage():
    cs = [_c("a"), _c("b")]
    out = LLMReranker(_LLM("not json")).rerank("q", cs)
    assert out == cs and out[0].rerank_score is None
    assert LLMReranker(_LLM('{"scores": [1]}')).rerank("q", cs) == cs  # wrong length


def test_is_relevant_rules():
    assert not is_relevant([])
    assert not is_relevant([_c("x", vector_score=0.05)])
    assert is_relevant([_c("x", vector_score=0.6)])
    assert is_relevant([_c("x", vector_score=0.0, fts_score=0.1)])
    assert not is_relevant([_c("x", vector_score=0.9, rerank_score=0.1)])  # reranker verdict wins
    assert is_relevant([_c("x", vector_score=0.0, rerank_score=0.8)])
    assert is_relevant([_c("x", vector_score=0.2)], min_vector_score=0.1)
