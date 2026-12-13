import json
import math

from app.core.config import Settings
from app.core.providers import FakeEmbeddingProvider, FakeLLMProvider, get_embedding_provider, get_llm_provider

PROMPT = """Answer from sources.
Sources:
[1] (document: a.pdf, page: 3) The refund period is 30 days from purchase.
[2] (document: b.pdf, page: 7) Shipping takes five business days.
Question: How long is the refund period?"""


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_embeddings_deterministic_normalized():
    p = FakeEmbeddingProvider(384)
    a, b = p.embed(["refund period 30 days"]), p.embed(["refund period 30 days"])
    assert a == b and len(a[0]) == p.dim == 384
    assert math.isclose(cos(a[0], a[0]), 1.0, rel_tol=1e-6)


def test_embeddings_similarity():
    p = FakeEmbeddingProvider(384)
    q, near, far = p.embed(["refund period days", "the refund period is 30 days", "shipping takes five business days"])
    assert cos(q, near) > cos(q, far)


def test_llm_normal_cites_best_source():
    out = json.loads(FakeLLMProvider().complete([{"role": "user", "content": PROMPT}], {}))
    assert out["status"] == "answered"
    assert out["citations"][0]["source_id"] == 1 and out["citations"][0]["page_number"] == 3
    assert out["citations"][0]["quote"] in PROMPT


def test_llm_fallback_when_no_overlap():
    prompt = PROMPT.replace("How long is the refund period?", "quantum chromodynamics")
    out = json.loads(FakeLLMProvider().complete([{"role": "user", "content": prompt}]))
    assert out["status"] == "fallback" and out["citations"] == []


def test_llm_adversarial_invents_sources():
    out = json.loads(FakeLLMProvider("adversarial").complete([{"role": "user", "content": PROMPT}]))
    assert out["citations"][0]["source_id"] == 99 and out["citations"][0]["quote"] not in PROMPT


def test_factory_and_real_provider_errors():
    assert isinstance(get_llm_provider(Settings(LLM_PROVIDER="fake")), FakeLLMProvider)
    assert get_embedding_provider(Settings(EMBEDDING_DIM=64)).dim == 64
    import pytest
    from app.core.providers import ProviderError

    with pytest.raises(ProviderError):
        get_llm_provider(Settings(LLM_PROVIDER="openai", OPENAI_API_KEY=""))
