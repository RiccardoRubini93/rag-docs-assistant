"""Real providers against httpx.MockTransport (no network)."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.providers import REWRITE_SCHEMA, ProviderError
from app.core.providers import real
from app.core.providers.real import (AnthropicLLM, OllamaEmbedding, OllamaLLM, OpenAIEmbedding, OpenAILLM,
                                     build_embedding, build_llm)

KEY = "sk-test-SECRET-123"
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


def transport(handler, calls):
    def wrapped(request: httpx.Request):
        calls.append(request)
        return handler(request, len(calls))
    return httpx.MockTransport(wrapped)


def chat_ok(content='{"standalone_query": "x"}'):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_openai_request_shape_and_schema():
    calls = []
    llm = OpenAILLM(KEY, "gpt-x", "https://example.test/v1/", transport(lambda r, n: chat_ok(), calls), lambda s: None)
    assert json.loads(llm.complete(MSGS, REWRITE_SCHEMA)) == {"standalone_query": "x"}
    req = calls[0]
    assert str(req.url) == "https://example.test/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["model"] == "gpt-x" and body["messages"] == MSGS
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == REWRITE_SCHEMA


def test_openai_default_base_url_and_no_schema():
    calls = []
    llm = OpenAILLM(KEY, "m", "", transport(lambda r, n: chat_ok("hello"), calls), lambda s: None)
    assert llm.complete(MSGS) == "hello"
    assert str(calls[0].url) == "https://api.openai.com/v1/chat/completions"
    assert "response_format" not in json.loads(calls[0].content)


def test_openai_drops_rejected_temperature_once():
    calls = []

    def h(r, n):
        if n == 1:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0"}})
        return chat_ok("ok")
    llm = OpenAILLM(KEY, "gpt-5", "", transport(h, calls), lambda s: None)
    assert llm.complete(MSGS) == "ok"
    assert "temperature" in json.loads(calls[0].content)
    assert "temperature" not in json.loads(calls[1].content)
    llm.complete(MSGS)  # remembered: no further failing call
    assert "temperature" not in json.loads(calls[2].content) and len(calls) == 3


def test_openai_response_format_fallback_to_json_mode():
    calls = []

    def h(r, n):
        if n == 1:
            return httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}})
        return chat_ok()
    llm = OpenAILLM(KEY, "m", "", transport(h, calls), lambda s: None)
    llm.complete(MSGS, REWRITE_SCHEMA)
    body = json.loads(calls[1].content)
    assert body["response_format"] == {"type": "json_object"}
    assert "standalone_query" in body["messages"][-1]["content"]


def test_retry_on_429_then_success_and_backoff():
    calls, sleeps = [], []

    def h(r, n):
        return httpx.Response(429, json={"error": {"message": "slow down"}}) if n < 3 else chat_ok("done")
    llm = OpenAILLM(KEY, "m", "", transport(h, calls), sleeps.append)
    assert llm.complete(MSGS) == "done"
    assert len(calls) == 3 and sleeps == [1.0, 2.0]


def test_retry_exhausted_5xx_raises_provider_error():
    calls = []
    llm = OpenAILLM(KEY, "m", "", transport(lambda r, n: httpx.Response(503, text="down"), calls), lambda s: None)
    with pytest.raises(ProviderError, match="503"):
        llm.complete(MSGS)
    assert len(calls) == real.MAX_ATTEMPTS


def test_4xx_not_retried():
    calls = []
    llm = OpenAILLM(KEY, "m", "", transport(lambda r, n: httpx.Response(401, json={"error": {"message": "bad key"}}), calls),
                    lambda s: None)
    with pytest.raises(ProviderError, match="401"):
        llm.complete(MSGS)
    assert len(calls) == 1


def test_error_redaction():
    leaky = httpx.Response(400, json={"error": {"message": f"Incorrect API key provided: {KEY}. Authorization: Bearer {KEY}"}})
    llm = OpenAILLM(KEY, "m", "", transport(lambda r, n: leaky, []), lambda s: None)
    with pytest.raises(ProviderError) as ei:
        llm.complete(MSGS)
    assert KEY not in str(ei.value) and "SECRET" not in str(ei.value)

    def boom(request):
        raise httpx.ConnectTimeout(f"timeout talking with {KEY}", request=request)
    llm2 = OpenAILLM(KEY, "m", "", httpx.MockTransport(boom), lambda s: None)
    with pytest.raises(ProviderError) as ei2:
        llm2.complete(MSGS)
    assert KEY not in str(ei2.value) and "Authorization" not in str(ei2.value)


def test_timeouts_configured():
    assert real.TIMEOUT.connect == 30 and real.TIMEOUT.read == 120


def test_embeddings_batching_dimensions_and_order():
    calls = []

    def h(r, n):
        inputs = json.loads(r.content)["input"]
        # return out of order to check sorting by index
        data = [{"index": i, "embedding": [float(i), 0.0, 0.0]} for i in range(len(inputs))][::-1]
        return httpx.Response(200, json={"data": data})
    emb = OpenAIEmbedding(KEY, "te", 3, "", transport(h, calls), lambda s: None)
    vecs = emb.embed([f"t{i}" for i in range(250)])
    assert len(vecs) == 250 and [len(json.loads(c.content)["input"]) for c in calls] == [100, 100, 50]
    assert json.loads(calls[0].content)["dimensions"] == 3 and json.loads(calls[0].content)["model"] == "te"
    assert vecs[1][0] == 1.0 and vecs[101][0] == 1.0
    assert str(calls[0].url) == "https://api.openai.com/v1/embeddings"


def test_embedding_dimension_mismatch():
    h = lambda r, n: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 5}]})
    emb = OpenAIEmbedding(KEY, "te", 3, "", transport(h, []), lambda s: None)
    with pytest.raises(ProviderError, match=r"expected 3.*received 5"):
        emb.embed(["a"])


def test_embedding_retries_without_unsupported_dimensions():
    calls = []

    def h(r, n):
        if n == 1:
            return httpx.Response(400, json={"error": {"message": "This model does not support specifying dimensions"}})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0] * 4}]})
    emb = OpenAIEmbedding(KEY, "ada", 4, "", transport(h, calls), lambda s: None)
    assert emb.embed(["a"]) == [[0.0] * 4]
    assert "dimensions" not in json.loads(calls[1].content)


def test_ollama_llm_and_embedding():
    calls = []

    def h(r, n):
        if r.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "{}"}})
        return httpx.Response(200, json={"embeddings": [[1.0, 2.0]] * len(json.loads(r.content)["input"])})
    t = transport(h, calls)
    assert OllamaLLM("http://ollama:11434/", "llama", t, lambda s: None).complete(MSGS, REWRITE_SCHEMA) == "{}"
    body = json.loads(calls[0].content)
    assert body["format"] == REWRITE_SCHEMA and body["stream"] is False and str(calls[0].url) == "http://ollama:11434/api/chat"
    assert OllamaEmbedding("http://ollama:11434", "nomic", 2, t, lambda s: None).embed(["a", "b"]) == [[1.0, 2.0]] * 2
    with pytest.raises(ProviderError, match="expected 3"):
        OllamaEmbedding("http://ollama:11434", "nomic", 3, t, lambda s: None).embed(["a"])


def test_anthropic_request_and_json_extraction():
    calls = []
    reply = {"content": [{"type": "text", "text": 'Here:\n```json\n{"standalone_query": "q"}\n```'}]}
    llm = AnthropicLLM(KEY, "claude-x", transport(lambda r, n: httpx.Response(200, json=reply), calls), lambda s: None)
    assert json.loads(llm.complete(MSGS, REWRITE_SCHEMA)) == {"standalone_query": "q"}
    req = calls[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == KEY and req.headers["anthropic-version"]
    body = json.loads(req.content)
    assert body["messages"] == [{"role": "user", "content": "hi"}] and body["max_tokens"] > 0
    assert body["system"].startswith("sys") and "standalone_query" in body["system"]


def S(**kw):
    base = dict(LLM_PROVIDER="fake", LLM_MODEL="m", EMBEDDING_PROVIDER="fake", EMBEDDING_MODEL="e", EMBEDDING_DIM=8,
                OPENAI_API_KEY="", OPENAI_BASE_URL="", ANTHROPIC_API_KEY="", OLLAMA_BASE_URL="")
    base.update(kw)
    return SimpleNamespace(**base)


def test_factory():
    from app.core.providers import FakeEmbeddingProvider, FakeLLMProvider, get_embedding_provider, get_llm_provider
    assert isinstance(get_llm_provider(S(FAKE_LLM_MODE="normal")), FakeLLMProvider)
    assert isinstance(get_embedding_provider(S()), FakeEmbeddingProvider)
    assert isinstance(build_llm(S(LLM_PROVIDER="openai", OPENAI_API_KEY=KEY)), OpenAILLM)
    assert isinstance(build_llm(S(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY=KEY)), AnthropicLLM)
    assert isinstance(build_llm(S(LLM_PROVIDER="ollama", OLLAMA_BASE_URL="http://o")), OllamaLLM)
    e = build_embedding(S(EMBEDDING_PROVIDER="openai", OPENAI_API_KEY=KEY))
    assert isinstance(e, OpenAIEmbedding) and e.dim == 8
    assert isinstance(build_embedding(S(EMBEDDING_PROVIDER="ollama", OLLAMA_BASE_URL="http://o")), OllamaEmbedding)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        build_llm(S(LLM_PROVIDER="openai"))
    with pytest.raises(ProviderError, match="LLM_MODEL"):
        build_llm(S(LLM_PROVIDER="openai", OPENAI_API_KEY=KEY, LLM_MODEL=""))
