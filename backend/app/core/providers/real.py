"""Real LLM / embedding providers: OpenAI-compatible, Ollama and Anthropic. All use httpx (no vendor SDKs).

Errors are always raised as ProviderError with a message that never contains credentials.
"""
import json
import re
import time
from typing import Any, Callable

import httpx

from .base import EmbeddingProvider, LLMProvider, Message, ProviderError

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_MAX_TOKENS = 4096
TIMEOUT = httpx.Timeout(120.0, connect=30.0)  # 30 s connect, 120 s read
MAX_ATTEMPTS = 4  # 1 try + 3 retries on 429 / 5xx / network errors
BACKOFF_BASE = 1.0  # seconds; 1, 2, 4 (a Retry-After header up to 30 s wins)
EMBED_BATCH = 100


def _require(value: str, name: str, provider: str) -> None:
    if not value:
        raise ProviderError(f"{provider} provider selected but {name} is not set")


class _Http:
    """httpx wrapper: timeouts, bounded retries with backoff, secret redaction."""

    def __init__(self, name: str, base_url: str, headers: dict[str, str], secrets: list[str],
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.headers = headers
        self.secrets = [s for s in secrets if s]
        self.sleep = sleep
        self.client = httpx.Client(timeout=TIMEOUT, transport=transport)

    def redact(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "***")
        return re.sub(r"(?i)(bearer\s+)[\w.\-]+", r"\1***", text)

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last = ""
        for attempt in range(MAX_ATTEMPTS):
            try:
                resp = self.client.post(url, json=payload, headers=self.headers)
            except httpx.HTTPError as e:  # timeouts, connection errors
                last = f"{type(e).__name__} while calling {self.name}"
                resp = None
            if resp is not None:
                if resp.status_code < 400:
                    try:
                        return resp.json()
                    except ValueError:
                        raise ProviderError(f"{self.name} returned a non-JSON response") from None
                last = f"{self.name} returned HTTP {resp.status_code}: {self.error_message(resp)}"
                if resp.status_code != 429 and resp.status_code < 500:
                    raise _HttpStatusError(self.redact(last), resp.status_code)
            if attempt < MAX_ATTEMPTS - 1:
                delay = BACKOFF_BASE * (2 ** attempt)
                if resp is not None:
                    try:
                        delay = max(delay, min(float(resp.headers.get("retry-after", 0)), 30.0))
                    except ValueError:
                        pass
                self.sleep(delay)
        raise ProviderError(self.redact(f"{last} (gave up after {MAX_ATTEMPTS} attempts)"))

    def error_message(self, resp: httpx.Response) -> str:
        try:
            body = resp.json()
            err = body.get("error", body) if isinstance(body, dict) else body
            msg = err.get("message") if isinstance(err, dict) else err
            return str(msg)[:500]
        except ValueError:
            return resp.text[:200]


class _HttpStatusError(ProviderError):
    """Non-retryable 4xx; carries the status so callers can adapt (e.g. drop an unsupported parameter)."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def _extract_json(text: str) -> str:
    """Strip markdown fences / surrounding prose and return the JSON object text."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            t = t[i : j + 1]
    return t


def _schema_instruction(schema: dict[str, Any]) -> str:
    return ("Respond with a single JSON object only (no markdown, no extra text) that validates against this JSON "
            "schema:\n" + json.dumps(schema))


def _check_dim(vectors: list[Any], expected: int, n_inputs: int, name: str) -> list[list[float]]:
    if len(vectors) != n_inputs:
        raise ProviderError(f"{name} returned {len(vectors)} embeddings for {n_inputs} inputs")
    for v in vectors:
        if not isinstance(v, list) or len(v) != expected:
            got = len(v) if isinstance(v, list) else "invalid"
            raise ProviderError(
                f"{name} embedding dimension mismatch: expected {expected} (EMBEDDING_DIM) but received {got}. "
                "Set EMBEDDING_DIM to the model's size or pick a model that supports `dimensions`.")
    return vectors


# --- OpenAI-compatible ----------------------------------------------------------------------------------------------
class OpenAILLM(LLMProvider):
    def __init__(self, api_key: str, model: str, base_url: str = "", transport=None, sleep=time.sleep):
        self.model = model
        self.http = _Http("OpenAI", base_url or DEFAULT_OPENAI_BASE_URL,
                          {"Authorization": f"Bearer {api_key}"}, [api_key], transport, sleep)
        self._dropped: set[str] = set()  # parameters this model/server rejected (remembered, no hard-coded list)

    def complete(self, messages: list[Message], json_schema: dict[str, Any] | None = None) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema", "json_schema": {"name": "response", "schema": json_schema, "strict": False}}
        for k in self._dropped:
            payload.pop(k, None)
        data = self._send(payload, json_schema)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ProviderError("OpenAI returned an unexpected chat completion response") from None

    def _send(self, payload: dict[str, Any], json_schema) -> dict[str, Any]:
        for _ in range(3):  # each rejected optional parameter is dropped once
            try:
                return self.http.post("/chat/completions", payload)
            except _HttpStatusError as e:
                if e.status not in (400, 422):
                    raise
                msg = str(e).lower()
                if "temperature" in msg and "temperature" in payload:
                    payload.pop("temperature")
                    self._dropped.add("temperature")
                elif "response_format" in msg and payload.get("response_format", {}).get("type") == "json_schema":
                    # Server without json_schema support: fall back to JSON mode + schema in the prompt.
                    payload["response_format"] = {"type": "json_object"}
                    payload["messages"] = payload["messages"] + [
                        {"role": "system", "content": _schema_instruction(json_schema)}]
                else:
                    raise
        return self.http.post("/chat/completions", payload)


class OpenAIEmbedding(EmbeddingProvider):
    def __init__(self, api_key: str, model: str, dim: int, base_url: str = "", transport=None, sleep=time.sleep):
        self.model, self._dim = model, dim
        self.http = _Http("OpenAI", base_url or DEFAULT_OPENAI_BASE_URL,
                          {"Authorization": f"Bearer {api_key}"}, [api_key], transport, sleep)
        self._send_dimensions = True

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            out.extend(self._embed_batch(batch))
        return out

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model, "input": batch}
        if self._send_dimensions:
            payload["dimensions"] = self._dim
        try:
            data = self.http.post("/embeddings", payload)
        except _HttpStatusError as e:
            if e.status in (400, 422) and "dimensions" in payload and "dimensions" in str(e).lower():
                self._send_dimensions = False  # model does not support `dimensions`
                payload.pop("dimensions")
                data = self.http.post("/embeddings", payload)
            else:
                raise
        try:
            items = sorted(data["data"], key=lambda d: d.get("index", 0))
            vectors = [d["embedding"] for d in items]
        except (KeyError, TypeError):
            raise ProviderError("OpenAI returned an unexpected embeddings response") from None
        return _check_dim(vectors, self._dim, len(batch), "OpenAI")


# --- Ollama ---------------------------------------------------------------------------------------------------------
class OllamaLLM(LLMProvider):
    def __init__(self, base_url: str, model: str, transport=None, sleep=time.sleep):
        self.model = model
        self.http = _Http("Ollama", base_url, {}, [], transport, sleep)

    def complete(self, messages: list[Message], json_schema: dict[str, Any] | None = None) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                   "options": {"temperature": 0}}
        if json_schema is not None:
            payload["format"] = json_schema
        data = self.http.post("/api/chat", payload)
        try:
            return data["message"]["content"] or ""
        except (KeyError, TypeError):
            raise ProviderError("Ollama returned an unexpected chat response") from None


class OllamaEmbedding(EmbeddingProvider):
    def __init__(self, base_url: str, model: str, dim: int, transport=None, sleep=time.sleep):
        self.model, self._dim = model, dim
        self.http = _Http("Ollama", base_url, {}, [], transport, sleep)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            data = self.http.post("/api/embed", {"model": self.model, "input": batch})
            vectors = data.get("embeddings") if isinstance(data, dict) else None
            if not isinstance(vectors, list):
                raise ProviderError("Ollama returned an unexpected embeddings response")
            out.extend(_check_dim(vectors, self._dim, len(batch), "Ollama"))
        return out


# --- Anthropic ------------------------------------------------------------------------------------------------------
class AnthropicLLM(LLMProvider):
    def __init__(self, api_key: str, model: str, transport=None, sleep=time.sleep):
        self.model = model
        self.http = _Http("Anthropic", ANTHROPIC_BASE_URL,
                          {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}, [api_key], transport, sleep)

    def complete(self, messages: list[Message], json_schema: dict[str, Any] | None = None) -> str:
        system = [m["content"] for m in messages if m["role"] == "system"]
        if json_schema is not None:
            system.append(_schema_instruction(json_schema))
        convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        payload: dict[str, Any] = {"model": self.model, "max_tokens": ANTHROPIC_MAX_TOKENS, "messages": convo}
        if system:
            payload["system"] = "\n\n".join(system)
        try:
            data = self.http.post("/v1/messages", {**payload, "temperature": 0})
        except _HttpStatusError as e:
            if e.status in (400, 422) and "temperature" in str(e).lower():
                data = self.http.post("/v1/messages", payload)
            else:
                raise
        try:
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError, AttributeError):
            raise ProviderError("Anthropic returned an unexpected messages response") from None
        return _extract_json(text) if json_schema is not None else text


# --- factories ------------------------------------------------------------------------------------------------------
def build_llm(settings) -> LLMProvider:
    p = settings.LLM_PROVIDER
    if p == "openai":
        _require(settings.OPENAI_API_KEY, "OPENAI_API_KEY", p)
        _require(settings.LLM_MODEL, "LLM_MODEL", p)
        return OpenAILLM(settings.OPENAI_API_KEY, settings.LLM_MODEL, settings.OPENAI_BASE_URL)
    if p == "anthropic":
        _require(settings.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY", p)
        _require(settings.LLM_MODEL, "LLM_MODEL", p)
        return AnthropicLLM(settings.ANTHROPIC_API_KEY, settings.LLM_MODEL)
    if p == "ollama":
        _require(settings.OLLAMA_BASE_URL, "OLLAMA_BASE_URL", p)
        _require(settings.LLM_MODEL, "LLM_MODEL", p)
        return OllamaLLM(settings.OLLAMA_BASE_URL, settings.LLM_MODEL)
    raise ProviderError(f"Unsupported LLM_PROVIDER: {p}")


def build_embedding(settings) -> EmbeddingProvider:
    p = settings.EMBEDDING_PROVIDER
    if p == "openai":
        _require(settings.OPENAI_API_KEY, "OPENAI_API_KEY", p)
        _require(settings.EMBEDDING_MODEL, "EMBEDDING_MODEL", p)
        return OpenAIEmbedding(settings.OPENAI_API_KEY, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM,
                               settings.OPENAI_BASE_URL)
    if p == "ollama":
        _require(settings.OLLAMA_BASE_URL, "OLLAMA_BASE_URL", p)
        _require(settings.EMBEDDING_MODEL, "EMBEDDING_MODEL", p)
        return OllamaEmbedding(settings.OLLAMA_BASE_URL, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM)
    raise ProviderError(f"Unsupported EMBEDDING_PROVIDER: {p}")
