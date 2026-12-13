from app.core.config import Settings, get_settings

from .base import ANSWER_JSON_SCHEMA, RAG_ANSWER_SCHEMA, REWRITE_SCHEMA, EmbeddingProvider, LLMProvider, ProviderError
from .fake import FakeEmbeddingProvider, FakeLLMProvider


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    if s.LLM_PROVIDER == "fake":
        return FakeLLMProvider(s.FAKE_LLM_MODE)
    from .real import build_llm

    return build_llm(s)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    s = settings or get_settings()
    if s.EMBEDDING_PROVIDER == "fake":
        return FakeEmbeddingProvider(s.EMBEDDING_DIM)
    from .real import build_embedding

    return build_embedding(s)


__all__ = [
    "ANSWER_JSON_SCHEMA", "RAG_ANSWER_SCHEMA", "REWRITE_SCHEMA", "EmbeddingProvider", "LLMProvider", "ProviderError",
    "FakeEmbeddingProvider", "FakeLLMProvider", "get_llm_provider", "get_embedding_provider",
]
