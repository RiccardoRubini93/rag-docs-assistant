"""Retrieval settings (own BaseSettings so core/config.py stays untouched). Env vars override the defaults."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Must match the config used for chunks.tsv (generated column, migration 0002 = 'english'),
    # otherwise the GIN index is not used and stems differ.
    FTS_LANGUAGE: str = "english"
    RETRIEVAL_CANDIDATES: int = 30        # top-N per retriever (vector, FTS)
    RRF_K: int = 60
    RERANK_TOP: int = 20                  # how many fused candidates are sent to the reranker
    # Relevance thresholds (see relevance.py). Cosine similarity is in [-1, 1]; the fake hashing embedder
    # gives ~0 for unrelated text, real embedders typically 0.2-0.4 for unrelated text -> tune per model.
    RELEVANCE_MIN_VECTOR_SCORE: float = 0.30
    RELEVANCE_MIN_FTS_SCORE: float = 0.01
    RELEVANCE_MIN_RERANK_SCORE: float = 0.30   # reranker scores are normalised to [0, 1]
    CROSS_ENCODER_MODEL: str = "BAAI/bge-reranker-base"
    HNSW_EF_SEARCH: int = 200             # >= candidates so filtered HNSW scans still return enough rows


@lru_cache
def get_retrieval_settings() -> RetrievalSettings:
    return RetrievalSettings()
