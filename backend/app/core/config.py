from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    DATABASE_URL: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    UPLOAD_DIR: str = "/data/uploads"
    MAX_UPLOAD_MB: int = 50  # POST /documents rejects larger files with 413

    # RAG graph tuning
    CHAT_HISTORY_MESSAGES: int = 6  # previous messages loaded as history (and used to rewrite follow-ups)
    RETRIEVAL_K: int = 12  # chunks fetched by the retrieve node
    CONTEXT_MAX_CHUNKS: int = 8  # chunks (max) sent to the LLM
    CONTEXT_TOKEN_BUDGET: int = 3000  # estimated tokens (ceil(words*1.3)) of source text sent to the LLM
    QUOTE_FUZZY_THRESHOLD: float = 90.0  # rapidfuzz score (0-100) for accepting a quote as found in its chunk
    QUOTE_REPLACE_THRESHOLD: float = 70.0  # min score for replacing a bad quote by the closest chunk sentence

    LLM_PROVIDER: Literal["fake", "openai", "anthropic", "ollama"] = "fake"
    LLM_MODEL: str = ""
    FAKE_LLM_MODE: Literal["normal", "adversarial"] = "normal"

    EMBEDDING_PROVIDER: Literal["fake", "openai", "ollama", "sentence_transformers"] = "fake"
    EMBEDDING_MODEL: str = ""
    EMBEDDING_DIM: int = 384

    RERANKER: Literal["none", "cross_encoder", "llm"] = "none"
    OCR_LANGS: str = "eng"  # Tesseract language codes, e.g. "eng+deu" (packs must be installed in the image)
    OCR_PROVIDER: Literal["tesseract"] = "tesseract"
    OCR_MIN_CONFIDENCE: float = 60.0  # 0-100; pages below this get a warning -> document ready_with_warnings
    OCR_DPI: int = 300

    # Optional: when set, every /api/v1 request needs a matching X-API-Key header.
    API_KEY: str = ""

    # Provider credentials / endpoints (empty by default; never commit real values).
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""
    ANTHROPIC_API_KEY: str = ""
    OLLAMA_BASE_URL: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
