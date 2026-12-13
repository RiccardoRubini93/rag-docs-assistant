from abc import ABC, abstractmethod
from typing import Any

Message = dict[str, str]  # {"role": "system|user|assistant", "content": "..."}

# JSON schema the LLM must follow when answering from sources.
# `source_id` refers to the number N of the "[N]" source block in the prompt.
ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["status", "answer", "citations"],
    "properties": {
        "status": {"enum": ["answered", "fallback"]},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source_id", "quote"],
                "properties": {
                    "source_id": {"type": "integer"},
                    "page_number": {"type": ["integer", "null"]},
                    "quote": {"type": "string"},
                },
            },
        },
    },
}


class ProviderError(RuntimeError):
    """Provider misconfigured or unavailable."""


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, messages: list[Message], json_schema: dict[str, Any] | None = None) -> str:
        """Return the model's text (a JSON string when json_schema is given)."""


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector of length `dim` per text."""


# Schema used by the LangGraph RAG pipeline (app/graph). Source ids are the labels "S1".."Sn" of the context blocks.
RAG_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["answerable", "answer_sentences", "quotes"],
    "properties": {
        "answerable": {"type": "boolean"},
        "answer_sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["text", "source_ids"],
                "properties": {"text": {"type": "string"}, "source_ids": {"type": "array", "items": {"type": "string"}}},
            },
        },
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source_id", "quote"],
                "properties": {"source_id": {"type": "string"}, "quote": {"type": "string"}},
            },
        },
    },
}

# Schema for rewriting a follow-up question into a standalone search query.
REWRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["standalone_query"],
    "properties": {"standalone_query": {"type": "string"}},
}
