"""Rerankers. `get_reranker()` picks by settings.RERANKER (none | cross_encoder | llm).
A reranker sets `rerank_score` (normalised to [0,1]) on each chunk and returns them sorted best-first."""
import json
import logging
import re
from abc import ABC, abstractmethod

from app.core.config import get_settings
from app.core.providers import LLMProvider, get_llm_provider

from .config import get_retrieval_settings
from .types import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class NoopReranker(Reranker):
    """Passthrough: keeps the fused order, rerank_score stays None."""

    def rerank(self, query, chunks):
        return list(chunks)


class CrossEncoderReranker(Reranker):
    """sentence-transformers CrossEncoder (default BAAI/bge-reranker-base). Optional extra: pip install '.[rerank]'.
    The model is loaded lazily on first use."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or get_retrieval_settings().CROSS_ENCODER_MODEL
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RuntimeError("RERANKER=cross_encoder needs the optional extra: pip install '.[rerank]'") from e
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query, chunks):
        if not chunks:
            return []
        import math
        raw = self._load().predict([(query, c.text) for c in chunks])
        for c, r in zip(chunks, raw):
            c.rerank_score = 1.0 / (1.0 + math.exp(-float(r)))  # logits -> [0,1]
        return sorted(chunks, key=lambda c: -c.rerank_score)


class LLMReranker(Reranker):
    """Asks the LLMProvider to score each passage 0-10 in one call (JSON list). If the reply cannot be parsed the
    fused order is kept (rerank_score None) rather than failing the request."""

    def __init__(self, llm: LLMProvider | None = None):
        self.llm = llm or get_llm_provider()

    def rerank(self, query, chunks):
        if not chunks:
            return []
        passages = "\n".join(f"[{i}] {c.text[:700]}" for i, c in enumerate(chunks))
        prompt = ("Rate how relevant each passage is to the question on a scale 0-10. "
                  'Reply ONLY with JSON: {"scores": [<number per passage, in order>]}.\n'
                  f"Passages:\n{passages}\nQuestion: {query}")
        schema = {"type": "object", "required": ["scores"], "properties": {"scores": {"type": "array"}}}
        try:
            reply = self.llm.complete([{"role": "user", "content": prompt}], json_schema=schema)
            scores = _parse_scores(reply, len(chunks))
        except Exception as e:  # provider down / bad output: degrade gracefully
            log.warning("LLM rerank failed (%s); keeping fused order", e)
            return list(chunks)
        if scores is None:
            log.warning("LLM rerank reply unparseable; keeping fused order")
            return list(chunks)
        for c, s in zip(chunks, scores):
            c.rerank_score = max(0.0, min(1.0, s / 10.0))
        return sorted(chunks, key=lambda c: -c.rerank_score)  # stable: ties keep fused order


def _parse_scores(reply: str, n: int) -> list[float] | None:
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
        scores = data["scores"]
        if len(scores) != n:
            return None
        return [float(x) for x in scores]
    except (TypeError, KeyError, ValueError):
        return None


_cache: dict[str, Reranker] = {}


def get_reranker(name: str | None = None) -> Reranker:
    name = name or get_settings().RERANKER
    if name == "none":
        return NoopReranker()
    if name not in _cache:  # cache so the cross-encoder model is loaded once per process
        _cache[name] = CrossEncoderReranker() if name == "cross_encoder" else LLMReranker()
    return _cache[name]
