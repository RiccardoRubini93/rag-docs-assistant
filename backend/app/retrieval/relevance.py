"""Relevance threshold helper for the graph's check_relevance node."""
from collections.abc import Sequence

from .config import get_retrieval_settings
from .types import RetrievedChunk


def is_relevant(results: Sequence[RetrievedChunk], *, min_vector_score: float | None = None,
                min_fts_score: float | None = None, min_rerank_score: float | None = None) -> bool:
    """True if the results look good enough to answer from.

    - If a reranker ran (any rerank_score set): relevant iff the best rerank_score >= RELEVANCE_MIN_RERANK_SCORE.
    - Otherwise relevant iff some chunk has vector cosine >= RELEVANCE_MIN_VECTOR_SCORE, or an FTS keyword
      match with ts_rank_cd >= RELEVANCE_MIN_FTS_SCORE.
    Thresholds come from env (see config.py); keyword args override per call. Empty results -> False.
    """
    if not results:
        return False
    s = get_retrieval_settings()
    min_v = s.RELEVANCE_MIN_VECTOR_SCORE if min_vector_score is None else min_vector_score
    min_f = s.RELEVANCE_MIN_FTS_SCORE if min_fts_score is None else min_fts_score
    min_r = s.RELEVANCE_MIN_RERANK_SCORE if min_rerank_score is None else min_rerank_score
    rr = [r.rerank_score for r in results if r.rerank_score is not None]
    if rr:
        return max(rr) >= min_r
    return any((r.vector_score is not None and r.vector_score >= min_v)
               or (r.fts_score is not None and r.fts_score >= min_f) for r in results)
