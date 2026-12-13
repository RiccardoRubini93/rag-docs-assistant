from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.providers import get_embedding_provider
from app.db.session import session_scope

from .config import get_retrieval_settings
from .fusion import rrf
from .rerank import get_reranker
from .search import fts_search, vector_search
from .types import RetrievalFilters, RetrievedChunk


def retrieve(query: str, filters: RetrievalFilters | None = None, k: int = 8, *,
             session: Session | None = None) -> list[RetrievedChunk]:
    """Hybrid retrieval: vector top-N + FTS top-N -> RRF -> optional rerank -> top k.
    Opens its own session unless one is passed."""
    if session is None:
        with session_scope() as s:
            return retrieve(query, filters, k, session=s)
    filters = filters or RetrievalFilters()
    cfg = get_retrieval_settings()
    if not query.strip() or k <= 0:
        return []
    emb = get_embedding_provider().embed([query])[0]
    n = max(cfg.RETRIEVAL_CANDIDATES, k)
    vrows = vector_search(session, emb, filters, n, cfg.HNSW_EF_SEARCH)
    frows = fts_search(session, query, filters, n, cfg.FTS_LANGUAGE)

    by_id: dict = {}
    for rows, attr in ((vrows, "vector_score"), (frows, "fts_score")):
        for r in rows:
            c = by_id.get(r.id)
            if c is None:
                c = by_id[r.id] = RetrievedChunk(
                    chunk_id=r.id, document_id=r.document_id, document_name=r.filename, page_number=r.page_number,
                    page_label=r.page_label, sheet_name=r.sheet_name, cell_range=r.cell_range,
                    section_path=r.section_path, source_type=r.source_type, text=r.text)
            setattr(c, attr, float(r.score))
    fused = rrf([[r.id for r in vrows], [r.id for r in frows]], k=cfg.RRF_K)
    ordered = []
    for cid, score in fused:
        by_id[cid].fused_score = score
        ordered.append(by_id[cid])

    if get_settings().RERANKER != "none" and ordered:
        head, tail = ordered[:cfg.RERANK_TOP], ordered[cfg.RERANK_TOP:]
        ordered = get_reranker().rerank(query, head) + tail
    return ordered[:k]
