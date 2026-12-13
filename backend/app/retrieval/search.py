"""SQL candidate retrieval: pgvector cosine top-N and Postgres FTS top-N, both with the same metadata filters."""
import re

from sqlalchemy import Select, and_, cast, func, literal, select, text
from sqlalchemy.dialects.postgresql import JSONB, REGCONFIG
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document

from .types import RetrievalFilters

SEARCHABLE_STATUSES = ("ready", "ready_with_warnings")

_OPERATORS = re.compile(r'["\-]|\bor\b', re.I)
_WORD = re.compile(r"\w+", re.UNICODE)


def fts_query_text(query: str) -> str:
    """websearch_to_tsquery ANDs all terms, so a natural-language question rarely matches. Unless the user used
    websearch operators (quotes, -, or), OR the words together; ts_rank_cd still ranks chunks matching more terms higher."""
    if _OPERATORS.search(query):
        return query
    return " or ".join(_WORD.findall(query))


def _base(stmt: Select, f: RetrievalFilters) -> Select:
    stmt = stmt.join(Document, Document.id == Chunk.document_id).where(Document.status.in_(SEARCHABLE_STATUSES))
    conds = []
    if f.document_ids:
        conds.append(Document.id.in_(f.document_ids))
    if f.file_types:
        conds.append(Document.file_type.in_([t.lower().lstrip(".") for t in f.file_types]))
    if f.created_from:
        conds.append(Document.created_at >= f.created_from)
    if f.created_to:
        conds.append(Document.created_at < f.created_to)
    if f.tags:
        conds.append(Document.meta["tags"].op("@>")(literal(list(f.tags), JSONB)))
    return stmt.where(and_(*conds)) if conds else stmt


_COLS = (Chunk.id, Chunk.document_id, Document.filename, Chunk.page_number, Chunk.page_label, Chunk.sheet_name,
         Chunk.cell_range, Chunk.section_path, Chunk.source_type, Chunk.text)


def vector_search(session: Session, embedding: list[float], f: RetrievalFilters, n: int, ef_search: int = 200):
    """Rows: (*_COLS, score) with score = cosine similarity, best first."""
    dist = Chunk.embedding.cosine_distance(embedding)
    stmt = _base(select(*_COLS, (1 - dist).label("score")).where(Chunk.embedding.is_not(None)), f)
    session.execute(text("SELECT set_config('hnsw.ef_search', :n, true)"), {"n": str(int(ef_search))})
    return session.execute(stmt.order_by(dist, Chunk.id).limit(n)).all()


def fts_search(session: Session, query: str, f: RetrievalFilters, n: int, language: str = "english"):
    """Rows: (*_COLS, score) with score = ts_rank_cd, best first. Empty if the query has no indexable terms."""
    qtext = fts_query_text(query)
    if not qtext.strip():
        return []
    tsq = func.websearch_to_tsquery(cast(_safe_lang(language), REGCONFIG), qtext)
    rank = func.ts_rank_cd(Chunk.tsv, tsq)
    stmt = _base(select(*_COLS, rank.label("score")).where(Chunk.tsv.op("@@")(tsq)), f)
    return session.execute(stmt.order_by(rank.desc(), Chunk.id).limit(n)).all()


def _safe_lang(language: str) -> str:
    if not re.fullmatch(r"[a-z_]+", language):
        raise ValueError(f"invalid FTS language {language!r}")
    return language
