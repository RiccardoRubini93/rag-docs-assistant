"""Deterministic citation validation (no LLM).

The LLM proposes `answer_sentences[{text, source_ids}]` + `quotes[{source_id, quote}]`. Nothing it says is trusted:

1. source ids not present in this turn's `context_sources` ({"S1": chunk_id}) are dropped;
2. each quote must occur in the cited chunk's text (normalised exact match, then rapidfuzz >= QUOTE_FUZZY_THRESHOLD);
   otherwise it is replaced by the best-matching sentence of the chunk (score >= QUOTE_REPLACE_THRESHOLD) or the
   citation is dropped;
3. the citation metadata (document name, page, label, sheet, cell range, section) comes ONLY from DB rows by chunk_id,
   and char_start/char_end must lie inside the stored page text;
4. answer sentences without any valid citation are removed; if none remain (or answerable=false) -> fallback.
"""
import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any

from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document, Page

log = logging.getLogger("citations")

_SID = re.compile(r"^\W*S?\s*(\d+)\W*$", re.I)
_MARKER = re.compile(r"\s*\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class ChunkInfo:
    """Everything the validator knows about a chunk, read from the database."""
    chunk_id: str
    document_id: str
    document_name: str
    text: str
    page_number: int | None = None
    page_label: str | None = None
    sheet_name: str | None = None
    cell_range: str | None = None
    section: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    page_text: str | None = None


@dataclass
class ValidationResult:
    ok: bool
    answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None  # why it fell back
    rejected: list[dict[str, Any]] = field(default_factory=list)  # [{source_id, reason, ...}]
    sentences_total: int = 0
    sentences_kept: int = 0


# --- text helpers -----------------------------------------------------------------------------------------------
def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """NFKC + casefold + collapsed whitespace. Returns (normalised, index map normalised -> original offset)."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = True  # also strips leading whitespace
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if c.isspace():
                if prev_space:
                    continue
                c, prev_space = " ", True
            else:
                prev_space = False
            out.append(c)
            idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


def find_quote(quote: str, chunk_text: str, fuzzy_threshold: float) -> tuple[str, str] | None:
    """Locate `quote` in `chunk_text`. Returns (excerpt taken from the chunk, 'exact'|'fuzzy') or None."""
    nq = normalize(quote)
    if not nq:
        return None
    nc, idx = normalize_with_map(chunk_text)
    pos = nc.find(nq)
    if pos >= 0:
        start, end = idx[pos], idx[pos + len(nq) - 1] + 1
        return chunk_text[start:end], "exact"
    if len(nq) >= 12:  # tiny quotes would match almost anything fuzzily
        al = fuzz.partial_ratio_alignment(nq, nc)
        if al is not None and al.score >= fuzzy_threshold and al.dest_end > al.dest_start:
            start, end = idx[al.dest_start], idx[al.dest_end - 1] + 1
            return chunk_text[start:end], "fuzzy"
    return None


def best_sentence(query: str, chunk_text: str, min_score: float) -> str | None:
    """Best-matching sentence of the chunk for `query`, or None when nothing is close enough."""
    nq = normalize(query)
    if len(nq) < 8:
        return None
    best, best_score = None, 0.0
    for sent in _SENT_SPLIT.split(chunk_text):
        sent = sent.strip()
        if len(sent) < 8:
            continue
        score = fuzz.ratio(nq, normalize(sent))
        # a sentence the quote is (nearly) part of counts too, but only if the quote is a decent share of it
        if len(nq) >= 0.5 * len(normalize(sent)):
            score = max(score, fuzz.partial_ratio(nq, normalize(sent)))
        if score > best_score:
            best, best_score = sent, score
    return best if best is not None and best_score >= min_score else None


def _norm_source_id(raw: Any) -> str | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return f"S{raw}"
    if isinstance(raw, str):
        m = _SID.match(raw.strip())
        return f"S{int(m.group(1))}" if m else None
    return None


# --- DB access --------------------------------------------------------------------------------------------------
def load_chunks(session: Session, chunk_ids: list[str]) -> dict[str, ChunkInfo]:
    """Fetch chunk + document + page rows. Unknown / malformed ids are simply absent from the result."""
    ids = []
    for c in chunk_ids:
        try:
            ids.append(uuid.UUID(str(c)))
        except ValueError:
            continue
    if not ids:
        return {}
    rows = session.execute(
        select(Chunk, Document.filename, Page.text, Page.page_label)
        .join(Document, Document.id == Chunk.document_id)
        .outerjoin(Page, (Page.document_id == Chunk.document_id) & (Page.page_number == Chunk.page_number))
        .where(Chunk.id.in_(ids))
    ).all()
    out: dict[str, ChunkInfo] = {}
    for ch, fname, page_text, page_label in rows:
        out[str(ch.id)] = ChunkInfo(
            chunk_id=str(ch.id), document_id=str(ch.document_id), document_name=fname, text=ch.text,
            page_number=ch.page_number, page_label=ch.page_label or page_label, sheet_name=ch.sheet_name,
            cell_range=ch.cell_range, section=ch.section_path, char_start=ch.char_start, char_end=ch.char_end,
            page_text=page_text)
    return out


def _offsets_ok(c: ChunkInfo) -> bool:
    if c.char_start is None and c.char_end is None:
        return True  # table chunks have no offsets
    if c.char_start is None or c.char_end is None or c.page_text is None:
        return False
    return 0 <= c.char_start <= c.char_end <= len(c.page_text)


def validate_from_db(draft: dict[str, Any], context_sources: dict[str, str], session: Session) -> ValidationResult:
    chunks = load_chunks(session, list(context_sources.values()))
    return validate(draft, context_sources, chunks)


# --- the validator ----------------------------------------------------------------------------------------------
def validate(draft: dict[str, Any], context_sources: dict[str, str], chunks: dict[str, ChunkInfo]) -> ValidationResult:
    cfg = get_settings()
    res = ValidationResult(ok=False)
    if not isinstance(draft, dict) or draft.get("answerable") is not True:
        res.reason = "not_answerable"
        return res
    raw_sentences = draft.get("answer_sentences")
    raw_quotes = draft.get("quotes")
    sentences = [s for s in raw_sentences if isinstance(s, dict)] if isinstance(raw_sentences, list) else []
    quotes: dict[str, list[str]] = {}
    for q in raw_quotes if isinstance(raw_quotes, list) else []:
        if isinstance(q, dict) and isinstance(q.get("quote"), str):
            sid = _norm_source_id(q.get("source_id"))
            if sid:
                quotes.setdefault(sid, []).append(q["quote"])
    res.sentences_total = len(sentences)

    known = {k.upper(): v for k, v in context_sources.items()}
    cit_by_chunk: dict[str, dict[str, Any]] = {}  # chunk_id -> citation (insertion order = first appearance)
    kept: list[tuple[str, list[str]]] = []  # (sentence text, [chunk_id])

    for sent in sentences:
        text = _MARKER.sub("", str(sent.get("text") or "")).strip()
        ids = sent.get("source_ids")
        if not text or not isinstance(ids, list):
            continue
        sent_chunks: list[str] = []
        for raw in ids:
            sid = _norm_source_id(raw)
            chunk_id = known.get(sid) if sid else None
            if chunk_id is None:
                res.rejected.append({"source_id": str(raw), "reason": "source_not_in_context"})
                continue
            if chunk_id in sent_chunks:
                continue
            if chunk_id in cit_by_chunk:  # already validated for an earlier sentence
                sent_chunks.append(chunk_id)
                continue
            chunk = chunks.get(chunk_id)
            if chunk is None:
                res.rejected.append({"source_id": sid, "reason": "chunk_not_in_database"})
                continue
            if not _offsets_ok(chunk):
                log.warning("chunk %s: char offsets outside stored page text", chunk_id)
                res.rejected.append({"source_id": sid, "reason": "char_offsets_outside_page"})
                continue
            excerpt, why = None, "quote_not_found"
            candidates = quotes.get(sid, [])
            for cand in candidates:
                hit = find_quote(cand, chunk.text, cfg.QUOTE_FUZZY_THRESHOLD)
                if hit:
                    excerpt = hit[0]
                    break
            if excerpt is None:  # replace with the closest sentence of the chunk, else drop
                for cand in candidates or [text]:
                    excerpt = best_sentence(cand, chunk.text, cfg.QUOTE_REPLACE_THRESHOLD)
                    if excerpt:
                        break
            if excerpt is None:
                res.rejected.append({"source_id": sid, "reason": why})
                continue
            cit_by_chunk[chunk_id] = {
                "document_id": chunk.document_id, "document_name": chunk.document_name,
                "page_number": chunk.page_number, "page_label": chunk.page_label, "sheet_name": chunk.sheet_name,
                "cell_range": chunk.cell_range, "section": chunk.section, "excerpt": excerpt.strip(),
                "chunk_id": chunk_id,
            }
            sent_chunks.append(chunk_id)
        if sent_chunks:
            kept.append((text, sent_chunks))
        else:
            res.rejected.append({"sentence": text[:80], "reason": "no_valid_citation"})

    res.sentences_kept = len(kept)
    if not kept:
        res.reason = "no_valid_citations"
        return res

    order = list(cit_by_chunk)  # numbering by first appearance in the kept sentences
    order = sorted(order, key=lambda cid: next(i for i, (_, ids) in enumerate(kept) if cid in ids))
    number = {cid: i + 1 for i, cid in enumerate(order)}
    parts = []
    for text, ids in kept:
        marks = "".join(f"[{number[c]}]" for c in sorted(set(ids), key=number.get))
        parts.append(f"{text} {marks}")
    res.answer = " ".join(parts)
    res.citations = [cit_by_chunk[c] for c in order]
    res.ok = True
    return res
