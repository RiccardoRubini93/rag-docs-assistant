"""OCR one PDF page -> ExtractedPage (text + paragraph segments + table chunks + confidence).

page.text layout (so that page.text[char_start:char_end] == chunk.text holds for every non-row-group chunk):
    <paragraph 1>\\n\\n<paragraph 2>...\\n\\n<table 1 as Markdown>\\n\\n<table 2 as Markdown>
Table words are excluded from the paragraphs; tables are appended after the running text (reading order between text
and tables is therefore not preserved in page.text, but each table keeps its true page `bbox`).
Coordinates (bbox) are PDF points of the rendered page: pixels * 72 / dpi.
"""
import logging

import pymupdf

from ..extractors.common import clean_rows, md_table
from ..types import ExtractedPage, Segment, TableChunk
from .base import OCRProvider, OCRWord
from .preprocess import preprocess, rasterize
from .tables import OCRTable, blank_tables, build_tables

log = logging.getLogger("ingestion.ocr")


def _paragraphs(words: list[OCRWord]) -> list[tuple[str, list[OCRWord]]]:
    groups: dict[tuple[int, int], list[OCRWord]] = {}
    for w in words:
        groups.setdefault((w.block, w.par), []).append(w)
    out = []
    for key in sorted(groups):
        lines: dict[int, list[OCRWord]] = {}
        for w in sorted(groups[key], key=lambda w: (w.line, w.left)):
            lines.setdefault(w.line, []).append(w)
        text = "\n".join(" ".join(w.text for w in ws) for _, ws in sorted(lines.items()))
        out.append((text, groups[key]))
    return out


def _pt(box, k: float) -> list[float]:
    return [round(v * k, 2) for v in box]


def _table_meta(rows: list[list[str]], t: OCRTable, k: float) -> dict:
    return {
        "ocr_confidence": None if t.confidence is None else round(t.confidence, 1),
        "ocr_engine": "tesseract",
        "table": {"n_rows": len(rows), "n_cols": len(rows[0]), "header": rows[0], "rows": rows[1:],
                  "bbox": _pt(t.bbox, k)},
    }


def ocr_page(pg: pymupdf.Page, page_number: int, provider: OCRProvider, langs: str, dpi: int = 300,
             page_label: str | None = None) -> ExtractedPage:
    k = 72.0 / dpi
    gray, skew = preprocess(rasterize(pg, dpi))
    tables = build_tables(gray, provider, langs)
    text_words = provider.recognize(blank_tables(gray, tables), langs)
    paras = _paragraphs(text_words)
    words = text_words + [w for t in tables for w in t.words]  # page confidence covers text and table words

    parts: list[str] = []
    segs: list[Segment] = []
    pos = 0
    for text, ws in paras:
        if parts:
            pos += 2
        box = [min(w.left for w in ws), min(w.top for w in ws), max(w.right for w in ws), max(w.bottom for w in ws)]
        segs.append(Segment(pos, pos + len(text), bbox=_pt(box, k)))
        parts.append(text)
        pos += len(text)

    chunks: list[TableChunk] = []
    for t in sorted(tables, key=lambda t: (t.bbox[1], t.bbox[0])):
        rows = clean_rows(t.rows)
        md = md_table(rows)
        if not md:
            continue
        if parts:
            pos += 2
        chunks.append(TableChunk(text=md, bbox=_pt(t.bbox, k), char_start=pos, char_end=pos + len(md), rows=rows,
                                 meta=_table_meta(rows, t, k)))
        parts.append(md)
        pos += len(md)

    conf = sum(w.conf for w in words) / len(words) if words else None
    return ExtractedPage(
        page_number=page_number, text="\n\n".join(parts), page_label=page_label, is_scanned=True,
        ocr_confidence=None if conf is None else round(conf, 1), segments=segs, tables=chunks,
        meta={"ocr_engine": provider.name, "ocr_dpi": dpi, "deskew_degrees": round(skew, 2), "ocr_langs": langs})
