"""Chunker: ~500-800 tokens with overlap, never crossing a page/sheet boundary.

Invariant (mandatory, used by citation validation): for every chunk with char_start/char_end,
    page.text[char_start:char_end] == chunk.text
Chunks are therefore always exact slices of the page text, built from whole segments, or from word
windows when a single segment is larger than the maximum. Digital table chunks carry no offsets; OCR tables are part of the page text and carry offsets; row-group chunks
(header repeated) carry none.
Tokens are approximated as ceil(words * 1.3) (no tokenizer dependency).
"""
import math
import re

from .extractors.common import md_table
from .types import ChunkData, ExtractedPage, Segment

TARGET_TOKENS = 600
MAX_TOKENS = 800
OVERLAP_TOKENS = 80
ROW_GROUP_ROWS = 15  # data rows per row-group chunk
_WORD = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    return math.ceil(len(_WORD.findall(text)) * 1.3)


def _split_big(page_text: str, seg: Segment, max_tokens: int, target: int, overlap: int) -> list[Segment]:
    """Split a segment larger than max_tokens into overlapping word windows (~target tokens each)."""
    if count_tokens(page_text[seg.start:seg.end]) <= max_tokens:
        return [seg]
    words = [(seg.start + m.start(), seg.start + m.end()) for m in _WORD.finditer(page_text[seg.start:seg.end])]
    size = max(1, int(target / 1.3))
    stride = max(1, size - int(overlap / 1.3))
    out = []
    for i in range(0, len(words), stride):
        out.append(Segment(words[i][0], words[min(i + size, len(words)) - 1][1], seg.bbox, seg.section_path,
                           seg.paragraph_index))
        if i + size >= len(words):
            break
    return out


def _union(boxes: list[list[float] | None]) -> list[float] | None:
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def chunk_page(page: ExtractedPage, target: int = TARGET_TOKENS, max_tokens: int = MAX_TOKENS,
               overlap: int = OVERLAP_TOKENS) -> list[ChunkData]:
    source_type = "ocr" if page.ocr_confidence is not None else "text"
    segs: list[Segment] = []
    for s in page.segments:
        if page.text[s.start:s.end].strip():
            segs.extend(_split_big(page.text, s, max_tokens, target, overlap))
    tok = [count_tokens(page.text[s.start:s.end]) for s in segs]
    out: list[ChunkData] = []
    i = 0
    while i < len(segs):
        j, total = i, 0
        while j < len(segs) and (j == i or total + tok[j] <= target):
            total += tok[j]
            j += 1
        first = segs[i]
        start, end = first.start, segs[j - 1].end
        text = page.text[start:end]
        out.append(ChunkData(
            page_number=page.page_number, text=text, token_count=count_tokens(text), source_type=source_type,
            page_label=page.page_label, sheet_name=page.sheet_name, section_path=first.section_path,
            paragraph_index=first.paragraph_index, bbox=_union([x.bbox for x in segs[i:j]]),
            char_start=start, char_end=end,
            meta={**page.meta, "page_ocr_confidence": page.ocr_confidence} if source_type == "ocr" else {}))
        if j >= len(segs):
            break
        k, acc = j, 0  # step back to include ~overlap tokens, always making progress
        # include whole segments up to ~overlap tokens; always allow one segment of up to target/3 tokens
        while k - 1 > i and (acc + tok[k - 1] <= overlap or (acc == 0 and tok[k - 1] <= target // 3)):
            k -= 1
            acc += tok[k]
        i = max(k, i + 1)
    for t in page.tables:
        out.append(ChunkData(
            page_number=page.page_number, text=t.text, token_count=count_tokens(t.text), source_type="table",
            page_label=page.page_label, sheet_name=page.sheet_name, cell_range=t.cell_range,
            section_path=t.section_path, paragraph_index=t.paragraph_index, bbox=t.bbox,
            char_start=t.char_start, char_end=t.char_end, meta={**page.meta, **t.meta}))
        out.extend(_row_groups(page, t, max_tokens))
    return out


def _row_groups(page: ExtractedPage, t, max_tokens: int) -> list[ChunkData]:
    """Large tables (> ROW_GROUP_ROWS data rows or > max_tokens) are ALSO split into row-group chunks that repeat the
    header row. They are not contiguous slices of page.text, so they carry no char offsets (full-table chunk does)."""
    if not t.rows or len(t.rows) < 2:
        return []
    header, body = t.rows[0], t.rows[1:]
    if len(body) <= ROW_GROUP_ROWS and count_tokens(t.text) <= max_tokens:
        return []
    out = []
    for n, i in enumerate(range(0, len(body), ROW_GROUP_ROWS)):
        grp = body[i:i + ROW_GROUP_ROWS]
        text = md_table([header] + grp)
        meta = {**page.meta, **t.meta}
        if "table" in meta:
            meta["table"] = {**meta["table"], "n_rows": len(grp) + 1, "rows": grp}
        meta["row_group"] = {"index": n, "first_row": i + 1, "last_row": i + len(grp), "total_rows": len(body)}
        out.append(ChunkData(
            page_number=page.page_number, text=text, token_count=count_tokens(text), source_type="table",
            page_label=page.page_label, sheet_name=page.sheet_name, section_path=t.section_path, bbox=t.bbox,
            meta=meta))
    return out


def chunk_pages(pages: list[ExtractedPage]) -> list[ChunkData]:
    return [c for p in pages for c in chunk_page(p)]
