"""Plain data structures passed between extractors, chunker and the worker."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Segment:
    """A span [start, end) of ExtractedPage.text with location attributes (a PDF block, a DOCX paragraph,
    an XLSX row). Chunks of source_type 'text' are built from consecutive segments."""
    start: int
    end: int
    bbox: list[float] | None = None
    section_path: str | None = None
    paragraph_index: int | None = None


@dataclass
class TableChunk:
    """A table rendered as Markdown. Digital tables are not part of page.text (no offsets). OCR tables ARE
    appended to page.text (after the OCR text), so char_start/char_end are set and the M1 invariant holds.
    `rows` (header first) is optional; when present the chunker also emits header-repeating row-group chunks."""
    text: str
    bbox: list[float] | None = None
    cell_range: str | None = None
    section_path: str | None = None
    paragraph_index: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    rows: list[list[str]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedPage:
    page_number: int  # 1-based
    text: str
    page_label: str | None = None
    sheet_name: str | None = None
    is_scanned: bool = False
    ocr_confidence: float | None = None
    segments: list[Segment] = field(default_factory=list)
    tables: list[TableChunk] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)  # OCR run info (engine, dpi, deskew angle, langs)


@dataclass
class ExtractedDocument:
    pages: list[ExtractedPage]
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ChunkData:
    page_number: int
    text: str
    token_count: int
    source_type: str = "text"  # text | ocr | table
    page_label: str | None = None
    sheet_name: str | None = None
    cell_range: str | None = None
    section_path: str | None = None
    paragraph_index: int | None = None
    bbox: list[float] | None = None
    char_start: int | None = None
    char_end: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # stored in chunks.metadata
