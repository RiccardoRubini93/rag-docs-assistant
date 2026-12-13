"""DOCX extraction. A DOCX has no fixed pages, so the whole document is page 1.
Headings build section_path ("Intro > Scope"); paragraph_index counts body paragraphs (0-based)."""
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from ..types import ExtractedDocument, ExtractedPage, Segment, TableChunk
from .common import md_table


def _heading_level(p: Paragraph) -> int | None:
    name = (p.style.name or "") if p.style is not None else ""
    if name == "Title":
        return 1
    if name.startswith("Heading "):
        try:
            return int(name.split()[1])
        except ValueError:
            return None
    return None


def extract_docx(path: str | Path) -> ExtractedDocument:
    d = docx.Document(str(path))
    cp = d.core_properties
    meta = {k: v for k, v in {
        "title": cp.title, "author": cp.author, "subject": cp.subject,
        "created": cp.created.isoformat() if cp.created else None,
        "modified": cp.modified.isoformat() if cp.modified else None}.items() if v}

    parts: list[str] = []
    segs: list[Segment] = []
    tables: list[TableChunk] = []
    stack: list[tuple[int, str]] = []
    pos = 0
    pidx = -1
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        section = " > ".join(t for _, t in stack) or None
        if tag == "p":
            p = Paragraph(el, d)
            txt = p.text.strip()
            pidx += 1
            if not txt:
                continue
            lvl = _heading_level(p)
            if lvl is not None:
                while stack and stack[-1][0] >= lvl:
                    stack.pop()
                stack.append((lvl, txt))
                section = " > ".join(t for _, t in stack)
            if parts:
                pos += 2
            segs.append(Segment(pos, pos + len(txt), section_path=section, paragraph_index=pidx))
            parts.append(txt)
            pos += len(txt)
        elif tag == "tbl":
            t = Table(el, d)
            md = md_table([[c.text for c in r.cells] for r in t.rows])
            if md:
                tables.append(TableChunk(text=md, section_path=section, paragraph_index=pidx if pidx >= 0 else None))
    page = ExtractedPage(page_number=1, text="\n\n".join(parts), segments=segs, tables=tables)
    return ExtractedDocument(pages=[page], metadata=meta)
