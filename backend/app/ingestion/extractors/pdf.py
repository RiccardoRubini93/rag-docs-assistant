"""Digital PDF extraction: PyMuPDF text blocks (with bboxes) + pdfplumber tables as Markdown."""
import logging
from pathlib import Path

import pymupdf

from ..types import ExtractedDocument, ExtractedPage, Segment, TableChunk
from ..ocr import OCRProvider
from .common import is_scanned, md_table

log = logging.getLogger("ingestion.pdf")


def _tables(pdf_path: Path) -> dict[int, list[TableChunk]]:
    import pdfplumber

    found: dict[int, list[TableChunk]] = {}
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, p in enumerate(pdf.pages, start=1):
            for t in p.find_tables():
                md = md_table(t.extract())
                if md:
                    found.setdefault(i, []).append(TableChunk(text=md, bbox=[round(v, 2) for v in t.bbox]))
    return found


def _image_coverage(pg: pymupdf.Page) -> float:
    """Fraction of the page area covered by its largest single image."""
    area = abs(pg.rect) or 1.0
    best = 0.0
    for info in pg.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & pg.rect
        best = max(best, abs(r) / area if not r.is_empty else 0.0)
    return best


def _ocr_or_keep(pg, page: ExtractedPage, ocr: OCRProvider, langs: str, dpi: int, min_conf: float,
                 warnings: list[str]) -> ExtractedPage:
    from ..ocr.page import ocr_page

    n = page.page_number
    try:
        o = ocr_page(pg, n, ocr, langs, dpi, page_label=page.page_label)
    except Exception as e:  # OCR engine missing/crashed: keep whatever the text layer had, flag the document
        log.exception("OCR failed on page %s", n)
        warnings.append(f"page {n}: OCR failed ({type(e).__name__}: {e})")
        return page
    if o.ocr_confidence is None:
        warnings.append(f"page {n}: scanned page but OCR found no text")
    elif o.ocr_confidence < min_conf:
        warnings.append(f"page {n}: low OCR confidence ({o.ocr_confidence:.0f} < {min_conf:g})")
    return o


def extract_pdf(path: str | Path, ocr: OCRProvider | None = None, ocr_min_confidence: float | None = None,
                ocr_langs: str | None = None, ocr_dpi: int | None = None) -> ExtractedDocument:
    """Digital pages use the PyMuPDF text layer; pages detected as scanned are OCR'd (page by page, so mixed PDFs
    work). Settings default to app config (OCR_PROVIDER, OCR_LANGS, OCR_MIN_CONFIDENCE, OCR_DPI)."""
    from app.core.config import get_settings
    from ..ocr import get_ocr_provider, normalize_langs

    st = get_settings()
    ocr = ocr or get_ocr_provider(st.OCR_PROVIDER)
    min_conf = st.OCR_MIN_CONFIDENCE if ocr_min_confidence is None else ocr_min_confidence
    langs = normalize_langs(ocr_langs or st.OCR_LANGS)
    dpi = ocr_dpi or st.OCR_DPI
    path = Path(path)
    doc = pymupdf.open(str(path))
    meta = {k: v for k, v in (doc.metadata or {}).items() if v and k in
            ("title", "author", "subject", "creationDate", "modDate", "producer")}
    labels = [pg.get_label() or None for pg in doc]
    result = ExtractedDocument(pages=[], metadata=meta)
    try:
        tables = _tables(path)
    except Exception as e:  # tables are best-effort
        tables = {}
        result.warnings.append(f"table extraction failed: {e}")
    for i, pg in enumerate(doc, start=1):
        parts: list[str] = []
        segs: list[Segment] = []
        pos = 0
        blocks = sorted((b for b in pg.get_text("blocks") if b[6] == 0), key=lambda b: (b[5], b[1], b[0]))
        for b in blocks:
            txt = b[4].strip()
            if not txt:
                continue
            if parts:
                pos += 2  # "\n\n" separator
            segs.append(Segment(pos, pos + len(txt), bbox=[round(v, 2) for v in b[:4]]))
            parts.append(txt)
            pos += len(txt)
        page = ExtractedPage(page_number=i, text="\n\n".join(parts), page_label=labels[i - 1], segments=segs,
                             tables=tables.get(i, []))
        page.is_scanned = is_scanned(page, image_coverage=_image_coverage(pg))
        if page.is_scanned:
            page = _ocr_or_keep(pg, page, ocr, langs, dpi, min_conf, result.warnings)
        result.pages.append(page)
    doc.close()
    return result
