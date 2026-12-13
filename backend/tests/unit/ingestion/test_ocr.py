"""OCR tests. Real-Tesseract tests are skipped when the `tesseract` binary is missing (it is in the worker image)."""
import shutil

import pytest

from app.ingestion.chunker import ROW_GROUP_ROWS, chunk_pages
from app.ingestion.extractors import extract
from app.ingestion.extractors.pdf import extract_pdf
from app.ingestion.ocr import OCRProvider, OCRWord, get_ocr_provider, normalize_langs
from app.ingestion.types import ExtractedPage, TableChunk
from tests.fixtures.builders import make_mixed_pdf, make_pdf, make_scanned_pdf

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def assert_offsets(doc, chunks):
    pages = {p.page_number: p for p in doc.pages}
    for c in chunks:
        if c.char_start is not None:
            assert pages[c.page_number].text[c.char_start:c.char_end] == c.text


@needs_tesseract
def test_scanned_pdf_ocr_text_table_confidence(tmp_path):
    doc = extract(make_scanned_pdf(tmp_path / "scan.pdf"), "pdf")
    (page,) = doc.pages
    assert page.is_scanned and page.ocr_confidence and page.ocr_confidence > 80
    assert "Contoso" in page.text and "INV-2024-0042" in page.text
    chunks = chunk_pages(doc.pages)
    assert_offsets(doc, chunks)
    ocr = [c for c in chunks if c.source_type == "ocr"]
    assert ocr and "Quarterly inventory report" in ocr[0].text and "Item" not in ocr[0].text  # table text is not duplicated
    (tbl,) = [c for c in chunks if c.source_type == "table"]
    assert tbl.page_number == 1 and tbl.bbox and len(tbl.bbox) == 4
    lines = tbl.text.splitlines()
    assert lines[0].replace(" ", "") == "|Item|Qty|Price|" and set(lines[1]) <= {"|", "-"}
    for cell in ("Apple", "Pear", "Cherry", "1.50", "2.00", "7.25"):
        assert cell in tbl.text
    assert tbl.char_start is not None  # OCR table markdown is part of page.text
    assert 0 < tbl.meta["ocr_confidence"] <= 100
    assert tbl.meta["table"]["header"] == ["Item", "Qty", "Price"]
    assert tbl.meta["table"]["rows"][0] == ["Apple", "3", "1.50"]
    assert not doc.warnings  # confidence above OCR_MIN_CONFIDENCE


@needs_tesseract
def test_skewed_noisy_scan_is_deskewed(tmp_path):
    doc = extract(make_scanned_pdf(tmp_path / "scan.pdf", rotate_deg=2.5, noise=True), "pdf")
    page = doc.pages[0]
    assert abs(page.meta["deskew_degrees"] - 2.5) < 0.5
    assert "Contoso" in page.text
    tbl = [c for c in chunk_pages(doc.pages) if c.source_type == "table"]
    assert tbl and "Cherry" in tbl[0].text and "7.25" in tbl[0].text


@needs_tesseract
def test_mixed_pdf_is_handled_page_by_page(tmp_path):
    doc = extract(make_mixed_pdf(tmp_path / "mixed.pdf"), "pdf")
    assert [p.is_scanned for p in doc.pages] == [False, True, False]
    assert [p.ocr_confidence is not None for p in doc.pages] == [False, True, False]
    assert "unique-token-p1" in doc.pages[0].text and "unique-token-p3" in doc.pages[2].text
    chunks = chunk_pages(doc.pages)
    assert_offsets(doc, chunks)
    by_page = {}
    for c in chunks:
        by_page.setdefault(c.page_number, set()).add(c.source_type)
    assert by_page[1] == {"text"} and by_page[3] == {"text"}
    assert by_page[2] == {"ocr", "table"}
    assert "Cherry" in next(c.text for c in chunks if c.source_type == "table" and c.page_number == 2)


def test_digital_pdf_untouched_by_ocr(tmp_path):
    class Boom(OCRProvider):
        name = "boom"

        def recognize(self, image, langs, single_block=False):
            raise AssertionError("OCR must not run on digital pages")

    doc = extract_pdf(make_pdf(tmp_path / "d.pdf", pages=2, with_table=False), ocr=Boom())
    assert not any(p.is_scanned for p in doc.pages) and not doc.warnings


class FuzzyProvider(OCRProvider):
    """Deterministic fake: one low-confidence word per page."""
    name = "fuzzy"

    def recognize(self, image, langs, single_block=False):
        return [OCRWord("blurry", 31.0, 10, 10, 80, 30, 1, 1, 1)] if not single_block else []


def test_low_confidence_flags_page_and_warns(tmp_path):
    doc = extract_pdf(make_scanned_pdf(tmp_path / "s.pdf"), ocr=FuzzyProvider(), ocr_min_confidence=60)
    assert doc.pages[0].ocr_confidence == 31.0
    assert any("low OCR confidence" in w for w in doc.warnings)  # -> pipeline sets ready_with_warnings
    doc = extract_pdf(make_scanned_pdf(tmp_path / "s.pdf"), ocr=FuzzyProvider(), ocr_min_confidence=20)
    assert not doc.warnings


def test_ocr_failure_keeps_document_with_warning(tmp_path):
    class Broken(OCRProvider):
        name = "broken"

        def recognize(self, image, langs, single_block=False):
            raise RuntimeError("engine down")

    doc = extract_pdf(make_scanned_pdf(tmp_path / "s.pdf"), ocr=Broken())
    assert doc.pages[0].is_scanned and doc.pages[0].ocr_confidence is None
    assert any("OCR failed" in w for w in doc.warnings)


def test_large_table_gets_row_group_chunks_with_repeated_header():
    rows = [["ID", "Name"]] + [[str(i), f"item{i}"] for i in range(1, 41)]
    from app.ingestion.extractors.common import md_table
    md = md_table(rows)
    page = ExtractedPage(1, md, ocr_confidence=90.0, tables=[TableChunk(md, bbox=[0, 0, 1, 1], char_start=0,
                         char_end=len(md), rows=rows, meta={"table": {"header": rows[0], "rows": rows[1:]}})])
    tables = [c for c in chunk_pages([page]) if c.source_type == "table"]
    full, groups = tables[0], tables[1:]
    assert full.char_start == 0 and full.text == md
    assert len(groups) == -(-40 // ROW_GROUP_ROWS)
    for g in groups:
        assert g.text.startswith("| ID | Name |") and g.char_start is None
        assert g.meta["row_group"]["total_rows"] == 40 and g.meta["table"]["header"] == ["ID", "Name"]
    assert "item40" in groups[-1].text and "item1 " not in groups[-1].text


def test_helpers():
    assert normalize_langs("eng, deu") == "eng+deu" and normalize_langs("") == "eng"
    with pytest.raises(ValueError):
        get_ocr_provider("cloudx")
