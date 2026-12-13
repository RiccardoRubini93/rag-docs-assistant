import pytest

from app.ingestion.chunker import MAX_TOKENS, chunk_page, chunk_pages
from app.ingestion.extractors import extract
from app.ingestion.types import ExtractedPage, Segment
from tests.fixtures.builders import make_docx, make_pdf, make_xlsx


def assert_invariant(doc):
    chunks = chunk_pages(doc.pages)
    pages = {p.page_number: p for p in doc.pages}
    n_text = 0
    for c in chunks:
        if c.source_type == "table":
            assert c.char_start is None
            continue
        n_text += 1
        p = pages[c.page_number]  # never crosses a page: offsets index into ONE page's text
        assert 0 <= c.char_start < c.char_end <= len(p.text)
        assert p.text[c.char_start:c.char_end] == c.text
    return chunks, n_text


def test_pdf_page_numbers_and_invariant(tmp_path):
    doc = extract(make_pdf(tmp_path / "a.pdf", pages=3), "pdf")
    assert [p.page_number for p in doc.pages] == [1, 2, 3]
    for p in doc.pages:
        assert f"unique-token-p{p.page_number}" in p.text
        assert f"unique-token-p{p.page_number % 3 + 1}" not in p.text
    chunks, n_text = assert_invariant(doc)
    assert n_text >= 3
    for c in chunks:
        if c.source_type == "text":
            assert f"unique-token-p{c.page_number}" in c.text
            assert c.bbox and len(c.bbox) == 4
    assert doc.metadata.get("title") == "Fixture PDF" and doc.metadata.get("author") == "Test Author"


def test_pdf_table_chunk(tmp_path):
    doc = extract(make_pdf(tmp_path / "a.pdf"), "pdf")
    tables = [c for c in chunk_pages(doc.pages) if c.source_type == "table"]
    assert tables and tables[0].page_number == 2
    assert "| Item | Qty | Price |" in tables[0].text and "Apple" in tables[0].text


def test_pdf_scanned_page_flagged(tmp_path):
    doc = extract(make_pdf(tmp_path / "a.pdf", pages=3, blank_page=2), "pdf")
    assert [p.is_scanned for p in doc.pages] == [False, True, False]
    assert any("page 2" in w for w in doc.warnings)


def test_docx_sections_and_paragraphs(tmp_path):
    doc = extract(make_docx(tmp_path / "a.docx"), "docx")
    chunks, _ = assert_invariant(doc)
    text = [c for c in chunks if c.source_type == "text"]
    assert len(text) == 1  # small doc -> one chunk starting at the first segment
    segs = {doc.pages[0].text[s.start:s.end]: s for s in doc.pages[0].segments}
    assert segs["Scope paragraph about widgets."].section_path == "Introduction > Scope"
    assert segs["Scope paragraph about widgets."].paragraph_index == 3
    assert segs["Results paragraph about gadgets."].section_path == "Results"
    table = [c for c in chunks if c.source_type == "table"][0]
    assert "| alpha | 1 |" in table.text and table.section_path == "Results"
    assert doc.metadata["title"] == "Fixture DOCX"


def test_xlsx_sheet_and_cell_range(tmp_path):
    doc = extract(make_xlsx(tmp_path / "a.xlsx", rows=45), "xlsx")
    assert [p.sheet_name for p in doc.pages] == ["Sales", "Notes"]
    chunks = chunk_pages(doc.pages)
    sales = [c for c in chunks if c.sheet_name == "Sales" and c.source_type == "table"]
    assert [c.cell_range for c in sales] == ["A1:F21", "A22:F41", "A42:F46"]
    assert all(c.text.startswith("| Region | Q1 |") for c in sales)  # header repeated
    assert [c.page_number for c in chunks if c.sheet_name == "Notes"] == [2]
    assert [c for c in chunks if c.sheet_name == "Notes"][0].cell_range == "A1:B2"


def test_chunker_long_page_overlap_and_invariant():
    words = [f"w{i}" for i in range(5000)]
    text = " ".join(words)
    page = ExtractedPage(page_number=7, text=text, segments=[Segment(0, len(text))])
    chunks = chunk_page(page)
    assert len(chunks) > 3
    for c in chunks:
        assert page.text[c.char_start:c.char_end] == c.text
        assert c.token_count <= MAX_TOKENS + 2 and c.page_number == 7
    assert chunks[1].char_start < chunks[0].char_end or chunks[1].char_start == chunks[0].char_end
    assert chunks[-1].char_end == len(text)


def test_chunker_overlap_between_segments():
    paras = [" ".join(f"p{i}w{j}" for j in range(100)) for i in range(30)]
    text, segs, pos = "", [], 0
    for p in paras:
        if text:
            text += "\n\n"
        segs.append(Segment(len(text), len(text) + len(p)))
        text += p
    chunks = chunk_page(ExtractedPage(page_number=1, text=text, segments=segs))
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        assert b.char_start < a.char_end  # overlap
        assert b.char_start > a.char_start  # progress
    for c in chunks:
        assert text[c.char_start:c.char_end] == c.text


def test_unsupported_type(tmp_path):
    with pytest.raises(ValueError):
        extract(tmp_path / "x.txt", "txt")
