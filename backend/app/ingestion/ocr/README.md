# OCR (M2)

Offline OCR for scanned PDF pages. No cloud calls.

## Flow (per page, `extractors/pdf.py` -> `ocr/page.py`)
1. **Scan detection** (`extractors/common.is_scanned`): PyMuPDF text < 20 chars, OR the largest single image covers
   >= 85 % of the page. Decided per page, so mixed PDFs work; digital pages never touch OCR.
2. **Pre-processing** (`preprocess.py`): rasterize at `OCR_DPI` (300) grayscale -> deskew (minAreaRect on text lines,
   +-15 deg, corrected if >= 0.1 deg) -> denoise (`fastNlMeansDenoising`).
3. **Tables** (`tables.py`): img2table finds *bordered* tables and the cell grid (structure only). Each cell is cropped
   and OCR'd with Tesseract (psm 6) through the provider; table area is blanked before the page pass.
   Deviation from "img2table with Tesseract backend": we use img2table for structure only and do the cell OCR ourselves
   so that every word has a confidence and the engine stays behind `OCRProvider`.
4. **Text**: Tesseract (psm 3) word list -> paragraphs (block/par/line) -> `Segment`s -> chunker -> `source_type=ocr`.
5. **Quality**: `pages.ocr_confidence` = mean word confidence (0-100, text + table words). Below `OCR_MIN_CONFIDENCE`
   (default 60) -> warning `page N: low OCR confidence` -> document `ready_with_warnings`. A scanned page with no
   recognized text, or an OCR crash (page then keeps its text layer, if any), also adds a warning.
   Reprocess = new job = `process_document` re-extracts the file, so OCR is re-run.

## page.text layout and offsets
`<paragraph>\n\n<paragraph>...\n\n<table 1 markdown>\n\n<table 2 markdown>`. Table markdown is appended to the page
text, so the invariant `page.text[char_start:char_end] == chunk.text` holds for OCR text chunks and for the
full-table chunk. Row-group chunks (header repeated) are not contiguous slices and have `char_start/char_end = NULL`.
Tables sit after the text in `page.text`; their real position is the chunk `bbox`.

## Chunks
| source_type | text | bbox (PDF points, rendered page) | metadata |
|---|---|---|---|
| `ocr` | paragraphs | union of paragraph boxes | `page_ocr_confidence`, `ocr_engine`, `ocr_dpi`, `deskew_degrees`, `ocr_langs` |
| `table` | Markdown with header row | table box | `ocr_confidence` (mean of the table's cell words), `table` = `{n_rows, n_cols, header, rows, bbox}` |
| `table` (row group) | header + <= 15 rows; emitted *in addition* when a table has > 15 data rows or > 800 tokens | table box | as above (`table.rows` = that group) + `row_group` = `{index, first_row, last_row, total_rows}` |

## Settings (`app.core.config`)
`OCR_PROVIDER=tesseract`, `OCR_LANGS=eng` (e.g. `eng+deu`; packs must be installed in the image),
`OCR_MIN_CONFIDENCE=60`, `OCR_DPI=300`.

## Plugging in another engine
Implement `OCRProvider.recognize(image, langs, single_block) -> list[OCRWord]` (see `base.py`) and register it in
`get_ocr_provider` + the `OCR_PROVIDER` literal. Only `tesseract` exists.

## Assumptions / limits
Bordered tables only (no borderless detection); merged cells are read as their grid cells; rotated pages beyond +-15 deg
are not corrected; multi-column layouts rely on Tesseract's block order; ~2-5 s per page on CPU.
