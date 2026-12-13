# Ingestion

- `service.py` (API-facing, take a Session; caller commits via `app.db.session_scope()`):
  `create_document(session, filename, bytes|file, mime_type=None)` (raises `UnsupportedFileType`), `list_documents`,
  `get_document`, `get_pages`, `get_page`, `delete_document`, `reprocess_document`.
- `worker.py`: `python -m app.ingestion.worker` — `FOR UPDATE SKIP LOCKED` polling; jobs stuck in `processing`
  >10 min (crashed worker) are re-queued. Failure -> job+document `failed` with `error`.
- `pipeline.py`: extract -> chunk -> embed (configured EmbeddingProvider) -> store.
- `extractors/` pdf (PyMuPDF + pdfplumber tables), docx, xlsx. Scanned pages (per-page detection)
  are OCR'd with Tesseract + img2table tables, see `ocr/README.md` (low confidence -> `ready_with_warnings`).
- `chunker.py`: see invariant in its docstring.

Tests: `pytest tests/unit/ingestion` (extractors/chunker need no DB; `test_job_lifecycle.py` needs the compose Postgres
and is skipped otherwise).
