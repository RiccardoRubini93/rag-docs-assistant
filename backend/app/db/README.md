# DB schema (migration `alembic/versions/0002_schema.py`, models in `models.py`)

- `documents`: id, filename, file_type (pdf|docx|xlsx), mime_type, size, sha256, storage_path, status
  (queued|processing|ready|ready_with_warnings|failed), error, page_count, metadata jsonb (extracted title/author/dates
  + `warnings` list), created_at, updated_at.
- `pages` (PK document_id+page_number, 1-based): page_label, sheet_name, text, is_scanned, ocr_confidence.
  PDF = page, XLSX = sheet, DOCX = one page (no fixed pagination).
- `chunks`: location (page_number, page_label, sheet_name, cell_range, section_path, paragraph_index, bbox jsonb
  `[x0,y0,x1,y1]` in PDF points), source_type text|ocr|table, char_start/char_end, text, token_count,
  `embedding vector(EMBEDDING_DIM)` (HNSW, cosine), `tsv` generated `to_tsvector('english', text)` (GIN), metadata.
- `ingestion_jobs`: id, document_id, status (queued|processing|ready|failed), attempts, error, created/started/finished/updated.
- `conversations`, `messages` (role user|assistant, content, status answered|fallback, `citations` jsonb, `trace` jsonb).

Assumptions: 
- For `source_type` text/ocr, `pages.text[char_start:char_end] == chunks.text` exactly. Table chunks (PDF/DOCX tables,
  every XLSX chunk) are Markdown, not slices of page text, so char_start/char_end are NULL.
- XLSX `cell_range`: first chunk of a sheet starts at the header row (A1:F21); later chunks cover only their data rows
  (A22:F41) while the text repeats the header. Empty rows are skipped; range is from first to last row in the batch.
- Tokens are estimated as ceil(words*1.3). Chunks: target 600, max 800 tokens, 80 overlap, never across pages/sheets.
- EMBEDDING_DIM is read when the migration runs; changing it later needs a new migration + reprocess of all documents.
- Deleting a document cascades to pages, chunks (vectors) and jobs.
