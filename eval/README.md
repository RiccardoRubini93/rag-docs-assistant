# eval/ – RAG evaluation

Synthetic, non-confidential data and an API-level evaluation harness. Nothing here needs a paid key.

```bash
python -m venv .venv && . .venv/bin/activate
pip install httpx pyyaml pymupdf python-docx openpyxl reportlab pillow rapidfuzz "psycopg[binary]" pytesseract numpy opencv-python-headless
python eval/make_samples.py                       # (re)generate eval/sample_docs/ (run_eval.py does it if missing)
python eval/run_eval.py --mode fake --base-url http://localhost:8000/api/v1
```

- `make_samples.py` – 2 digital PDFs (travel policy 5 p., expense policy 3 p.), 1 scanned image-only PDF with a table
  (2 p.), 1 DOCX (headings + table), 1 XLSX (2 sheets). Every PDF page = one topic with its key fact first.
- `questions.yaml` – 34 questions (27 answerable incl. 3 multi-doc, 4 follow-up chains; 7 unanswerable, 2 of them
  "near misses" that share vocabulary with the documents). Schema is described in the file header.
- `run_eval.py` – uploads the samples (deleting older documents with the same filenames first), waits for `ready`,
  asks all questions restricted to the uploaded documents (`filters.document_ids`), writes `reports/<timestamp>.md|json`
  and deletes the uploaded documents again (`--keep` to keep). Exit code 1 if citation validity < 100 %.
  Metric definitions: see the module docstring.
- `--db-url` (default `postgresql://rag:rag@localhost:5432/rag`, the compose DB port) is only used to map the chunk ids in
  `trace.retrieved` to document/page for hit@5 and MRR. If unreachable, retrieval metrics fall back to the cited chunks
  (flagged `citations-proxy` in the report).
- Citation validity re-opens the *local* sample file. For the scanned PDF it runs an independent OCR (grid lines removed,
  Tesseract); that needs the `tesseract` binary on the machine running the eval, otherwise the API's stored page text
  is used instead (flagged in the JSON).
- `--api-key` / `API_KEY` for a protected API. `--mode real` only labels the report; run it only with a key you supply.

## Reproducibility
Fake mode is deterministic for statuses, answers, citations, hit@5, page accuracy, citation validity, fact presence and
fallback rates. MRR can differ by about ±0.01 between runs (random UUID tie-breaks in retrieval, see report notes).
`eval/reports/` keeps old reports; delete them freely.

## Fake-mode caveats (by design of the fake LLM)
The fake LLM is extractive (quotes the first 300 characters of the best-overlapping chunk), so it cannot combine two
sources (multi-document questions show ~50 % fact presence) and it answers *near-miss* questions that share words
with the documents (u06, u07). Those are expected in fake mode and reported separately; they need a real LLM to judge.
