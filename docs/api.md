# API summary (for the CRM integration)

Base URL `http://localhost:8000/api/v1` · interactive docs `http://localhost:8000/docs` (OpenAPI at `/openapi.json`).
JSON everywhere except file upload/download. Errors: `{"detail": "..."}`. If `API_KEY` is set, send `X-API-Key: <key>`
(401 otherwise).

## Documents
| Method & path | Input | Output / errors |
|---|---|---|
| `POST /documents` | multipart field `file` (**PDF, DOCX, XLSX**, ≤ `MAX_UPLOAD_MB`=50) | **202** `Document` (`status: queued`). 413 too large · 415 wrong type/content · 422 no file |
| `GET /documents?limit&offset` | – | `{items: Document[], total}` newest first |
| `GET /documents/{id}` | – | `Document`; 404 |
| `DELETE /documents/{id}` | – | 204 (also removes pages, chunks, file); 404 |
| `POST /documents/{id}/reprocess` | – | 202 `Document` (queued again); 404 |
| `GET /documents/{id}/file` | – | original bytes, `Content-Disposition: inline` (PDF viewer: append `#page=N`); 404 |
| `GET /documents/{id}/pages/{n}` | n ≥ 1 | `{document_id, page_number, page_label, text}` (PDF page / XLSX sheet / DOCX = 1); 404 |

`Document`: `{id, name, mime_type, size_bytes, page_count, status, warnings[], error, created_at, updated_at}`;
`status` ∈ `queued | processing | ready | ready_with_warnings | failed`. Processing is asynchronous (worker): poll
`GET /documents/{id}`.

## Chat
`POST /chat`
```json
{"message": "When must invoices be paid?", "conversation_id": null,
 "filters": {"document_ids": [], "file_types": ["pdf"], "created_from": null, "created_to": null, "tags": []}}
```
`message` (alias `question`) is required (1–4000 chars). `conversation_id` is optional (omit → new conversation; unknown
id → 404). `filters` is optional (all AND-combined); `document_ids` at the top level is a shortcut.

Response:
```json
{"conversation_id": "…", "answer": "Invoices must be paid within thirty days of receipt. [1]", "status": "answered",
 "citations": [{"document_id": "…", "document_name": "finance_policy.docx", "page_number": 1, "page_label": null,
                "sheet_name": null, "cell_range": null, "section": "Invoices",
                "excerpt": "Invoices must be paid within thirty days of receipt, …", "chunk_id": "…"}],
 "suggestions": [],
 "trace": {"standalone_query": "…", "retrieved": [{"chunk_id": "…", "scores": {"vector": 0.6, "fts": 0.2, "fused": 0.03, "rerank": null}}],
           "decision_node": "finalize", "validation": {}}}
```
- `status: "answered"` — every citation was verified against the database (excerpt really is in the cited chunk; page,
  sheet, cell range, section come from the DB, never from the model). `[n]` markers in `answer` point to `citations[n-1]`.
- `status: "fallback"` — answer is exactly `I couldn't find this in the uploaded documents.`, `citations` is empty,
  `suggestions` may list the closest document names. `trace.decision_node` says where it stopped
  (`check_relevance` = nothing relevant retrieved, `validate_citations` = answer could not be verified).
- To open a citation: `GET /documents/{document_id}/file#page={page_number}`.
- 503 if the LLM/embedding provider is unavailable.

`GET /conversations?limit&offset` → `{items: Conversation[], total}` (messages empty in the list).
`GET /conversations/{id}` → `{id, title, created_at, messages: [{id, role, content, status, citations[], created_at}]}`; 404.

## curl
```bash
B=http://localhost:8000/api/v1
curl -F file=@policy.docx $B/documents
curl $B/documents/<id>                       # until status is ready
curl -X POST $B/chat -H 'content-type: application/json' -d '{"message":"When must invoices be paid?"}'
curl -X POST $B/chat -H 'content-type: application/json' -d '{"message":"And if it is late?","conversation_id":"<cid>"}'
curl $B/conversations/<cid>
```
