# Frontend (React 18 + Vite + TS + TanStack Query)

Chat UI for the RAG docs assistant: documents panel (upload/drag-drop, status badges with auto-refresh, delete, reprocess), chat with fallback state, numbered citation chips + source viewer pane, conversation history, optional document filter.

## Run
- Dev with mocks (no backend): `VITE_USE_MOCKS=true npm run dev` → http://localhost:5173 (mock: questions containing "unknown"/"xyz"/"weather" trigger the fallback state)
- Dev against backend: `npm run dev` (proxies `/api` to `http://localhost:8000`, override with `VITE_PROXY_TARGET`)
- Tests: `npm test`; build: `npm run build`
- Docker: `docker compose --profile web up --build web` → http://localhost:3000 (nginx serves static files, proxies `/api` to `api:8000`). Mock build: `docker compose build --build-arg VITE_USE_MOCKS=true web`.

## Layout
- `src/api/types.ts` types mirroring `backend/app/api/schemas.py`; `client.ts` the single API module; `mock.ts` mock layer.
- `src/components/` Chat, Citations (chip, list, SourcePane), DocumentsPanel, Sidebar; `src/lib.ts` helpers.

## Notes
- Document filter sends top-level `document_ids` (as in `ChatRequest`), not `filters.document_ids`.
- If the backend sets `API_KEY`, the UI sends no `X-API-Key` (no secrets in the bundle); inject it in nginx if needed.
- PDF sources open in an iframe at `/api/v1/documents/{id}/file#page=N`; others show excerpt + lazily loaded page text.
