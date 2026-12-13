# RAG Docs Assistant

Question answering over uploaded documents (FastAPI + PostgreSQL/pgvector + LangGraph). Runs fully offline by default using deterministic `fake` LLM/embedding providers.

## Prerequisites
Docker with Compose v2. (Optional for local dev: Python 3.12.)

## Run
```bash
cp .env.example .env
docker compose up --build            # db + api + worker
docker compose --profile web up --build   # also the frontend (once frontend/ exists)
```
- API: http://localhost:8000/api/v1/health
- OpenAPI docs: http://localhost:8000/docs
- Frontend (profile `web`): http://localhost:3000

The `api` container runs `alembic upgrade head` on start.

## Real providers
Defaults are the offline `fake` providers. Set these in `.env` (never commit it) to use real ones:

| Setting | Values / notes |
|---|---|
| `LLM_PROVIDER` | `fake` (default), `openai`, `anthropic`, `ollama`; `LLM_MODEL` is required for the real ones |
| `EMBEDDING_PROVIDER` | `fake` (default), `openai`, `ollama`; `EMBEDDING_MODEL` required, `EMBEDDING_DIM` must equal the vector size (and the DB column) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | key required; base URL defaults to `https://api.openai.com/v1` (any OpenAI-compatible server) |
| `ANTHROPIC_API_KEY` | Messages API (`api.anthropic.com`) |
| `OLLAMA_BASE_URL` | e.g. `http://host.docker.internal:11434` from inside Docker |

Behaviour: timeouts 30 s connect / 120 s read; up to 3 retries with backoff on 429, 5xx and network errors; errors never contain keys.
Provider failures return HTTP 503 from the chat route. OpenAI: `temperature` / `response_format` / `dimensions` are dropped automatically
if the model rejects them; embeddings are sent in batches of 100 and a wrong vector size raises a clear error. Anthropic gets the JSON
schema in the system prompt. Changing the embedding model/dimension requires re-ingesting documents (and a matching vector column size).

## Tests
```bash
docker compose up -d db
docker compose run --rm api pytest
```
Tests need the compose `db` (health test). Fake-provider tests need nothing.

## Layout
- `backend/app/core` config + providers (`LLMProvider`, `EmbeddingProvider`, fake impls, factory)
- `backend/app/api` routes and Pydantic schemas (see `docs/api.md`)
- `backend/app/graph` LangGraph RAG workflow (Postgres checkpointer keyed by conversation id); `backend/app/citations` deterministic citation validator
- `backend/app/{db,ingestion,retrieval}` reserved for data-engineer
- `backend/alembic` migrations (baseline enables `vector`)

## RAG graph
`load_history → [rewrite_query] → retrieve → rerank → check_relevance → (fallback | prepare_context → generate_answer → validate_citations → (finalize | fallback))`.
The LLM only *proposes* citations; `app/citations/validator.py` re-checks every source id and quote against the DB and builds
all citation metadata from DB rows. Extra settings: `MAX_UPLOAD_MB`, `CHAT_HISTORY_MESSAGES`, `RETRIEVAL_K`, `CONTEXT_MAX_CHUNKS`,
`CONTEXT_TOKEN_BUDGET`, `QUOTE_FUZZY_THRESHOLD` (90), `QUOTE_REPLACE_THRESHOLD` (70). `FAKE_LLM_MODE=adversarial` makes the fake
LLM invent ids/quotes (they must all be rejected).

## Fake LLM prompt convention
(Legacy `ANSWER_JSON_SCHEMA` format below; the graph uses `RAG_ANSWER_SCHEMA` / `REWRITE_SCHEMA`, selected by the schema passed to `complete()`.)

Prompt must contain `[N] (document: x, page: P) text` source blocks and a final `Question: ...`. It returns JSON per `ANSWER_JSON_SCHEMA` (`status`, `answer`, `citations[{source_id,page_number,quote}]`). `FAKE_LLM_MODE=adversarial` invents sources/pages/quotes.

## Auth
Set `API_KEY` to require an `X-API-Key` header on `/api/v1/*`.

## License
MIT, see [LICENSE](LICENSE). All sample data is synthetic and the companies are fictitious.
