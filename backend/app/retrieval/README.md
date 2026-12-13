# Retrieval

```python
from app.retrieval import retrieve, RetrievalFilters, is_relevant
results = retrieve("When must invoices be paid?", RetrievalFilters(file_types=["docx"], tags=["policy"]), k=8)
if is_relevant(results): ...   # for the graph's check_relevance node
```
`retrieve(query, filters=None, k=8, *, session=None) -> list[RetrievedChunk]` (opens its own session unless given one).

Pipeline: embed query (configured EmbeddingProvider) -> pgvector cosine top-N (`vector_score` = 1 - distance) and
FTS top-N (`fts_score` = `ts_rank_cd`) -> Reciprocal Rank Fusion (`1/(RRF_K+rank)`, K=60) -> reranker on the top
`RERANK_TOP` -> top k. Fields not applicable are `None` (e.g. `fts_score` for a chunk only found by vector search).

## Filters (`RetrievalFilters`, AND-combined, applied in SQL on both searches)
`document_ids`, `file_types` (pdf/docx/xlsx), `created_from` (>=) / `created_to` (<) on `documents.created_at`,
`tags` (document must have ALL; read from `documents.metadata->'tags'`, a JSON array of strings — ingestion does not
write tags yet, whoever adds tagging must use this key). Only `ready` / `ready_with_warnings` documents are searched.

## FTS
`websearch_to_tsquery(FTS_LANGUAGE, ...)`. FTS_LANGUAGE defaults to `english` and **must match** the generated
`chunks.tsv` column (migration 0002). Plain questions are OR-joined word by word (websearch ANDs terms, which almost
never matches a full question); queries with quotes, `-` or `or` are passed through as typed.

## Rerankers (`RERANKER` env: none | cross_encoder | llm)
- `none` passthrough (`rerank_score=None`). 
- `cross_encoder`: `BAAI/bge-reranker-base` via sentence-transformers, lazy-loaded; install `pip install '.[rerank]'` (torch).
- `llm`: one LLMProvider call scoring passages 0-10 (normalised to [0,1]); unparseable reply -> fused order kept.
  The fake LLM does not follow this prompt, so with `LLM_PROVIDER=fake` it is effectively passthrough.

## Relevance
`is_relevant(results)`: with a reranker -> best rerank_score >= `RELEVANCE_MIN_RERANK_SCORE` (0.30); otherwise any chunk
with vector cosine >= `RELEVANCE_MIN_VECTOR_SCORE` (0.30) or `fts_score >= RELEVANCE_MIN_FTS_SCORE` (0.01).
Env-tunable (`config.py`); thresholds are model-dependent, re-tune when switching embedding models.

## Tests
`pytest tests/unit/retrieval` — RRF/reranker/relevance unit tests need no DB; `test_retrieve_db.py` ingests docx/xlsx
fixtures (fake embeddings) into the compose Postgres and is skipped if it is unreachable.
