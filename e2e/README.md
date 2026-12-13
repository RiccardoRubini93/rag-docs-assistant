# e2e – Playwright smoke test

Prereqs: stack with the web profile (`LLM_PROVIDER=fake`, `EMBEDDING_PROVIDER=fake`) and Node 18+.
```bash
cp .env.example .env && docker compose --profile web up --build -d   # UI http://localhost:3000
cd e2e && npm ci && npx playwright install chromium && npm test
```
`E2E_BASE_URL` overrides the UI URL. The test uploads `eval/sample_docs/brightwater_travel_policy.pdf` (run `python eval/make_samples.py` first if missing).
