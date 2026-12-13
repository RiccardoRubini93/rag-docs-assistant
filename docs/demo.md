# Demo script

Setup: `cp .env.example .env` (fake providers), `docker compose --profile web up --build -d`, open http://localhost:3000.
Generate and upload the samples: `python eval/make_samples.py`, then drag all files from `eval/sample_docs/` into the Documents panel
and wait until every badge reads **Ready**. (Expected, fake mode: answers are extractive quotes of the best passage.)

## 1. Multi-document question
Ask: *What is the meal allowance for international trips and how soon must the expense claim be submitted after the trip?*
Expected: answer with **two citation chips**: `brightwater_travel_policy.pdf` p.4 (60 euros) and `brightwater_expense_policy.pdf` p.1 (30 days).
Note: with the fake LLM only the best passage is quoted in text; both documents appear in retrieval (eval: multi-doc fact presence ≈ 50 %, expected). A real LLM combines both.
More: *Who must approve a business trip and who must additionally approve expense claims above 2,000 euros?* (travel p.1, expense p.2).

## 2. Follow-up
Ask: *What is the meal allowance for domestic trips?* → 45 euros, travel policy p.4.
Then in the same conversation: *And what is it for international trips?* → 60 euros, travel policy p.4 (the pronoun is resolved through history).
Second chain: *When are approved expense claims paid?* → 25th (expense p.2); *Who must additionally approve them if they are above 2,000 euros?* → finance director.

## 3. Citation accuracy
Ask: *What is the hotel rate cap per night in London?* → 190 euros, chip `brightwater_travel_policy.pdf p.3`.
Click the chip: the source viewer opens the PDF at page 3 and the excerpt is on that page. Also try:
- Scanned PDF: *What does standard delivery cost per parcel?* → 4.90, `brightwater_price_list_scan.pdf` p.1 (OCR).
- XLSX: *What is the total 2026 budget of the IT department?* → 267000, sheet `Budget 2026`.
- DOCX table: *Which trainer is listed for week 3 in the table?* → Rosa Lindt, section "Training schedule".
Automated proof: `python eval/run_eval.py --mode fake` reports citation validity 100 %.

## 4. Unavailable answer
Ask: *Who painted the Mona Lisa?* (or *What is the capital of Australia?*)
Expected: "🔍 Not found in documents" state with the exact text `I couldn't find this in the uploaded documents.`, no citation chips.
Known fake-mode limitation: near-miss questions sharing vocabulary with the documents (*What is the hotel rate cap per night on the Moon?*) are answered by the fake LLM instead of falling back; a real LLM is needed to judge them.

## Automated checks
`python eval/run_eval.py --mode fake --base-url http://localhost:8000/api/v1` and `cd e2e && npm test`.
