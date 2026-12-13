#!/usr/bin/env python3
"""End-to-end evaluation of the RAG docs assistant over its REST API.

    python eval/run_eval.py --mode fake --base-url http://localhost:8000/api/v1
    python eval/run_eval.py --mode real --base-url ... --api-key ...   # only with a key supplied by the client

Steps: generate samples (if missing) -> upload -> wait until ready -> ask every question in eval/questions.yaml ->
compute metrics -> write eval/reports/<timestamp>.md and .json. Exit code 1 if citation validity < 100 % (or the
documents did not become ready), so it can be used as a gate.

Metrics
  retrieval hit@5 / MRR   (tie-aware: chunks with equal fused score are ranked randomly by the backend, so the
                          expected value over the tie group is used; MRR can still move by ~0.01 between runs because
                          the backend breaks ties in the *component* rankings by random chunk UUIDs - see README) answerable questions; a retrieved chunk is relevant if it belongs to an expected document
                          and expected page / sheet. Needs chunk->page mapping: read from the Postgres `chunks` table
                          (--db-url, default postgresql://rag:rag@localhost:5432/rag). If the DB is unreachable the
                          report falls back to the *cited* chunks as the ranking (flagged "citations-proxy").
  page accuracy           share of answerable questions with >= 1 citation on an expected document AND expected
                          page/sheet.
  citation validity       every citation of every answered response: the cited source file is re-opened locally,
                          the cited page/sheet is re-extracted and the excerpt must be contained in it (normalised
                          text; OCR pages: token recall >= 85 %). Must be 100 %.
  fact presence           mean share of expected_facts found in the answer text (+ share of fully matched questions).
  fallback                unanswerable -> fallback rate; false fallbacks = answerable questions that got a fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
FALLBACK_TEXT = "I couldn't find this in the uploaded documents."
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


# --------------------------------------------------------------------------------------------- text helpers
def norm(text: str) -> str:
    """Lower-case, alphanumeric tokens joined by single spaces (padded so substring tests are word-aligned)."""
    return " " + _NON_ALNUM.sub(" ", (text or "").lower().replace("’", "'")).strip() + " "


def contains(haystack: str, needle: str, truncated: bool = False) -> bool:
    """Word-aligned containment on normalised text. truncated=True: the needle may end mid-word (the API cuts
    excerpts at a fixed length), so only the left edge must be word-aligned."""
    n = norm(needle)
    if n.strip() == "":
        return False
    return (n[:-1] if truncated else n) in norm(haystack)


# --------------------------------------------------------------------------------------------- page re-extraction
def ocr_page(page, dpi: int) -> str:
    """Independent OCR of an image-only PDF page: grayscale render, table grid lines removed, Tesseract --psm 6."""
    import cv2
    import numpy as np
    import pytesseract
    pix = page.get_pixmap(dpi=dpi, colorspace=__import__("pymupdf").csGRAY)
    g = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w)
    inv = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    lines = np.zeros_like(inv)
    for k in (cv2.getStructuringElement(cv2.MORPH_RECT, (80, 1)), cv2.getStructuringElement(cv2.MORPH_RECT, (1, 80))):
        lines |= cv2.morphologyEx(inv, cv2.MORPH_OPEN, k)
    clean = g.copy()
    clean[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 255
    return pytesseract.image_to_string(clean, config="--psm 6")


def extract_source(path: Path, ocr_dpi: int = 300) -> dict:
    """Return {key: text} where key = page number (int) for PDF/DOCX(=1) or sheet name (str) for XLSX; plus 'ocr' set."""
    ext = path.suffix.lower()
    pages: dict = {}
    ocr_pages: set = set()
    if ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(path)
        for i, page in enumerate(doc, 1):
            text = page.get_text()
            if len(text.strip()) < 20:  # image-only page -> OCR with the same engine as the backend
                try:
                    text = ocr_page(page, ocr_dpi)
                    ocr_pages.add(i)
                except Exception as e:  # noqa: BLE001  (e.g. no tesseract binary) -> API page text is used instead
                    text = ""
                    ocr_pages.add(i)
            pages[i] = text
    elif ext == ".docx":
        from docx import Document
        d = Document(path)
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.extend(c.text for c in row.cells)
        pages[1] = "\n".join(parts)
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path, data_only=True)
        for ws in wb.worksheets:
            pages[ws.title] = "\n".join("\t".join("" if v is None else str(v) for v in row)
                                        for row in ws.iter_rows(values_only=True))
    return {"pages": pages, "ocr": ocr_pages}


def token_recall(excerpt: str, page_text: str) -> float:
    """Share of the excerpt's tokens that also occur in the independently OCR'd page (0..1)."""
    ex = norm(excerpt).split()
    pg = set(norm(page_text).split())
    return sum(t in pg for t in ex) / len(ex) if ex else 0.0


# --------------------------------------------------------------------------------------------- API client
class Api:
    def __init__(self, base_url: str, api_key: str | None, timeout: float = 120):
        h = {"X-API-Key": api_key} if api_key else {}
        self.c = httpx.Client(base_url=base_url.rstrip("/"), headers=h, timeout=timeout)

    def upload(self, path: Path) -> dict:
        with path.open("rb") as f:
            r = self.c.post("/documents", files={"file": (path.name, f)})
        r.raise_for_status()
        return r.json()

    def doc(self, doc_id: str) -> dict:
        r = self.c.get(f"/documents/{doc_id}")
        r.raise_for_status()
        return r.json()

    def list_docs(self) -> list[dict]:
        r = self.c.get("/documents", params={"limit": 500})
        r.raise_for_status()
        return r.json()["items"]

    def delete(self, doc_id: str) -> None:
        self.c.delete(f"/documents/{doc_id}")

    def page(self, doc_id: str, n: int) -> str:
        r = self.c.get(f"/documents/{doc_id}/pages/{n}")
        r.raise_for_status()
        return r.json()["text"]

    def chat(self, message: str, conversation_id: str | None, document_ids: list[str]) -> dict:
        body = {"message": message, "conversation_id": conversation_id, "filters": {"document_ids": document_ids}}
        r = self.c.post("/chat", json=body)
        r.raise_for_status()
        return r.json()


def load_chunk_map(db_url: str | None, doc_ids: list[str]) -> dict | None:
    """chunk_id -> (document_id, page_number, sheet_name) straight from Postgres; None when unreachable."""
    if not db_url:
        return None
    try:
        import psycopg
        with psycopg.connect(db_url.replace("postgresql+psycopg", "postgresql"), connect_timeout=5) as conn:
            rows = conn.execute("select id::text, document_id::text, page_number, sheet_name from chunks "
                                "where document_id::text = any(%s)", (doc_ids,)).fetchall()
        return {r[0]: (r[1], r[2], r[3]) for r in rows}
    except Exception as e:  # noqa: BLE001
        print(f"  ! chunk map unavailable ({type(e).__name__}: {str(e)[:80]}); retrieval metrics use citations as proxy")
        return None


# --------------------------------------------------------------------------------------------- scoring
def is_relevant_loc(q: dict, name: str, page: int | None, sheet: str | None) -> bool:
    if name not in (q.get("expected_documents") or []):
        return False
    docs = q["expected_documents"]
    if q.get("expected_sheet"):
        return (sheet or "") == q["expected_sheet"]
    pages = q.get("expected_pages")
    if pages:
        if len(docs) > 1:  # multi_doc: pages are listed in the same order as documents
            return page == pages[docs.index(name)]
        return page in pages
    return True


def tie_aware(rel: list[bool], fused: list, k: int = 5) -> tuple[float, float]:
    """(hit@k, reciprocal rank) in expectation over random ordering of chunks with *equal fused score*.
    Ties are broken by random chunk UUIDs in the backend, so plain ranks would differ between runs; the expected value
    over the tie group removes part of that noise (not all: tie-breaks inside the vector/FTS rankings change the fused
    scores themselves)."""
    from math import comb
    groups, i = [], 0
    while i < len(rel):
        j = i
        while j + 1 < len(rel) and fused[j + 1] == fused[i]:
            j += 1
        groups.append((i, j - i + 1, sum(rel[i:j + 1])))
        i = j + 1
    rr, miss_prob = 0.0, 1.0   # P(no relevant chunk seen yet)
    hit = 0.0
    for start, g, kk in groups:
        if kk:
            for p in range(1, g - kk + 2):  # first relevant chunk sits at position p inside the group
                rr += miss_prob * (comb(g - p, kk - 1) / comb(g, kk)) / (start + p)
            slots = max(0, min(g, k - start))  # how many of the group's items fall inside the top k
            if slots:
                hit += miss_prob * (1 - comb(g - kk, slots) / comb(g, slots))
            miss_prob = 0.0
            break
    return hit, rr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["fake", "real"], default="fake",
                    help="label for the report; 'real' must only be used with a client-supplied key")
    ap.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://localhost:8000/api/v1"))
    ap.add_argument("--api-key", default=os.getenv("API_KEY") or None, help="X-API-Key if the API requires one")
    ap.add_argument("--db-url", default=os.getenv("EVAL_DB_URL", "postgresql://rag:rag@localhost:5432/rag"),
                    help="Postgres URL for the chunk->page map (retrieval metrics); '' to disable")
    ap.add_argument("--samples", default=str(HERE / "sample_docs"))
    ap.add_argument("--questions", default=str(HERE / "questions.yaml"))
    ap.add_argument("--reports", default=str(HERE / "reports"))
    ap.add_argument("--keep", action="store_true", help="do not delete the uploaded documents afterwards")
    ap.add_argument("--wait", type=int, default=300, help="seconds to wait for all documents to become ready")
    a = ap.parse_args()

    samples = Path(a.samples)
    if not samples.exists() or not any(samples.iterdir()):
        subprocess.run([sys.executable, str(HERE / "make_samples.py"), "--out", str(samples)], check=True)
    questions = yaml.safe_load(Path(a.questions).read_text())["questions"]
    api = Api(a.base_url, a.api_key)
    started = datetime.now()

    # --- health + clean slate for the sample names -------------------------------------------------------
    try:
        h = api.c.get("/health")
        h.raise_for_status()
    except Exception as e:  # noqa: BLE001
        print(f"API not reachable at {a.base_url}: {e}")
        return 2
    files = sorted(p for p in samples.iterdir() if p.suffix.lower() in (".pdf", ".docx", ".xlsx"))
    for d in api.list_docs():
        if d["name"] in {p.name for p in files}:
            api.delete(d["id"])

    # --- upload + wait -----------------------------------------------------------------------------------
    print(f"Uploading {len(files)} documents ...")
    docs = {p.name: api.upload(p) for p in files}
    deadline = time.time() + a.wait
    while time.time() < deadline:
        docs = {n: api.doc(d["id"]) for n, d in docs.items()}
        if all(d["status"] in ("ready", "ready_with_warnings", "failed") for d in docs.values()):
            break
        time.sleep(2)
    ingest_ok = all(d["status"] in ("ready", "ready_with_warnings") for d in docs.values())
    for n, d in docs.items():
        print(f"  {n}: {d['status']} pages={d['page_count']} warnings={d['warnings']} error={d['error']}")
    id_by_name = {n: d["id"] for n, d in docs.items()}
    name_by_id = {v: k for k, v in id_by_name.items()}
    doc_ids = list(id_by_name.values())
    chunk_map = load_chunk_map(a.db_url, doc_ids) if ingest_ok else None

    sources = {p.name: extract_source(p) for p in files}

    # --- ask ---------------------------------------------------------------------------------------------
    conv_of: dict[str, str] = {}
    results = []
    if ingest_ok:
        print(f"Asking {len(questions)} questions ({a.mode} mode) ...")
    for q in questions if ingest_ok else []:
        parent = q.get("follow_up_of")
        t0 = time.time()
        err = None
        try:
            resp = api.chat(q["question"], conv_of.get(parent) if parent else None, doc_ids)
            conv_of[q["id"]] = resp["conversation_id"]
        except Exception as e:  # noqa: BLE001
            resp, err = {"status": "error", "answer": "", "citations": [], "trace": {}}, f"{type(e).__name__}: {e}"
        r = {"id": q["id"], "type": q["type"], "question": q["question"], "follow_up_of": parent,
             "near_miss": bool(q.get("near_miss")), "latency_s": round(time.time() - t0, 2), "error": err,
             "status": resp["status"], "answer": resp["answer"], "standalone_query": resp.get("trace", {}).get("standalone_query"),
             "decision_node": resp.get("trace", {}).get("decision_node"), "citations": [], "retrieved": []}
        answerable = q["type"] != "unanswerable"

        # retrieval ranking -> [(doc name, page, sheet)]
        ranked, fused = [], []
        if chunk_map is not None:
            for item in resp.get("trace", {}).get("retrieved", []):
                m = chunk_map.get(item["chunk_id"])
                if m:
                    ranked.append((name_by_id.get(m[0]), m[1], m[2]))
                    fused.append(round((item["scores"].get("fused") or 0.0), 9))
            r["retrieval_source"] = "trace+db"
        else:
            ranked = [(c["document_name"], c["page_number"], c.get("sheet_name")) for c in resp["citations"]]
            fused = list(range(len(ranked)))  # no ties in the proxy
            r["retrieval_source"] = "citations-proxy"
        r["retrieved"] = [{"document": n, "page": p, "sheet": s} for n, p, s in ranked[:10]]
        if answerable:
            top5 = ranked[:5]
            rel = [is_relevant_loc(q, n, p, s) for n, p, s in ranked]
            r["hit5"], r["rr"] = tie_aware(rel, fused, 5)
            if len(q["expected_documents"]) > 1:
                r["multi_doc_coverage"] = all(any(is_relevant_loc(q, n, p, s) and n == d for n, p, s in top5)
                                              for d in q["expected_documents"])
            facts = q.get("expected_facts") or []
            found = [f for f in facts if contains(resp["answer"], f)]
            r["facts_found"], r["facts_expected"] = found, facts
            r["fact_presence"] = len(found) / len(facts) if facts else None
            r["has_cite_on_expected"] = any(is_relevant_loc(q, c["document_name"], c["page_number"], c.get("sheet_name"))
                                            for c in resp["citations"])
        # citation validity
        for c in resp["citations"]:
            name = c["document_name"]
            src = sources.get(name)
            page_key = c.get("sheet_name") if c.get("sheet_name") else c["page_number"]
            verdict = {"document": name, "page": c["page_number"], "sheet": c.get("sheet_name"), "valid": False,
                       "method": "local-file", "reason": ""}
            if src is None:
                verdict["reason"] = "cited document is not one of the uploaded samples"
            elif c["document_id"] != id_by_name.get(name):
                verdict["reason"] = "document_id does not match the uploaded document of that name"
            elif page_key not in src["pages"]:
                verdict["reason"] = f"page/sheet {page_key!r} does not exist in the source file"
            else:
                text = src["pages"][page_key]
                if contains(text, c["excerpt"].replace("…", " ").replace("...", " "), truncated=True):
                    verdict["valid"] = True
                elif isinstance(page_key, int) and page_key in src["ocr"]:
                    verdict["method"] = "local-ocr-token-recall"
                    if not text.strip():  # no local Tesseract: compare against the API's stored page text instead
                        text = api.page(c["document_id"], c["page_number"])
                        verdict["method"] = "api-page-text (local OCR unavailable)"
                    score = token_recall(c["excerpt"], text)
                    verdict["valid"], verdict["reason"] = score >= 0.85, f"ocr token recall={score:.2f}"
                else:
                    verdict["reason"] = "excerpt not found in re-extracted page"
            if not verdict["valid"]:
                verdict["excerpt"] = c["excerpt"][:200]
            r["citations"].append(verdict)
        results.append(r)
        print(f"  {q['id']} [{q['type']}] -> {r['status']}"
              + (f" cites={[(c['document'], c['page'] or c['sheet']) for c in r['citations']]}" if r["citations"] else ""))

    # --- aggregate ---------------------------------------------------------------------------------------
    ans = [r for r in results if r["type"] != "unanswerable"]
    unans = [r for r in results if r["type"] == "unanswerable"]
    cites = [c for r in results for c in r["citations"]]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    fp = [r["fact_presence"] for r in ans if r.get("fact_presence") is not None]
    multi = [r for r in ans if "multi_doc_coverage" in r]
    by_type = {}
    for t in sorted({r["type"] for r in ans}):
        rs = [r for r in ans if r["type"] == t]
        by_type[t] = {"n": len(rs), "hit5": mean([r["hit5"] for r in rs]), "mrr": mean([r["rr"] for r in rs]),
                      "page_accuracy": mean([r["has_cite_on_expected"] for r in rs]),
                      "fact_presence": mean([r["fact_presence"] for r in rs if r.get("fact_presence") is not None]),
                      "false_fallbacks": sum(r["status"] == "fallback" for r in rs)}
    metrics = {
        "questions_total": len(results), "answerable": len(ans), "unanswerable": len(unans),
        "retrieval_source": (results[0].get("retrieval_source") if results else None),
        "retrieval_hit_at_5": mean([r["hit5"] for r in ans]), "retrieval_mrr": mean([r["rr"] for r in ans]),
        "multi_doc_full_coverage_at_5": mean([r["multi_doc_coverage"] for r in multi]),
        "page_accuracy": mean([r["has_cite_on_expected"] for r in ans]),
        "citations_total": len(cites), "citations_valid": sum(c["valid"] for c in cites),
        "citation_validity": (sum(c["valid"] for c in cites) / len(cites)) if cites else None,
        "fact_presence_mean": mean(fp), "fact_presence_full": mean([x == 1.0 for x in fp]),
        "unanswerable_fallback_rate": mean([r["status"] == "fallback" for r in unans if not r["near_miss"]]),
        "near_miss_fallback_rate": mean([r["status"] == "fallback" for r in unans if r["near_miss"]]),
        "near_miss_answered": [r["id"] for r in unans if r["near_miss"] and r["status"] != "fallback"],
        "unanswerable_answered": [r["id"] for r in unans if r["status"] != "fallback"],
        "unanswerable_with_citations": [r["id"] for r in unans if r["citations"]],
        "false_fallbacks": sum(r["status"] == "fallback" for r in ans),
        "false_fallback_rate": mean([r["status"] == "fallback" for r in ans]),
        "errors": [r["id"] for r in results if r["error"]],
        "latency_mean_s": mean([r["latency_s"] for r in results]),
    }
    report = {"timestamp": started.isoformat(timespec="seconds"), "mode": a.mode, "base_url": a.base_url,
              "documents": {n: {"id": d["id"], "status": d["status"], "pages": d["page_count"],
                                "warnings": d["warnings"], "error": d["error"]} for n, d in docs.items()},
              "metrics": metrics, "by_type": by_type, "results": results}

    out = Path(a.reports)
    out.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (out / f"{stamp}.md").write_text(render_md(report))
    print("\n" + render_summary(report))
    print(f"\nReport: {out / (stamp + '.md')}")

    if not a.keep:
        for d in docs.values():
            api.delete(d["id"])
    cv = metrics["citation_validity"]
    return 0 if ingest_ok and cv is not None and cv == 1.0 and not metrics["errors"] else 1


# --------------------------------------------------------------------------------------------- rendering
def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_summary(rep: dict) -> str:
    m = rep["metrics"]
    rows = [
        ("Retrieval hit@5", pct(m["retrieval_hit_at_5"])), ("Retrieval MRR", f"{m['retrieval_mrr']:.3f}" if m["retrieval_mrr"] is not None else "n/a"),
        ("Multi-doc: all expected docs in top 5", pct(m["multi_doc_full_coverage_at_5"])),
        ("Page accuracy (cited expected page/sheet)", pct(m["page_accuracy"])),
        ("Citation validity", f"{pct(m['citation_validity'])} ({m['citations_valid']}/{m['citations_total']})"),
        ("Fact presence (mean / fully matched)", f"{pct(m['fact_presence_mean'])} / {pct(m['fact_presence_full'])}"),
        ("Unanswerable (off-topic) -> fallback", f"{pct(m['unanswerable_fallback_rate'])} (answered anyway: {[i for i in m['unanswerable_answered'] if i not in m['near_miss_answered']] or 'none'})"),
        ("Unanswerable (near miss) -> fallback", f"{pct(m['near_miss_fallback_rate'])} (answered anyway: {m['near_miss_answered'] or 'none'})"),
        ("False fallbacks (answerable)", f"{m['false_fallbacks']}/{m['answerable']} ({pct(m['false_fallback_rate'])})"),
    ]
    return "\n".join(f"{k:<46} {v}" for k, v in rows)


def render_md(rep: dict) -> str:
    m = rep["metrics"]
    L = [f"# RAG evaluation report", "", f"- Timestamp: {rep['timestamp']}", f"- Mode: **{rep['mode']}**",
         f"- API: `{rep['base_url']}`", f"- Questions: {m['questions_total']} ({m['answerable']} answerable, {m['unanswerable']} unanswerable)",
         f"- Retrieval ranking source: `{m['retrieval_source']}`", f"- Mean latency: {m['latency_mean_s']:.2f}s", "",
         "## Summary", "", "| Metric | Value |", "|---|---|"]
    for line in render_summary(rep).splitlines():
        k, v = re.split(r"\s{2,}", line.strip(), maxsplit=1)
        L.append(f"| {k} | {v} |")
    L += ["", "Citation validity = every citation's excerpt found in the re-extracted cited page of the original file "
          "(must be 100%). In fake mode the LLM is extractive (quotes the start of the best chunk), so *fact presence* "
          "and multi-document answers are expected to be lower than with a real LLM.", "", "## Documents", "",
          "| File | Status | Pages | Warnings |", "|---|---|---|---|"]
    for n, d in rep["documents"].items():
        L.append(f"| {n} | {d['status']} | {d['pages']} | {'; '.join(d['warnings']) or '-'} |")
    L += ["", "## By question type (answerable)", "", "| Type | N | hit@5 | MRR | Page acc. | Fact presence | False fallbacks |",
          "|---|---|---|---|---|---|---|"]
    for t, v in rep["by_type"].items():
        L.append(f"| {t} | {v['n']} | {pct(v['hit5'])} | {v['mrr']:.3f} | {pct(v['page_accuracy'])} | {pct(v['fact_presence'])} | {v['false_fallbacks']} |")
    L += ["", "## Per question", "", "| Id | Type | Status | hit@5 | RR | Cited expected page | Facts | Citations valid |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rep["results"]:
        cv = f"{sum(c['valid'] for c in r['citations'])}/{len(r['citations'])}" if r["citations"] else "-"
        if r["type"] == "unanswerable":
            L.append(f"| {r['id']} | unanswerable{' (near miss)' if r['near_miss'] else ''} | {r['status']} | - | - | - | - | {cv} |")
        else:
            facts = f"{len(r['facts_found'])}/{len(r['facts_expected'])}"
            L.append(f"| {r['id']} | {r['type']} | {r['status']} | {f"{r['hit5']:.2f}"} | {r['rr']:.2f} | "
                     f"{'yes' if r['has_cite_on_expected'] else 'no'} | {facts} | {cv} |")
    bad = [(r["id"], c) for r in rep["results"] for c in r["citations"] if not c["valid"]]
    L += ["", "## Invalid citations", ""]
    L += [f"- {i}: {c['document']} p{c['page'] or c['sheet']} - {c['reason']} - `{c.get('excerpt', '')}`" for i, c in bad] or ["None."]
    L += ["", "## Questions that need attention", ""]
    issues = []
    for r in rep["results"]:
        if r["type"] == "unanswerable" and r["status"] != "fallback":
            issues.append(f"- {r['id']} (unanswerable{', near miss' if r['near_miss'] else ''}) was answered: {r['answer'][:120]!r}")
        elif r["type"] != "unanswerable":
            if r["status"] == "fallback":
                issues.append(f"- {r['id']} false fallback (decision node `{r['decision_node']}`): {r['question']}")
            elif r.get("hit5", 1) < 1:
                issues.append(f"- {r['id']} no relevant chunk in top 5: {r['question']}")
            elif r.get("fact_presence") not in (None, 1.0):
                issues.append(f"- {r['id']} facts found {r['facts_found']} of {r['facts_expected']}")
    L += issues or ["None."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
