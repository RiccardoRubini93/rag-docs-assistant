"""Deterministic fake providers (default; no network, no credentials).

Prompt convention understood by FakeLLM (RAG pipeline must produce it):

    <any instructions>
    Sources:
    [1] (document: a.pdf, page: 3) text of source one ...
    [2] (document: b.docx) text of source two ...
    Question: <user question>
"""
import hashlib
import json
import math
import re
from typing import Any

from .base import EmbeddingProvider, LLMProvider, Message

_WORD = re.compile(r"\w+", re.UNICODE)
_PRONOUNS = {"it", "its", "that", "this", "they", "them", "their", "those", "these", "he", "she", "there"}
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "what", "how", "for", "on", "it", "does", "do"}


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dim: int = 384):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:8], "big")
            vec[h % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


_SRC_START = re.compile(r"^\[S?(\d+)\]\s*(.*)$")
_META = re.compile(r"^\((.*?)\)\s*(.*)$", re.S)
_PAGE = re.compile(r"page:\s*(\d+)")


def parse_sources(prompt: str) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in prompt.splitlines():
        if line.startswith("Question:"):
            break
        m = _SRC_START.match(line)
        if m:
            cur = {"id": int(m.group(1)), "text": m.group(2), "page": None}
            sources.append(cur)
        elif cur is not None:
            cur["text"] += " " + line.strip()
    for s in sources:
        mm = _META.match(s["text"])
        if mm:
            pm = _PAGE.search(mm.group(1))
            s["page"] = int(pm.group(1)) if pm else None
            s["text"] = mm.group(2).strip()
    return sources


def _question(prompt: str) -> str:
    idx = prompt.rfind("Question:")
    return prompt[idx + 9 :].strip() if idx >= 0 else prompt


class FakeLLMProvider(LLMProvider):
    def __init__(self, mode: str = "normal"):
        self.mode = mode

    def complete(self, messages: list[Message], json_schema: dict[str, Any] | None = None) -> str:
        prompt = "\n".join(m["content"] for m in messages if m["role"] != "assistant")
        props = (json_schema or {}).get("properties", {})
        if "standalone_query" in props:
            return self._rewrite(prompt)
        if "answer_sentences" in props:
            return self._rag_answer(prompt)
        if self.mode == "adversarial":
            return json.dumps(
                {
                    "status": "answered",
                    "answer": "The answer is 42 according to the handbook [99].",
                    "citations": [{"source_id": 99, "page_number": 777, "quote": "The answer is definitely 42."}],
                }
            )
        q = set(tokenize(_question(prompt)))
        best, best_score = None, 0
        for s in parse_sources(prompt):
            score = len(q & set(tokenize(s["text"])))
            if score > best_score:
                best, best_score = s, score
        if best is None:
            return json.dumps({"status": "fallback", "answer": "I could not find this in the provided documents.", "citations": []})
        quote = best["text"][:300]
        return json.dumps(
            {
                "status": "answered",
                "answer": f"{quote} [{best['id']}]",
                "citations": [{"source_id": best["id"], "page_number": best["page"], "quote": quote}],
            }
        )

    # --- RAG graph prompts (schemas RAG_ANSWER_SCHEMA / REWRITE_SCHEMA) -------------------------------------------
    def _rewrite(self, prompt: str) -> str:
        """Prompt: 'Conversation history:\\nuser: ...\\nassistant: ...\\nFollow-up Question: ...'.
        Deterministic rule: a short or pronoun-bearing question gets the previous user question appended."""
        q = _question(prompt).strip()
        prev = [ln[5:].strip() for ln in prompt.split("Follow-up Question:")[0].splitlines() if ln.startswith("user:")]
        words = _WORD.findall(q.lower())
        needs_ctx = len(words) < 6 or any(w in _PRONOUNS for w in words)
        if prev and needs_ctx:
            return json.dumps({"standalone_query": f"{q.rstrip('?. ')} (regarding: {prev[-1].rstrip('?. ')})"})
        return json.dumps({"standalone_query": q})

    def _rag_answer(self, prompt: str) -> str:
        if self.mode == "adversarial":
            # Everything here is made up: an id not in the context, a real-looking id with an invented quote,
            # and an invented page number inside the text.
            return json.dumps(
                {
                    "answerable": True,
                    "answer_sentences": [
                        {"text": "The answer is 42 according to the handbook, page 777.", "source_ids": ["S99"]},
                        {"text": "The refund period is exactly 400 years.", "source_ids": ["S1"]},
                        {"text": "Nothing here is backed by a source.", "source_ids": []},
                    ],
                    "quotes": [
                        {"source_id": "S99", "quote": "The answer is definitely 42."},
                        {"source_id": "S1", "quote": "Zebras negotiate the lunar tariff annually."},
                    ],
                }
            )
        q = set(tokenize(_question(prompt)))
        best, best_score = None, 0
        for s in parse_sources(prompt):
            score = len(q & set(tokenize(s["text"])))
            if score > best_score:
                best, best_score = s, score
        if best is None:
            return json.dumps({"answerable": False, "answer_sentences": [], "quotes": []})
        quote = best["text"][:300]
        sid = f"S{best['id']}"
        return json.dumps(
            {
                "answerable": True,
                "answer_sentences": [{"text": quote, "source_ids": [sid]}],
                "quotes": [{"source_id": sid, "quote": quote}],
            }
        )
