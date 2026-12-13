"""Cheap heuristics that point a reader at OCR output worth re-checking by eye."""
import re

# A number whose decimal separator is followed by punctuation/symbols instead of digits, e.g. "2./5" (read for "2.75").
_BROKEN_NUMBER = re.compile(r"\b\d+[.,][^\w\s|.,]+\d*")


def find_suspicious_numbers(text: str) -> list[str]:
    """Distinct suspicious tokens of `text`, in order of first appearance."""
    seen: list[str] = []
    for m in _BROKEN_NUMBER.finditer(text):
        if m.group() not in seen:
            seen.append(m.group())
    return seen
