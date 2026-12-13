"""OCR for scanned PDF pages. See README.md in this folder."""
from .base import OCRProvider, OCRWord


def normalize_langs(langs: str) -> str:
    """'eng, deu' / 'eng deu' / 'eng+deu' -> 'eng+deu' (Tesseract syntax)."""
    parts = [p for p in langs.replace(",", "+").replace(" ", "+").split("+") if p]
    return "+".join(parts) or "eng"


def get_ocr_provider(name: str = "tesseract") -> OCRProvider:
    if name == "tesseract":
        from .tesseract import TesseractProvider
        return TesseractProvider()
    raise ValueError(f"Unknown OCR provider: {name!r} (available: tesseract)")


__all__ = ["OCRProvider", "OCRWord", "get_ocr_provider", "normalize_langs"]
