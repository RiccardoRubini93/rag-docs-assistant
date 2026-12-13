from ..types import ExtractedPage


def clean_rows(rows: list[list]) -> list[list[str]]:
    """Normalize cells to single-line strings, drop empty rows, pad to a rectangle (first row = header)."""
    rows = [["" if c is None else str(c).replace("\n", " ").replace("|", "\\|").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    w = max((len(r) for r in rows), default=0)
    return [r + [""] * (w - len(r)) for r in rows]


def md_table(rows: list[list]) -> str:
    """Render rows (first row = header) as a Markdown table."""
    rows = clean_rows(rows)
    if not rows:
        return ""
    w = len(rows[0])
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# --- Scanned-page detection (M2) ----------------------------------------------------------------
MIN_TEXT_CHARS = 20  # a page with fewer extractable characters has no usable text layer
IMAGE_DOMINANCE = 0.85  # one image covering >= this fraction of the page = a scan (even with a text layer)


def is_scanned(page: ExtractedPage, image_coverage: float = 0.0) -> bool:
    """Per-page decision: scanned when the PyMuPDF text is below MIN_TEXT_CHARS, or the page is dominated by a
    single image (largest image covers >= IMAGE_DOMINANCE of the page area)."""
    return len(page.text.strip()) < MIN_TEXT_CHARS or image_coverage >= IMAGE_DOMINANCE
