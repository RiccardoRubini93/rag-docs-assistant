"""Table detection with img2table (structure) + per-cell Tesseract OCR.

img2table finds bordered tables and their cell grid on the pre-processed page image (`ocr=None`: structure only).
Each cell is then cropped (inset to avoid the border lines, padded with white) and OCR'd through the OCRProvider
with single-block segmentation, which is far more reliable than reading a gridded table in a full-page pass. The
table area is blanked in the image used for the page-level pass so table text never leaks into the paragraphs.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .base import OCRProvider, OCRWord

CELL_INSET = 4  # px trimmed from each cell edge (grid lines)
CELL_PAD = 12  # px white border added around the crop


@dataclass
class OCRTable:
    bbox: tuple[int, int, int, int]  # pixels in the pre-processed page image
    rows: list[list[str]]  # header first, same shape as `cells`
    cells: list[list[tuple[int, int, int, int]]]
    words: list[OCRWord]  # cell words, coordinates already in page-image pixels
    confidence: float | None  # mean word confidence (0-100)


def detect_tables(gray: np.ndarray):
    from img2table.document import Image

    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return []
    return Image(src=buf.tobytes()).extract_tables(ocr=None, implicit_rows=False, borderless_tables=False)


def _ocr_cell(gray: np.ndarray, box, provider: OCRProvider, langs: str) -> tuple[str, list[OCRWord]]:
    x1, y1, x2, y2 = box
    crop = gray[y1 + CELL_INSET:y2 - CELL_INSET, x1 + CELL_INSET:x2 - CELL_INSET]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return "", []
    # a cell with (almost) no dark pixels is empty: skip OCR (and avoid hallucinated characters)
    if (crop < 128).mean() < 0.002:
        return "", []
    crop = cv2.copyMakeBorder(crop, CELL_PAD, CELL_PAD, CELL_PAD, CELL_PAD, cv2.BORDER_CONSTANT, value=255)
    words = provider.recognize(crop, langs, single_block=True)
    for w in words:  # back to page-image coordinates
        dx, dy = x1 + CELL_INSET - CELL_PAD, y1 + CELL_INSET - CELL_PAD
        w.left, w.right, w.top, w.bottom = w.left + dx, w.right + dx, w.top + dy, w.bottom + dy
    words.sort(key=lambda w: (w.block, w.par, w.line, w.left))
    lines: dict[tuple, list[str]] = {}
    for w in words:
        lines.setdefault((w.block, w.par, w.line), []).append(w.text)
    return " ".join(" ".join(v) for v in lines.values()), words


def build_tables(gray: np.ndarray, provider: OCRProvider, langs: str) -> list[OCRTable]:
    out: list[OCRTable] = []
    for t in detect_tables(gray):
        grid = [[(c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2) for c in cells] for cells in t.content.values()]
        if len(grid) < 2 or max(len(r) for r in grid) < 2:  # need header + data row and 2 columns
            continue
        rows, words = [], []
        for r in grid:
            row = []
            for cb in r:
                text, ws = _ocr_cell(gray, cb, provider, langs)
                row.append(text)
                words += ws
            rows.append(row)
        if not words:
            continue
        out.append(OCRTable((t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2), rows, grid, words,
                            sum(w.conf for w in words) / len(words)))
    return out


def blank_tables(gray: np.ndarray, tables: list[OCRTable]) -> np.ndarray:
    img = gray.copy()
    for t in tables:
        x1, y1, x2, y2 = t.bbox
        img[max(0, y1 - 2):y2 + 3, max(0, x1 - 2):x2 + 3] = 255
    return img
