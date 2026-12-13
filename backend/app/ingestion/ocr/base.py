"""OCR provider interface. A provider turns ONE page image into positioned words with confidences.

Everything else (pre-processing, table detection, paragraph/page assembly, quality flags) is provider-independent,
so a cloud OCR could be plugged in later by implementing `OCRProvider` and registering it in `get_ocr_provider`.
Only `tesseract` (offline) is implemented.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class OCRWord:
    text: str
    conf: float  # 0-100
    left: int  # pixel box in the image passed to recognize()
    top: int
    right: int
    bottom: int
    block: int = 0  # layout grouping ids (block > paragraph > line), used to rebuild paragraphs
    par: int = 0
    line: int = 0


class OCRProvider(ABC):
    name: str

    @abstractmethod
    def recognize(self, image: np.ndarray, langs: str, single_block: bool = False) -> list[OCRWord]:
        """OCR a grayscale uint8 image. `single_block=True` hints that the image is one text block (a table cell
        crop) instead of a full page. `langs` is a '+'-joined language list (e.g. 'eng+deu').
        Must return only non-empty words, with confidence 0-100."""
