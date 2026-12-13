import numpy as np

from .base import OCRProvider, OCRWord


class TesseractProvider(OCRProvider):
    name = "tesseract"

    PAGE_PSM = 3  # fully automatic page segmentation
    BLOCK_PSM = 6  # assume a single uniform block of text (table cell)

    def recognize(self, image: np.ndarray, langs: str, single_block: bool = False) -> list[OCRWord]:
        import pytesseract

        psm = self.BLOCK_PSM if single_block else self.PAGE_PSM
        d = pytesseract.image_to_data(image, lang=langs, config=f"--psm {psm}",
                                      output_type=pytesseract.Output.DICT)
        words = []
        for i, t in enumerate(d["text"]):
            t = (t or "").strip()
            conf = float(d["conf"][i])
            if not t or conf < 0:  # conf -1 = layout rows without text
                continue
            words.append(OCRWord(t, conf, d["left"][i], d["top"][i], d["left"][i] + d["width"][i],
                                 d["top"][i] + d["height"][i], d["block_num"][i], d["par_num"][i], d["line_num"][i]))
        return words
