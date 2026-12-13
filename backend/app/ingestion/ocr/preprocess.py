"""Rasterize (PyMuPDF, 300 DPI) + grayscale, deskew, denoise (OpenCV)."""
import cv2
import numpy as np
import pymupdf

MAX_SKEW_DEG = 15.0
MIN_SKEW_DEG = 0.1


def rasterize(page: pymupdf.Page, dpi: int = 300) -> np.ndarray:
    pm = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w).copy()


def estimate_skew(gray: np.ndarray) -> float:
    """Skew angle in degrees (positive = text rotated counter-clockwise), 0.0 when unsure."""
    scale = 1000 / max(gray.shape)  # estimate on a downscaled copy: faster, plenty accurate
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # merge characters into text lines so that line direction dominates the estimate
    bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    ys, xs = np.nonzero(bw)
    if len(xs) < 200:
        return 0.0
    angle = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[2]
    if angle > 45:  # OpenCV >= 4.5 reports (0, 90]
        angle -= 90
    elif angle < -45:
        angle += 90
    # minAreaRect angle is clockwise-positive in image coordinates -> negate for the correcting rotation
    return -angle if abs(angle) <= MAX_SKEW_DEG else 0.0


def deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    angle = estimate_skew(gray)
    if abs(angle) < MIN_SKEW_DEG:
        return gray, 0.0
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), angle


def preprocess(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns (cleaned image, skew angle corrected in degrees)."""
    img, angle = deskew(gray)
    return cv2.fastNlMeansDenoising(img, None, h=7, templateWindowSize=7, searchWindowSize=21), angle
