FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# --- System libraries -------------------------------------------------------
# OCR (M2): Tesseract + one language pack per code in OCR_LANGS (build arg, '+' or ',' separated, default eng; must
# match the OCR_LANGS runtime setting), and the runtime libraries OpenCV (pulled in by img2table) needs.
ARG OCR_LANGS=eng
RUN apt-get update \
    && langs="$(echo "$OCR_LANGS" | tr '+,' '  ')" \
    && pkgs="$(for l in $langs; do echo tesseract-ocr-$l; done)" \
    && apt-get install -y --no-install-recommends tesseract-ocr $pkgs libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/*
# -----------------------------------------------------------------------------

COPY pyproject.toml ./
# Install dependencies first (cached layer); package code is mounted/copied below.
RUN mkdir -p app && touch app/__init__.py \
    && pip install --no-cache-dir -e ".[dev]"

COPY . .
RUN mkdir -p /data/uploads
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
