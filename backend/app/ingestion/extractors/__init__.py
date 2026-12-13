from pathlib import Path

from ..types import ExtractedDocument

SUPPORTED = {"pdf", "docx", "xlsx"}


def extract(path: str | Path, file_type: str) -> ExtractedDocument:
    if file_type == "pdf":
        from .pdf import extract_pdf as fn
    elif file_type == "docx":
        from .docx import extract_docx as fn
    elif file_type == "xlsx":
        from .xlsx import extract_xlsx as fn
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    return fn(path)
