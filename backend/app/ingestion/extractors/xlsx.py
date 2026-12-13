"""XLSX extraction: one 'page' per sheet. Chunks are row ranges with the header row repeated and a
cell_range like A1:F20 (source_type=table, no char offsets since the header repeats).
page.text holds the sheet as tab-separated rows (for display/search)."""
from pathlib import Path

import openpyxl
from openpyxl.utils import get_column_letter

from ..types import ExtractedDocument, ExtractedPage, TableChunk
from .common import md_table

ROWS_PER_CHUNK = 20
MAX_CHARS_PER_CHUNK = 3000


def extract_xlsx(path: str | Path) -> ExtractedDocument:
    wb = openpyxl.load_workbook(str(path), read_only=False, data_only=True)
    p = wb.properties
    meta = {k: v for k, v in {
        "title": p.title, "author": p.creator,
        "created": p.created.isoformat() if p.created else None,
        "modified": p.modified.isoformat() if p.modified else None}.items() if v}
    out = ExtractedDocument(pages=[], metadata=meta)
    for n, ws in enumerate(wb.worksheets, start=1):
        rows = [(r, [c for c in row]) for r, row in
                enumerate(ws.iter_rows(min_row=ws.min_row, values_only=True), start=ws.min_row)]
        rows = [(r, v) for r, v in rows if any(c not in (None, "") for c in v)]
        min_col = ws.min_column
        page = ExtractedPage(page_number=n, sheet_name=ws.title, text="\n".join(
            "\t".join("" if c is None else str(c) for c in v) for _, v in rows))
        if rows:
            hdr_row, hdr = rows[0]
            ncols = max(len(v) for _, v in rows)
            last_col = get_column_letter(min_col + ncols - 1)
            body = rows[1:] or []
            i = 0
            first = True
            while True:
                batch, size = [], 0
                while i < len(body) and len(batch) < ROWS_PER_CHUNK and (not batch or size < MAX_CHARS_PER_CHUNK):
                    batch.append(body[i])
                    size += sum(len(str(c)) for c in body[i][1] if c is not None)
                    i += 1
                # First chunk's range starts at the header row; later chunks cover only their data rows
                # (the header row is repeated in the text but not part of the range).
                lo = hdr_row if first or not batch else batch[0][0]
                hi = batch[-1][0] if batch else hdr_row
                page.tables.append(TableChunk(
                    text=md_table([hdr] + [v for _, v in batch]),
                    cell_range=f"{get_column_letter(min_col)}{lo}:{last_col}{hi}"))
                first = False
                if i >= len(body):
                    break
        out.pages.append(page)
    wb.close()
    return out
