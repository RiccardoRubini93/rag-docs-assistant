"""Generate small test documents on the fly (reportlab, python-docx, openpyxl)."""
from pathlib import Path

LOREM = ("The quick brown fox jumps over the lazy dog while the sun sets slowly behind distant mountains. " * 3)


def make_pdf(path: Path, pages: int = 3, with_table: bool = True, blank_page: int | None = None) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib import colors

    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("Fixture PDF")
    c.setAuthor("Test Author")
    for n in range(1, pages + 1):
        if n != blank_page:
            c.setFont("Helvetica", 12)
            c.drawString(72, 780, f"Page marker alpha{n} heading")
            y = 750
            for i in range(3):
                c.drawString(72, y, f"Paragraph {i} on page {n}: unique-token-p{n}")
                y -= 40
            if with_table and n == 2:
                t = Table([["Item", "Qty", "Price"], ["Apple", "3", "1.50"], ["Pear", "5", "2.00"]])
                t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
                t.wrapOn(c, 400, 200)
                t.drawOn(c, 72, 500)
        c.showPage()
    c.save()
    return path


def make_docx(path: Path) -> Path:
    import docx

    d = docx.Document()
    d.core_properties.title = "Fixture DOCX"
    d.core_properties.author = "Test Author"
    d.add_heading("Introduction", 1)
    d.add_paragraph("Intro paragraph one.")
    d.add_heading("Scope", 2)
    d.add_paragraph("Scope paragraph about widgets.")
    d.add_heading("Results", 1)
    d.add_paragraph("Results paragraph about gadgets.")
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Name", "Value"), ("alpha", "1"), ("beta", "2")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.save(str(path))
    return path


def make_xlsx(path: Path, rows: int = 45) -> Path:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Q1", "Q2", "Q3", "Q4", "Total"])
    for i in range(rows):
        ws.append([f"R{i}", i, i + 1, i + 2, i + 3, 4 * i + 6])
    ws2 = wb.create_sheet("Notes")
    ws2.append(["Key", "Text"])
    ws2.append(["a", "second sheet row"])
    wb.properties.creator = "Test Author"
    wb.save(str(path))
    return path


# --- scanned fixtures (M2) -------------------------------------------------------------------------------------
SCAN_TABLE = [["Item", "Qty", "Price"], ["Apple", "3", "1.50"], ["Pear", "5", "2.00"], ["Cherry", "12", "7.25"]]


def make_scan_source_pdf(path: Path, marker: str = "scanned", with_table: bool = True) -> Path:
    """One A4 page, 12-14pt Helvetica text + a bordered table (digital, to be rasterized)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Table, TableStyle

    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 780, f"Quarterly inventory report {marker}")
    c.setFont("Helvetica", 12)
    y = 745
    for line in ("Invoice number INV-2024-0042 was issued to Contoso Limited.",
                 "Delivery is expected within fourteen working days."):
        c.drawString(72, y, line)
        y -= 20
    if with_table:
        t = Table(SCAN_TABLE, colWidths=[140, 80, 100], rowHeights=26)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 12),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
        w, h = t.wrapOn(c, 400, 300)
        t.drawOn(c, 72, 600 - h)
    c.drawString(72, 400, "Thank you for your business.")
    c.showPage()
    c.save()
    return path


def rasterize_to_image_pdf(src: Path, dst: Path, dpi: int = 200, rotate_deg: float = 0.0, noise: bool = False) -> Path:
    """Render every page of `src` to an image and build an image-only PDF (no text layer) = a 'scan'."""
    import cv2
    import numpy as np
    import pymupdf

    out = pymupdf.open()
    for pg in pymupdf.open(str(src)):
        pm = pg.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w).copy()
        if rotate_deg:
            m = cv2.getRotationMatrix2D((pm.w / 2, pm.h / 2), rotate_deg, 1.0)
            img = cv2.warpAffine(img, m, (pm.w, pm.h), borderValue=255)
        if noise:
            rng = np.random.default_rng(0)
            img = np.clip(img.astype(np.int16) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
        ok, png = cv2.imencode(".png", img)
        page = out.new_page(width=pg.rect.width, height=pg.rect.height)
        page.insert_image(page.rect, stream=png.tobytes())
    out.save(str(dst))
    return dst


def make_scanned_pdf(path: Path, **kw) -> Path:
    src = make_scan_source_pdf(path.with_suffix(".src.pdf"))
    return rasterize_to_image_pdf(src, path, **kw)


def make_mixed_pdf(path: Path) -> Path:
    """Page 1 digital (text layer), page 2 scanned (image only, with a table), page 3 digital."""
    import pymupdf

    d = path.parent
    digital = make_pdf(d / "mixed-digital.pdf", pages=3, with_table=False)
    scan = make_scanned_pdf(d / "mixed-scan.pdf")
    out = pymupdf.open()
    out.insert_pdf(pymupdf.open(str(digital)), from_page=0, to_page=0)
    out.insert_pdf(pymupdf.open(str(scan)))
    out.insert_pdf(pymupdf.open(str(digital)), from_page=2, to_page=2)
    out.save(str(path))
    return path
