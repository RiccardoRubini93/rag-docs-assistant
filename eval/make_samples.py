#!/usr/bin/env python3
"""Generate the synthetic, non-confidential evaluation documents into eval/sample_docs/.

    python eval/make_samples.py [--out eval/sample_docs]

Needs: reportlab, pymupdf (fitz), python-docx, openpyxl  (all are in backend/pyproject.toml deps).
Everything is fictional ("Brightwater Logistics"). Output is deterministic enough for reproducible evals.

Page layout rule: every PDF page = ONE topic, and its key fact is in the first sentence after the heading. This keeps
the (extractive) fake LLM useful: it quotes the first ~300 characters of the best chunk.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf as fitz
from docx import Document as Docx
from openpyxl import Workbook
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

TRAVEL = [
    ("1. Purpose and approval of business trips",
     "Domestic business trips must be approved by the line manager at least 5 working days before departure.",
     "This travel policy applies to every employee of Brightwater Logistics who travels for work. Trips abroad need "
     "the additional written approval of the department director. Approval requests are filed in the Skyline portal "
     "and must state the destination, the purpose of the visit and the expected total cost."),
    ("2. Booking flights and trains",
     "Flights must be booked through the Skyline portal and economy class is mandatory for flights shorter than "
     "6 hours.",
     "Business class is allowed only for flights longer than 6 hours and only with director approval. Rail travel is "
     "preferred for distances below 400 kilometres. Tickets are non-transferable and changes should be made at least "
     "one day before travel."),
    ("3. Hotels and accommodation",
     "The hotel rate cap is 140 euros per night in standard cities and 190 euros per night in Zurich, London and "
     "New York.",
     "Breakfast is included in the cap when it is part of the room rate. Rooms are booked through the same portal as "
     "flights. Longer stays of more than 14 nights should use a serviced apartment arranged by the facilities team."),
    ("4. Daily allowance and mileage",
     "The meal allowance is 45 euros per day for domestic trips and 60 euros per day for international trips.",
     "Employees who use a private car for business are paid 0.30 euros per kilometre. Parking and tolls are "
     "reimbursed against receipts. Meals provided by the host or by a conference are deducted from the allowance."),
    ("5. Emergencies while travelling",
     "In an emergency call the 24-hour travel hotline within 2 hours and inform your line manager.",
     "The hotline arranges medical help, replacement tickets and, if necessary, a return flight. All travellers are "
     "covered by the corporate travel insurance policy for the duration of an approved trip."),
]

EXPENSES = [
    ("1. Submitting an expense claim",
     "Expense claims must be submitted in the Expensio tool within 30 days after the end of the trip.",
     "A receipt is mandatory for every single item above 25 euros. Photos of receipts are accepted if all amounts "
     "are readable. Claims submitted late are paid only with the written consent of the finance department."),
    ("2. Approval and payment",
     "Line managers approve expense claims within 5 working days and approved claims are paid on the 25th of the "
     "month.",
     "Claims above 2,000 euros additionally require the approval of the finance director. Payment is made together "
     "with the monthly payroll run to the bank account stored in the personnel file."),
    ("3. Items that are not reimbursable",
     "Alcohol, traffic fines and personal entertainment are not reimbursable.",
     "Cash advances of up to 500 euros can be requested 10 working days before the trip. Unused advances must be "
     "returned within 14 days after the trip. Corporate credit cards are issued only to employees travelling more "
     "than 20 days per year."),
]

PRICE_PAGES = [
    ("Brightwater Service Price List 2026", ["Service", "Unit", "Price (EUR)"],
     [["Standard delivery", "per parcel", "4.90"], ["Express delivery", "per parcel", "9.50"],
      ["Pallet transport", "per pallet", "38.00"], ["Cold storage", "per pallet day", "2.75"],
      ["Customs clearance", "per declaration", "55.00"]]),
    ("Brightwater Surcharges 2026", ["Surcharge", "Applies to", "Amount"],
     [["Fuel surcharge", "all transports", "6 percent"], ["Weekend delivery", "per parcel", "3.00 EUR"],
      ["Oversize parcel", "above 40 kg", "12.00 EUR"], ["Failed delivery", "per attempt", "5.50 EUR"]]),
]

HANDBOOK = {
    "title": "Brightwater Employee Onboarding Handbook",
    "sections": [
        ("Probation period", "The probation period lasts 6 months. A review meeting takes place after 3 months."),
        ("Working hours", "Core working hours are 10:00 to 15:00. Outside the core hours employees may arrange "
                          "their time flexibly with their team."),
        ("Welcome", "New colleagues receive their laptop and access badge on the first working day. The first week "
                    "is reserved for introductions."),
        ("Remote work", "Remote work is possible up to 2 days per week after the probation period."),
    ],
    "table_heading": "Training schedule",
    "table": [["Week", "Topic", "Trainer"], ["1", "Security awareness", "Dana Kovac"],
              ["2", "Customer systems", "Ilya Marsh"], ["3", "Warehouse safety", "Rosa Lindt"],
              ["4", "Travel and expenses", "Tomas Berg"]],
}

BUDGET = [["Department", "Q1", "Q2", "Q3", "Q4", "Total"],
          ["Operations", 120000, 125000, 130000, 135000, 510000],
          ["Sales", 80000, 82000, 85000, 90000, 337000],
          ["IT", 60000, 65000, 70000, 72000, 267000],
          ["HR", 30000, 30000, 32000, 33000, 125000]]
HEADCOUNT = [["Department", "Headcount", "Open positions"], ["Operations", 48, 3], ["Sales", 21, 5],
             ["IT", 14, 2], ["HR", 6, 0]]


def make_text_pdf(path: Path, title: str, pages: list[tuple[str, str, str]]) -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, (heading, key, rest) in enumerate(pages):
        if i:
            story.append(PageBreak())
        story += [Paragraph(heading, styles["Heading1"]), Spacer(1, 8), Paragraph(key + " " + rest, styles["BodyText"])]
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Brightwater (synthetic)", invariant=1).build(story)


def make_scanned_pdf(path: Path) -> None:
    """Render table pages to bitmaps and wrap them in a PDF that has NO text layer (a 'scan')."""
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas
    tmp = path.with_suffix(".src.pdf")
    c = canvas.Canvas(str(tmp), pagesize=A4, invariant=1)
    w, h = A4
    for title, header, rows in PRICE_PAGES:
        c.setFont("Helvetica-Bold", 22)
        c.drawString(60, h - 90, title)
        col_x = [60, 260, 400]
        y = h - 150
        c.setLineWidth(1.2)
        for r, row in enumerate([header] + rows):
            c.setFont("Helvetica-Bold" if r == 0 else "Helvetica", 18)
            for x, cell in zip(col_x, row):
                c.drawString(x + 8, y - 22, cell)
            c.line(55, y, 520, y)
            y -= 38
        c.line(55, y, 520, y)
        for x in col_x + [520]:
            c.line(x - 5 if x != 520 else x, h - 150, x - 5 if x != 520 else x, y)
        c.setFillColor(colors.black)
        c.showPage()
    c.save()
    src = fitz.open(tmp)
    out = fitz.open()
    for page in src:
        pix = page.get_pixmap(dpi=300, colorspace=fitz.csGRAY)
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=pix.tobytes("png"))
    out.save(path, garbage=4, deflate=True)
    tmp.unlink()


def make_docx(path: Path) -> None:
    d = Docx()
    d.core_properties.author = "Brightwater (synthetic)"
    d.add_heading(HANDBOOK["title"], level=0)
    for head, text in HANDBOOK["sections"]:
        d.add_heading(head, level=1)
        d.add_paragraph(text)
    d.add_heading(HANDBOOK["table_heading"], level=1)
    t = d.add_table(rows=len(HANDBOOK["table"]), cols=3)
    t.style = "Table Grid"
    for r, row in enumerate(HANDBOOK["table"]):
        for c, val in enumerate(row):
            t.cell(r, c).text = val
    d.save(path)


def make_xlsx(path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Budget 2026"
    for row in BUDGET:
        ws.append(row)
    ws2 = wb.create_sheet("Headcount")
    for row in HEADCOUNT:
        ws2.append(row)
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "sample_docs"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    make_text_pdf(out / "brightwater_travel_policy.pdf", "Travel policy", TRAVEL)
    make_text_pdf(out / "brightwater_expense_policy.pdf", "Expense policy", EXPENSES)
    make_scanned_pdf(out / "brightwater_price_list_scan.pdf")
    make_docx(out / "brightwater_onboarding_handbook.docx")
    make_xlsx(out / "brightwater_budget_2026.xlsx")
    for p in sorted(out.iterdir()):
        print(f"{p.name}  {p.stat().st_size} bytes")


if __name__ == "__main__":
    main()
