"""Shared fixtures for the graph / citation / API tests (need Postgres + pgvector; skipped when unreachable)."""
import io

import pytest
from sqlalchemy import text

from app.core.config import get_settings
from app.db import get_engine

POLICY = ["Invoices must be paid within thirty days of receipt, otherwise a late fee of two percent applies.",
          "Refunds are processed by the accounting department within ten business days."]
HR = ["Employees accrue twenty vacation days per year. Unused vacation days expire on March 31.",
      "Remote work requires written approval from the department manager."]


def _docx_bytes(title, paras) -> bytes:
    import docx
    d = docx.Document()
    d.add_heading(title, 1)
    for p in paras:
        d.add_paragraph(p)
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def _pdf_bytes(pages: list[list[str]]) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=A4)
    for lines in pages:
        y = 780
        for ln in lines:
            c.drawString(72, y, ln)
            y -= 24
        c.showPage()
    c.save()
    return b.getvalue()


@pytest.fixture(scope="session")
def db():
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:
        pytest.skip("Postgres not reachable")
    from alembic.config import Config

    from alembic import command
    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(scope="session")
def client(db, tmp_path_factory):
    from fastapi.testclient import TestClient

    from app.main import app
    get_settings().UPLOAD_DIR = str(tmp_path_factory.mktemp("uploads"))
    return TestClient(app)


@pytest.fixture(scope="session")
def corpus(client):
    """Uploads docx + pdf + xlsx through the API, runs the worker, returns {name: document_id}."""
    from app.ingestion import worker
    from tests.fixtures.builders import make_xlsx
    import tempfile, pathlib
    xl = make_xlsx(pathlib.Path(tempfile.mkdtemp()) / "sales.xlsx").read_bytes()
    files = {
        "finance_policy.docx": _docx_bytes("Invoices", POLICY),
        "hr_handbook.docx": _docx_bytes("Vacation", HR),
        "warehouse.pdf": _pdf_bytes([["Page one covers receiving of goods at the loading dock."],
                                     ["Forklift operators must wear a yellow safety helmet at all times."]]),
        "sales.xlsx": xl,
    }
    ids = {}
    for name, data in files.items():
        r = client.post("/api/v1/documents", files={"file": (name, data)})
        assert r.status_code == 202, r.text
        ids[name] = r.json()["id"]
    while worker.run_once():
        pass
    for name, i in ids.items():
        assert client.get(f"/api/v1/documents/{i}").json()["status"] in ("ready", "ready_with_warnings"), name
    yield ids
    for i in ids.values():
        client.delete(f"/api/v1/documents/{i}")
