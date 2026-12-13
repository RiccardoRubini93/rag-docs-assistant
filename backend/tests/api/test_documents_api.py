import uuid

from app.core.config import get_settings

API = "/api/v1"


def test_upload_rejects_bad_type_and_content(client, db):
    r = client.post(f"{API}/documents", files={"file": ("notes.txt", b"hello")})
    assert r.status_code == 415
    r = client.post(f"{API}/documents", files={"file": ("fake.pdf", b"not a pdf")})
    assert r.status_code == 415
    assert client.post(f"{API}/documents").status_code == 422


def test_upload_size_limit(client, db, monkeypatch):
    monkeypatch.setattr(get_settings(), "MAX_UPLOAD_MB", 1)
    r = client.post(f"{API}/documents", files={"file": ("big.pdf", b"%PDF" + b"0" * (1024 * 1024 + 10))})
    assert r.status_code == 413


def test_list_get_pages_reprocess_delete(client, corpus):
    did = corpus["finance_policy.docx"]
    d = client.get(f"{API}/documents/{did}").json()
    assert d["name"] == "finance_policy.docx" and d["status"] in ("ready", "ready_with_warnings")
    assert isinstance(d["warnings"], list)
    items = client.get(f"{API}/documents").json()
    assert items["total"] >= 4 and any(i["id"] == did for i in items["items"])
    p = client.get(f"{API}/documents/{did}/pages/1")
    assert p.status_code == 200 and "thirty days" in p.json()["text"]
    assert client.get(f"{API}/documents/{did}/pages/99").status_code == 404
    assert client.get(f"{API}/documents/{did}/pages/0").status_code == 404
    unknown = uuid.uuid4()
    for path in (f"{unknown}", f"{unknown}/file", f"{unknown}/pages/1"):
        assert client.get(f"{API}/documents/{path}").status_code == 404
    assert client.delete(f"{API}/documents/{unknown}").status_code == 404
    assert client.post(f"{API}/documents/{unknown}/reprocess").status_code == 404


def test_reprocess_and_delete_lifecycle(client, corpus):
    from app.ingestion import worker
    from tests.conftest import _docx_bytes
    r = client.post(f"{API}/documents", files={"file": ("tmp.docx", _docx_bytes("T", ["Temporary zeppelin text."]))})
    did = r.json()["id"]
    assert r.json()["status"] == "queued"
    while worker.run_once():
        pass
    assert client.get(f"{API}/documents/{did}").json()["status"].startswith("ready")
    r = client.post(f"{API}/documents/{did}/reprocess")
    assert r.status_code == 202 and r.json()["status"] == "queued"
    while worker.run_once():
        pass
    assert client.get(f"{API}/documents/{did}").json()["status"].startswith("ready")
    assert client.delete(f"{API}/documents/{did}").status_code == 204
    assert client.get(f"{API}/documents/{did}").status_code == 404


def test_openapi_documented(client, db):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    assert "/api/v1/chat" in paths and "/api/v1/documents/{document_id}/pages/{n}" in paths
    assert paths["/api/v1/chat"]["post"]["description"]
    assert spec["components"]["schemas"]["ChatRequest"]["examples"]
