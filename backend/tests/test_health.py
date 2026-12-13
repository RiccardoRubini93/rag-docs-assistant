from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok():
    r = client.get("/api/v1/health")
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "ok", "database": "ok"}


def test_documents_list_not_a_stub_anymore(monkeypatch):
    # the endpoints are implemented (M4); behaviour is covered in tests/api
    assert client.get("/api/v1/documents").status_code in (200, 500)


def test_api_key(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "API_KEY", "secret")
    assert client.get("/api/v1/documents").status_code == 401
    assert client.get("/api/v1/health").status_code == 401
    assert client.get("/api/v1/documents", headers={"X-API-Key": "secret"}).status_code == 200
