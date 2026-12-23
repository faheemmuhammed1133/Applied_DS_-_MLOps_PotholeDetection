from fastapi.testclient import TestClient

from api import main


def test_health_endpoint_uses_configured_database(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "api.db")
    with TestClient(main.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_non_image_before_loading_models(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "api.db")
    with TestClient(main.app) as client:
        response = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert response.status_code == 415


def test_upload_rejects_corrupt_image_before_loading_models(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "api.db")
    with TestClient(main.app) as client:
        response = client.post("/predict", files={"file": ("broken.jpg", b"broken image", "image/jpeg")})
    assert response.status_code == 400
