# Tests for rate limiting and API keys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.rate_limit import limiter
from config.settings import settings


@pytest.fixture(autouse=True)
def reset_limiter():
    limiter.reset()
    yield


@pytest.fixture
def client():
    with (
        patch("api.main.SigLIPEmbedder") as mock_embedder,
        patch("api.main.QdrantVectorRepository") as mock_repo,
        patch("api.main.DecordFrameExtractor") as mock_extractor,
    ):
        mock_embedder.return_value = MagicMock()
        mock_repo.return_value = MagicMock()
        mock_extractor.return_value = MagicMock()
        with TestClient(app) as c:
            c.app.state.process = AsyncMock()
            c.app.state.process.execute.return_value = {
                "video_name": "test",
                "frames_processed": 1,
                "embeddings_saved": 1,
            }
            c.app.state.search = AsyncMock()
            yield c


def test_rate_limit_429_on_process_video(client):
    # /process-video tiene límite de 10/min
    for _ in range(10):
        client.post("/process-video", json={"video_path": "video.mp4"})

    r = client.post("/process-video", json={"video_path": "video.mp4"})
    assert r.status_code == 429
    body = r.json()
    assert body["error"] == "rate_limit_exceeded"
    assert "retry_after" in body
    assert "Retry-After" in r.headers


def test_api_key_invalid_returns_401(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "valid-key")
    r = client.get("/search?q=test", headers={"X-API-Key": "wrong-key"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid API key"


def test_api_key_valid_passes(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "valid-key")
    from domain.interfaces.repository import SearchPage

    client.app.state.search.execute.return_value = SearchPage(
        results=[], total=0, limit=5, offset=0
    )
    r = client.get("/search?q=test", headers={"X-API-Key": "valid-key"})
    assert r.status_code != 401


def test_no_api_key_anonymous_allowed(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "valid-key")
    from domain.interfaces.repository import SearchPage

    client.app.state.search.execute.return_value = SearchPage(
        results=[], total=0, limit=5, offset=0
    )
    r = client.get("/search?q=test")
    # Anónimo permitido (no 401)
    assert r.status_code != 401


def test_no_validation_when_api_keys_empty(client, monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "")
    r = client.get("/search?q=test", headers={"X-API-Key": "any-key"})
    # Sin validación, no devuelve 401 por key inválida
    assert r.status_code != 401
