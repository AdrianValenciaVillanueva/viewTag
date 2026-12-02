# Tests for API routes
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    """TestClient with mocked infrastructure (no model loading)."""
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
            c.app.state.search = AsyncMock()
            yield c


def test_health_check(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "message" in r.json()


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "http_requests_total" in r.text
    assert "viewtag_frames_extracted_total" in r.text


def test_process_video_success(client):
    client.app.state.process.execute.return_value = {
        "video_name": "test",
        "frames_processed": 3,
        "embeddings_saved": 3,
    }
    r = client.post("/process-video", json={"video_path": "video.mp4"})
    assert r.status_code == 200
    assert r.json()["video_name"] == "test"
    client.app.state.process.execute.assert_called_once()


def test_process_video_not_found(client):
    client.app.state.process.execute.side_effect = FileNotFoundError("Video not found")
    r = client.post("/process-video", json={"video_path": "nope.mp4"})
    assert r.status_code == 404
    assert "Video not found" in r.json()["detail"]


def test_process_video_value_error(client):
    client.app.state.process.execute.side_effect = ValueError("bad input")
    r = client.post("/process-video", json={"video_path": "x.mp4"})
    assert r.status_code == 400


def test_process_video_invalid_body(client):
    r = client.post("/process-video", json={"video_path": ""})
    assert r.status_code == 422


def test_process_video_missing_field(client):
    r = client.post("/process-video", json={})
    assert r.status_code == 422


def test_search_success(client):
    from domain.interfaces.repository import SearchPage

    page = SearchPage(results=[], total=0, limit=5, offset=0)
    client.app.state.search.execute.return_value = page
    r = client.get("/search?q=test")
    assert r.status_code == 200
    assert r.json()["total"] == 0
    assert r.json()["has_more"] is False


def test_search_empty_query(client):
    r = client.get("/search?q=")
    assert r.status_code == 422


def test_search_with_video_name_filter(client):
    from domain.interfaces.repository import SearchPage

    page = SearchPage(results=[], total=0, limit=5, offset=0)
    client.app.state.search.execute.return_value = page
    r = client.get("/search?q=test&video_name=my_video")
    assert r.status_code == 200
    client.app.state.search.execute.assert_called_once()


def test_search_invalid_limit(client):
    r = client.get("/search?q=test&limit=0")
    assert r.status_code == 422

    r = client.get("/search?q=test&limit=51")
    assert r.status_code == 422


def test_search_negative_offset(client):
    r = client.get("/search?q=test&offset=-1")
    assert r.status_code == 422
