# Tests for business metrics
import pytest
from prometheus_client import REGISTRY

from application.process_video import ProcessVideoService
from application.search_video import SearchVideoService
from domain.interfaces.repository import SearchPage


def value(name: str, labels: dict[str, str] | None = None) -> float:
    """Read a sample from the global registry, defaulting to 0 if absent."""
    sample = REGISTRY.get_sample_value(name, labels)
    return sample if sample is not None else 0.0


@pytest.mark.asyncio
async def test_process_video_records_frames_and_success(
    mock_frame_extractor, mock_siglip_embedder, mock_qdrant_repo, sample_frames
):
    frames_before = value("viewtag_frames_extracted_total")
    indexed_before = value("viewtag_frames_indexed_total")
    success_before = value("viewtag_videos_processed_total", {"status": "success"})

    service = ProcessVideoService(mock_frame_extractor, mock_siglip_embedder, mock_qdrant_repo)
    await service.execute("/fake/video.mp4", "metrics_video")

    assert value("viewtag_frames_extracted_total") == frames_before + len(sample_frames)
    assert value("viewtag_frames_indexed_total") == indexed_before + len(sample_frames)
    assert value("viewtag_videos_processed_total", {"status": "success"}) == success_before + 1


@pytest.mark.asyncio
async def test_process_video_records_error(
    mock_frame_extractor, mock_siglip_embedder, mock_qdrant_repo
):
    error_before = value("viewtag_videos_processed_total", {"status": "error"})
    mock_frame_extractor.extract.side_effect = FileNotFoundError("missing.mp4")

    service = ProcessVideoService(mock_frame_extractor, mock_siglip_embedder, mock_qdrant_repo)

    with pytest.raises(FileNotFoundError):
        await service.execute("/fake/missing.mp4", "missing")

    assert value("viewtag_videos_processed_total", {"status": "error"}) == error_before + 1


@pytest.mark.asyncio
async def test_search_records_success(
    mock_siglip_embedder, mock_qdrant_repo, sample_search_results
):
    success_before = value("viewtag_searches_total", {"status": "success"})
    results_sum_before = value("viewtag_search_results_sum")

    page = SearchPage(results=sample_search_results, total=3, limit=5, offset=0)
    mock_qdrant_repo.search_similar.return_value = page

    service = SearchVideoService(mock_siglip_embedder, mock_qdrant_repo)
    await service.execute("query")

    assert value("viewtag_searches_total", {"status": "success"}) == success_before + 1
    assert value("viewtag_search_results_sum") == results_sum_before + len(sample_search_results)
