# Application service for processing video
import os
import time

from domain.interfaces.embedder import VectorEmbedderInterface
from domain.interfaces.extractor import FrameExtractorInterface
from domain.interfaces.repository import VectorRepositoryInterface
from observability.metrics import (
    EXTRACTION_DURATION,
    FRAMES_EXTRACTED,
    FRAMES_INDEXED,
    VIDEO_PROCESSING_DURATION,
    VIDEOS_PROCESSED,
)


class ProcessVideoService:
    def __init__(
        self,
        extractor: FrameExtractorInterface,
        embedder: VectorEmbedderInterface,
        repository: VectorRepositoryInterface,
    ):
        self.extractor = extractor
        self.embedder = embedder
        self.repository = repository

    async def execute(self, video_source: str, video_name: str | None = None) -> dict[str, object]:
        # Logic to extract, embed, and save video data
        if not video_source or not video_source.strip():
            raise ValueError("video_source cannot be empty")

        # Clave estable para Qdrant (uuid5): el basename evita duplicar
        # puntos al reprocesar el mismo video desde otro CWD.
        resolved_name = video_name or os.path.splitext(os.path.basename(video_source))[0]
        if not resolved_name or not resolved_name.strip():
            raise ValueError("video_name no puede estar vacío")
        started_at = time.perf_counter()
        status = "error"
        try:
            extraction_started_at = time.perf_counter()
            frames = await self.extractor.extract(video_source)
            EXTRACTION_DURATION.observe(time.perf_counter() - extraction_started_at)
            FRAMES_EXTRACTED.inc(len(frames))

            if not frames:
                status = "success"
                return {"video_name": resolved_name, "frames_processed": 0, "embeddings_saved": 0}
            images = [f.image for f in frames]
            embeddings = await self.embedder.embed_image(images)

            await self.repository.delete_by_video(
                resolved_name
            )  # Eliminar vectores previos del mismo video
            await self.repository.save_vectors(
                video_name=resolved_name,
                frame_ids=[f.frame_id for f in frames],
                timestamps=[f.timestamp_seconds for f in frames],
                vectors=embeddings,
            )
            FRAMES_INDEXED.inc(len(embeddings))
            status = "success"
            return {
                "video_name": resolved_name,
                "frames_processed": len(frames),
                "embeddings_saved": len(embeddings),
            }
        finally:
            VIDEO_PROCESSING_DURATION.observe(time.perf_counter() - started_at)
            VIDEOS_PROCESSED.labels(status=status).inc()
