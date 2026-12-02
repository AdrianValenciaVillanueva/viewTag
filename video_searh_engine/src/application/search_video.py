# Application service for searching video
import time

from config.settings import settings
from domain.interfaces.embedder import VectorEmbedderInterface
from domain.interfaces.repository import SearchPage, VectorRepositoryInterface
from observability.metrics import SEARCH_DURATION, SEARCH_RESULTS, SEARCHES


class SearchVideoService:
    def __init__(self, embedder: VectorEmbedderInterface, repository: VectorRepositoryInterface):
        self.embedder = embedder
        self.repository = repository

    async def execute(
        self, query: str, limit: int = 5, offset: int = 0, video_name: str | None = None
    ) -> SearchPage:
        if not query or not query.strip():
            raise ValueError("query cannot be empty")

        if limit < settings.search_min_limit or limit > settings.search_max_limit:
            raise ValueError(
                f"limit debe estar entre {settings.search_min_limit} y {settings.search_max_limit}"
            )

        if offset < 0:
            raise ValueError("offset debe ser >= 0")

        started_at = time.perf_counter()
        status = "error"

        try:
            # Convert the query text into a vector representation
            query_vector = await self.embedder.embed_text(query.strip())

            # Search for similar videos based on the query vector
            page = await self.repository.search_similar(
                query_vector=query_vector, limit=limit, offset=offset, video_name=video_name
            )

            SEARCH_RESULTS.observe(len(page.results))
            status = "success"
            return page
        finally:
            SEARCH_DURATION.observe(time.perf_counter() - started_at)
            SEARCHES.labels(status=status).inc()
