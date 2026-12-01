# Concrete implementation for data persistence using Qdrant
import asyncio
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config.settings import settings

# modelo e interfaz
from domain.interfaces.repository import SearchPage, VectorRepositoryInterface
from domain.models import SearchResult


class QdrantVectorRepository(VectorRepositoryInterface):
    """Implementación Qdrant local con configuración centralizada."""

    def __init__(
        self,
        storage_path: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ):
        # Usar settings como valores por defecto; permite override en tests
        self.storage_path = storage_path or settings.qdrant_storage_path
        self.collection = collection_name or settings.qdrant_collection_name
        self.vector_size = vector_size or settings.qdrant_vector_size
        self.upsert_batch_size = settings.upsert_batch_size
        self.url = url or settings.qdrant_url
        self.api_key = api_key or settings.qdrant_api_key

        # Inicializar la base de datos local
        if self.url:
            self.client = QdrantClient(url=self.url, api_key=self.api_key or None)
        else:
            self.client = QdrantClient(path=self.storage_path)

        self._ensure_collection(self.vector_size)

    # Asegurar que la colección exista
    def _ensure_collection(self, vector_size: int) -> None:
        """Crea la colección local si aún no existe."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        # crear indice de payload para video_name
        try:
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="video_name",
                field_schema="keyword",  # type: ignore[arg-type]
            )
        except Exception:
            pass

    # Guardar vectores en la base de datos
    async def save_vectors(
        self,
        video_name: str,
        frame_ids: list[str],
        timestamps: list[float],
        vectors: list[list[float]],
    ) -> None:
        if not (len(frame_ids) == len(timestamps) == len(vectors)):
            raise ValueError(
                f"Longitudes no coinciden: "
                f"frame_ids={len(frame_ids)}, "
                f"timestamps={len(timestamps)}, "
                f"vectors={len(vectors)}"
            )
        if not vectors:
            return

        points = []

        for f_id, ts, vec in zip(frame_ids, timestamps, vectors, strict=True):
            # Genera un ID único para cada punto
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{video_name}_{f_id}"))

            # Crea el payload con los datos del fotograma
            payload = {"frame_id": f_id, "video_name": video_name, "timestamp_seconds": ts}
            # Agrega el punto a la lista de puntos
            points.append(PointStruct(id=point_id, vector=vec, payload=payload))

        for i in range(0, len(points), self.upsert_batch_size):
            await asyncio.to_thread(
                self.client.upsert,
                collection_name=self.collection,
                points=points[i : i + self.upsert_batch_size],
                wait=True,
            )

    # Buscar vectores similares con paginación y filtro opcional
    async def search_similar(
        self,
        query_vector: list[float],
        limit: int = 5,
        offset: int = 0,
        video_name: str | None = None,
    ) -> SearchPage:
        if not query_vector:
            raise ValueError("query_vector no puede estar vacío")
        if limit < 1:
            raise ValueError("limit debe ser >= 1")
        if offset < 0:
            raise ValueError("offset debe ser >= 0")

        # Construir filtro opcional por video_name
        query_filter = None
        if video_name:
            query_filter = Filter(
                must=[FieldCondition(key="video_name", match=MatchValue(value=video_name))]
            )

        # Obtener total de coincidencias (para paginación)
        # Usamos count con el mismo filtro
        count_result = await asyncio.to_thread(
            self.client.count,
            collection_name=self.collection,
            count_filter=query_filter,
            exact=True,
        )

        total = count_result.count

        # Buscar con paginación
        # Qdrant usa offset + limit
        def _query() -> Any:
            return self.client.query_points(
                collection_name=self.collection,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                offset=offset,
            ).points

        results = await asyncio.to_thread(_query)
        search_results: list[SearchResult] = []
        for res in results:
            payload = res.payload or {}
            search_results.append(
                SearchResult(
                    frame_id=payload.get("frame_id", ""),
                    video_name=payload.get("video_name", ""),
                    timestamp_seconds=payload.get("timestamp_seconds", 0.0),
                    score=float(res.score) if res.score is not None else 0.0,
                )
            )

        return SearchPage(results=search_results, total=total, limit=limit, offset=offset)

    async def delete_by_video(self, video_name: str) -> None:
        if not video_name:
            raise ValueError("video_name no puede estar vacío")
        await asyncio.to_thread(
            self.client.delete,
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="video_name", match=MatchValue(value=video_name))]
            ),
            wait=True,
        )
