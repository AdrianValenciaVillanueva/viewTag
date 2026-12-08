import asyncio
import io
import time
from typing import Any, cast

import torch
from PIL import Image
from transformers import SiglipModel
from transformers.models.auto.processing_auto import AutoProcessor

from config.settings import settings
from domain.interfaces.cache import EmbeddingCacheInterface
from domain.interfaces.embedder import VectorEmbedderInterface
from observability.metrics import CACHE_LOOKUPS, EMBEDDING_DURATION, EMBEDDINGS_COMPUTED


def _move_to_device(inputs: Any, device: str) -> Any:
    """Mueve los tensores del processor al device sin depender de BatchEncoding.to()."""
    to_fn = getattr(inputs, "to", None)
    if callable(to_fn):
        try:
            return to_fn(device)
        except Exception:
            pass
    if isinstance(inputs, dict):
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
    data = getattr(inputs, "data", None)
    if isinstance(data, dict):
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in data.items()}
    return inputs


def _output_to_tensor(output: Any, attrs: list[str]) -> torch.Tensor:
    """Extrae el Tensor de la salida del modelo sin evaluar índices por defecto."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in attrs:
        value = getattr(output, attr, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, (list, tuple)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Salida inesperada del modelo: {type(output)}")


class SigLIPEmbedder(VectorEmbedderInterface):
    """
    Estrategia para crear vectores con SigLIP mediante Hugging Face.
    Configuración centralizada vía settings; parámetros opcionales para tests.
    """

    def __init__(
        self,
        model_name: str | None = None,
        image_batch_size: int | None = None,
        text_max_length: int | None = None,
        model_path: str | None = None,
        cache: EmbeddingCacheInterface | None = None,
    ):
        self.model_name = model_name or settings.siglip_model_name
        self.image_batch_size = image_batch_size or settings.image_batch_size
        self.text_max_length = text_max_length or settings.text_max_length
        # Usar model_path pasado por parámetro, o el de settings si no está vacío
        self.model_path = model_path or (
            settings.siglip_model_path if settings.siglip_model_path else None
        )
        self.cache = cache

        # Usar GPU si está disponible
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Cargar processor y modelo preentrenado
        load_processor = cast(Any, AutoProcessor.from_pretrained)
        load_model = cast(Any, SiglipModel.from_pretrained)
        if self.model_path:
            self.processor = load_processor(self.model_path, local_files_only=True)
            self.model = load_model(self.model_path, local_files_only=True).to(self.device).eval()
        else:
            self.processor = load_processor(self.model_name)
            self.model = load_model(self.model_name).to(self.device).eval()

    async def embed_image(self, images: list[Image.Image]) -> list[list[float]]:
        """Convierte una lista de imágenes en una lista de vectores embedding normalizados."""
        if not images:
            return []

        # Serializar cada PIL Image a bytes para usar como clave de cache
        image_bytes_list: list[bytes] = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=95)
            image_bytes_list.append(buf.getvalue())

        all_vectors: list[list[float] | None] = [None] * len(images)
        to_compute: list[int] = []

        # 1. Consultar cache (batch con mget para reducir round trips a Redis)
        if self.cache is not None:
            cached_vectors = await self.cache.get_many(image_bytes_list, self.model_name)

            hits = sum(1 for vector in cached_vectors if vector is not None)
            CACHE_LOOKUPS.labels(result="hit").inc(hits)
            CACHE_LOOKUPS.labels(result="miss").inc(len(cached_vectors) - hits)

            for i, cached in enumerate(cached_vectors):
                if cached is not None:
                    all_vectors[i] = cached
                else:
                    to_compute.append(i)
        else:
            to_compute = list(range(len(images)))

        # 2. Calcular solo los que faltan
        if to_compute:
            chunk_images = [images[i] for i in to_compute]
            computed = await self._compute_embeddings(chunk_images)
            for idx, vec in zip(to_compute, computed, strict=True):
                all_vectors[idx] = vec
                if self.cache is not None:
                    await self.cache.set(image_bytes_list[idx], self.model_name, vec)

        return [v for v in all_vectors if v is not None]

    async def _compute_embeddings(self, images: list[Image.Image]) -> list[list[float]]:
        """Calcula embeddings en lotes."""

        def _process_batch(chunk: list[Image.Image]) -> list[list[float]]:
            inputs = _move_to_device(self.processor(images=chunk, return_tensors="pt"), self.device)
            image_features = _output_to_tensor(
                self.model.get_image_features(**inputs), ["pooler_output", "image_embeds"]
            )
            norms = image_features.norm(dim=1, keepdim=True).clamp(min=1e-12)
            image_features = image_features / norms
            return cast(list[list[float]], image_features.cpu().tolist())

        all_vectors: list[list[float]] = []
        started_at = time.perf_counter()

        with torch.inference_mode():
            for i in range(0, len(images), self.image_batch_size):
                chunk = images[i : i + self.image_batch_size]
                vectors = await asyncio.to_thread(_process_batch, chunk)
                all_vectors.extend(vectors)

        EMBEDDING_DURATION.labels(modality="image").observe(time.perf_counter() - started_at)
        EMBEDDINGS_COMPUTED.labels(modality="image").inc(len(all_vectors))
        return all_vectors

    async def embed_text(self, text: str) -> list[float]:
        """Convierte el texto de búsqueda en un vector en el mismo espacio vectorial."""
        if not text:
            raise ValueError("text no puede estar vacío")

        def _process_text() -> list[float]:
            inputs = _move_to_device(
                self.processor(
                    text=[text],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.text_max_length,
                ),
                self.device,
            )
            text_features = _output_to_tensor(
                self.model.get_text_features(**inputs), ["pooler_output", "text_embeds"]
            )
            norms = text_features.norm(dim=1, keepdim=True).clamp(min=1e-12)
            text_features = text_features / norms
            return cast(list[float], text_features.squeeze(0).cpu().tolist())

        started_at = time.perf_counter()
        result = await asyncio.to_thread(_process_text)

        EMBEDDING_DURATION.labels(modality="text").observe(time.perf_counter() - started_at)
        EMBEDDINGS_COMPUTED.labels(modality="text").inc()
        return result
