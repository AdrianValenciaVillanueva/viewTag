from typing import cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from api.rate_limit import limiter, validate_api_key
from application.process_video import ProcessVideoService
from application.search_video import SearchVideoService
from config.settings import settings


# Models
class ProcessRequest(BaseModel):
    video_path: str = Field(min_length=1, examples=["videos/demo.mp4"])
    video_name: str | None = Field(
        default=None, examples=["demo"], description="Nombre opcional para el video procesado"
    )


class ProcessResponse(BaseModel):
    video_name: str = Field(examples=["demo"])
    frames_processed: int = Field(examples=[120])
    embeddings_saved: int = Field(examples=[120])


class BatchProcessItem(BaseModel):
    video_path: str = Field(examples=["videos/demo.mp4"])
    status: str = Field(examples=["ok"])  # "ok" | "error"
    result: ProcessResponse | None = Field(
        default=None,
        examples=[{"video_name": "demo", "frames_processed": 120, "embeddings_saved": 120}],
    )
    error: str | None = None


class BatchProcessRequest(BaseModel):
    videos: list[ProcessRequest] = Field(
        min_length=1,
        max_length=settings.max_batch_size,
        description="Lista de videos a procesar",
        examples=[
            [
                {"video_path": "videos/demo1.mp4", "video_name": "demo1"},
                {"video_path": "videos/demo2.mp4", "video_name": "demo2"},
            ]
        ],
    )


class BatchProcessResponse(BaseModel):
    results: list[BatchProcessItem] = Field(
        description="Resultados del procesamiento de cada video",
        examples=[
            [
                {
                    "video_path": "videos/demo1.mp4",
                    "status": "ok",
                    "result": {
                        "video_name": "demo1",
                        "frames_processed": 120,
                        "embeddings_saved": 120,
                    },
                    "error": None,
                },
                {
                    "video_path": "videos/demo2.mp4",
                    "status": "error",
                    "result": None,
                    "error": "File not found",
                },
            ]
        ],
    )
    total: int = Field(description="Número total de videos procesados", examples=[2])
    succeeded: int = Field(description="Número de videos procesados exitosamente", examples=[1])
    failed: int = Field(
        description="Número de videos que fallaron en el procesamiento", examples=[1]
    )


class SearchHit(BaseModel):
    frame_id: str = Field(examples=["frame_0001"])
    video_name: str = Field(examples=["demo"])
    timestamp_seconds: float = Field(examples=[1.5])
    score: float = Field(examples=[0.8])


class SearchPageResponse(BaseModel):
    """Paginated search response with metadata."""

    results: list[SearchHit] = Field(
        description="Lista de resultados de búsqueda",
        examples=[
            [
                {
                    "frame_id": "frame_0001",
                    "video_name": "demo",
                    "timestamp_seconds": 1.5,
                    "score": 0.8,
                },
                {
                    "frame_id": "frame_0002",
                    "video_name": "demo",
                    "timestamp_seconds": 3.0,
                    "score": 0.75,
                },
            ]
        ],
    )
    total: int = Field(description="Número total de resultados encontrados", examples=[100])
    limit: int = Field(examples=[10])
    offset: int = Field(examples=[0])
    has_more: bool = Field(examples=[True])


router = APIRouter()


@router.get("/health", tags=["Health"])
@limiter.limit("100/minute")
def health_check(request: Request) -> dict[str, str]:
    return {"status": "ok"}


def get_process_service(request: Request) -> ProcessVideoService:
    return cast(ProcessVideoService, request.app.state.process)


def get_search_service(request: Request) -> SearchVideoService:
    return cast(SearchVideoService, request.app.state.search)


@router.post(
    "/process-video",
    tags=["Video"],
    response_model=ProcessResponse,
    dependencies=[Depends(validate_api_key)],
)
@limiter.limit("10/minute")
async def process_video(
    request: Request,
    body: ProcessRequest,
    service: ProcessVideoService = Depends(get_process_service),
) -> ProcessResponse:
    try:
        result = await service.execute(body.video_path, body.video_name)
        return ProcessResponse(
            video_name=str(result["video_name"]),
            frames_processed=int(str(result["frames_processed"])),
            embeddings_saved=int(str(result["embeddings_saved"])),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/process-videos",
    tags=["Video"],
    response_model=BatchProcessResponse,
    dependencies=[Depends(validate_api_key)],
)
@limiter.limit("5/minute")
async def process_videos(
    request: Request,
    body: BatchProcessRequest,
    service: ProcessVideoService = Depends(get_process_service),
) -> BatchProcessResponse:
    results: list[BatchProcessItem] = []
    succeeded = 0
    failed = 0
    for video in body.videos:
        try:
            result = await service.execute(video.video_path, video.video_name)
            results.append(
                BatchProcessItem(
                    video_path=video.video_path,
                    status="ok",
                    result=ProcessResponse(
                        video_name=str(result["video_name"]),
                        frames_processed=int(str(result["frames_processed"])),
                        embeddings_saved=int(str(result["embeddings_saved"])),
                    ),
                )
            )
            succeeded += 1
        except Exception as e:
            results.append(
                BatchProcessItem(video_path=video.video_path, status="error", error=str(e))
            )
            failed += 1

    return BatchProcessResponse(
        results=results, total=len(body.videos), succeeded=succeeded, failed=failed
    )


@router.get(
    "/search",
    tags=["Search"],
    response_model=SearchPageResponse,
    dependencies=[Depends(validate_api_key)],
)
@limiter.limit("30/minute")
async def search_video(
    request: Request,
    q: str = Query(min_length=1, description="Texto a buscar"),
    limit: int = Query(
        default=settings.search_default_limit,
        ge=settings.search_min_limit,
        le=settings.search_max_limit,
        description="Máximo número de resultados",
    ),
    offset: int = Query(default=0, ge=0, description="Número de resultados a saltar (paginación)"),
    video_name: str | None = Query(
        default=None, description="Filtrar resultados por nombre de video"
    ),
    service: SearchVideoService = Depends(get_search_service),
) -> SearchPageResponse:
    try:
        page = await service.execute(q, limit=limit, offset=offset, video_name=video_name)
        return SearchPageResponse(
            results=[
                SearchHit(
                    frame_id=r.frame_id,
                    video_name=r.video_name,
                    timestamp_seconds=r.timestamp_seconds,
                    score=r.score,
                )
                for r in page.results
            ],
            total=page.total,
            limit=page.limit,
            offset=page.offset,
            has_more=page.has_more,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
