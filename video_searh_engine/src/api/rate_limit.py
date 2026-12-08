# src/api/rate_limit.py
"""Rate limiting configuration using slowapi."""

import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config.settings import settings


def _api_key_is_allowed(api_key: str) -> bool:
    """Return whether an API key is allowed; empty API_KEYS disables validation."""
    allowed = [key.strip() for key in settings.api_keys.split(",") if key.strip()]
    return not allowed or api_key in allowed


def get_client_id(request: Request) -> str:
    """Identificador único para rate limiting: API key si existe, si no IP."""
    api_key = request.headers.get("X-API-Key")
    if api_key:
        if not _api_key_is_allowed(api_key):
            raise HTTPException(status_code=401, detail="Invalid API key")
        return f"api_key:{api_key}"
    return get_remote_address(request)


# Limiter global - usa client_id (IP + API Key)
limiter = Limiter(
    key_func=get_client_id,
    default_limits=[f"{settings.rate_limit_requests_per_minute}/minute"],
    storage_uri=settings.rate_limit_storage_uri,
)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Handler personalizado para 429 Too Many Requests."""
    # RateLimitExceeded no tiene retry_after directamente, calcularlo
    # Ventana fija de 1 minuto alineada al reloj: el reset ocurre al siguiente minuto.
    # Evita tocar el storage del limiter (riesgo de deadlock dentro del handler).
    retry_after = 60 - (int(time.time()) % 60)
    if retry_after <= 0:
        retry_after = 60
    return JSONResponse(
        status_code=429,
        content={
            "error": "rate_limit_exceeded",
            "message": f"Rate limit exceeded: {exc.detail}",
            "retry_after": retry_after,
        },
        headers={"Retry-After": str(retry_after)},
    )


def validate_api_key(request: Request) -> None:
    """Dependency: valida X-API-Key si se envía. Anónimo si no se envía."""
    api_key = request.headers.get("X-API-Key")
    if not api_key:
        return

    if not _api_key_is_allowed(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")


def setup_rate_limiting(app: FastAPI) -> None:
    """Configura rate limiting en la app FastAPI."""
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)  # type: ignore[arg-type]
