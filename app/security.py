from __future__ import annotations

import logging
import time
from uuid import uuid4

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import Settings


REQUEST_ID_HEADER = "x-request-id"
logger = logging.getLogger("anpr")


def get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def error_payload(error_code: str, message: str, request_id: str | None = None) -> dict[str, str | None]:
    return {"error_code": error_code, "message": message, "request_id": request_id}


def raise_api_error(status_code: int, error_code: str, message: str, request: Request) -> None:
    raise HTTPException(
        status_code=status_code,
        detail=error_payload(error_code, message, get_request_id(request)),
    )


async def verify_auth(request: Request) -> None:
    settings: Settings = request.app.state.settings
    mode = settings.auth_mode
    if mode == "none":
        return

    if mode == "api_key":
        supplied = request.headers.get("x-api-key")
        if settings.api_key and supplied == settings.api_key:
            return
        raise_api_error(401, "unauthorized", "Invalid or missing API key", request)

    if mode == "bearer":
        supplied = request.headers.get("authorization", "")
        expected = f"Bearer {settings.bearer_token}" if settings.bearer_token else None
        if expected and supplied == expected:
            return
        raise_api_error(401, "unauthorized", "Invalid or missing bearer token", request)

    raise_api_error(500, "internal_error", f"Unsupported auth mode: {mode}", request)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()

        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request_id

        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "processing_ms": int((time.perf_counter() - started) * 1000),
            },
        )
        return response


class ImageSizeLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        settings: Settings = request.app.state.settings
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > settings.max_image_size_bytes:
            request_id = getattr(request.state, "request_id", request.headers.get(REQUEST_ID_HEADER))
            return JSONResponse(
                status_code=413,
                content=error_payload("image_too_large", "Image payload is too large", request_id),
            )
        return await call_next(request)
