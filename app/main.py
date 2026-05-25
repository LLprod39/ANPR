from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from binascii import Error as Base64Error

from fastapi import Depends, FastAPI, Request
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse
from starlette.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.metrics import (
    PROCESSING_LATENCY_MS,
    RECOGNITION_FAILURE_TOTAL,
    RECOGNITION_SUCCESS_TOTAL,
    metrics_response,
)
from app.pipeline import InvalidImageError, RecognitionPipeline
from app.schemas import RecognitionResponse
from app.security import (
    ImageSizeLimitMiddleware,
    RequestContextMiddleware,
    error_payload,
    get_request_id,
    raise_api_error,
    verify_auth,
)


def create_app(settings: Settings | None = None, pipeline: RecognitionPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.settings.warmup_models_on_startup:
            await asyncio.to_thread(app.state.pipeline.warmup)
        yield

    app = FastAPI(title="KZ ANPR/LPR Service", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.pipeline = pipeline or RecognitionPipeline(settings)
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrent_requests)

    app.add_middleware(ImageSizeLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.mount("/samples", StaticFiles(directory="tests/data/images"), name="samples")

    @app.get("/", include_in_schema=False)
    async def ui():
        return FileResponse("app/static/index.html")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request):
        current_settings: Settings = request.app.state.settings
        ready = current_settings.models_available
        return {
            "status": "ready" if ready else "not_ready",
            "model_path": str(current_settings.model_path),
            "easyocr_model_dir": str(current_settings.easyocr_model_dir),
        }

    @app.get("/metrics")
    async def metrics():
        return metrics_response()

    @app.post("/api/v1/recognize", response_model=RecognitionResponse)
    async def recognize(request: Request, _auth: None = Depends(verify_auth)):
        image_bytes = await _extract_image_bytes(request)
        if len(image_bytes) > request.app.state.settings.max_image_size_bytes:
            raise_api_error(413, "image_too_large", "Image payload is too large", request)

        timeout_seconds = request.app.state.settings.request_timeout_ms / 1000
        async with request.app.state.semaphore:
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(request.app.state.pipeline.process, image_bytes),
                    timeout=timeout_seconds,
                )
            except asyncio.TimeoutError:
                raise_api_error(408, "processing_timeout", "Image processing timed out", request)
            except InvalidImageError:
                raise_api_error(400, "invalid_image", "Image cannot be decoded", request)

        PROCESSING_LATENCY_MS.observe(result.processing_ms)
        if result.plate:
            RECOGNITION_SUCCESS_TOTAL.inc()
        else:
            RECOGNITION_FAILURE_TOTAL.labels(result.reason or "unknown").inc()
        return result

    return app


async def _extract_image_bytes(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        file_value = form.get("file")
        if not isinstance(file_value, UploadFile):
            raise_api_error(400, "invalid_image", "Multipart field 'file' is required", request)
        payload = await file_value.read()
        if not payload:
            raise_api_error(400, "invalid_image", "Uploaded file is empty", request)
        return payload

    if content_type.startswith("application/json"):
        try:
            body = await request.json()
            encoded = body.get("image_base64")
            if not isinstance(encoded, str) or not encoded:
                raise ValueError("image_base64 is required")
            return base64.b64decode(encoded, validate=True)
        except (ValueError, Base64Error, TypeError):
            raise_api_error(400, "invalid_image", "Invalid base64 image payload", request)

    raise_api_error(400, "invalid_image", "Unsupported content type", request)


app = create_app()
