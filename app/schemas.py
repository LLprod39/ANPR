from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)


class RecognizeJsonRequest(BaseModel):
    image_base64: str


class RecognitionResponse(BaseModel):
    plate: str | None
    formatted_plate: str | None = None
    country: str = "KZ"
    confidence: float = Field(ge=0.0, le=1.0)
    processing_ms: int = Field(ge=0)
    bbox: BoundingBox | None = None
    reason: str | None = None
    detector_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    ocr_text: str | None = None
    ocr_backend: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_plate: str | None = None
    candidate_formatted_plate: str | None = None
    plate_type: str | None = None
    corrections: int | None = None
    crop_width: int | None = Field(default=None, ge=0)
    crop_height: int | None = Field(default=None, ge=0)


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: str | None = None
