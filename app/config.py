from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


AuthMode = Literal["api_key", "bearer", "none"]
OCRBackend = Literal["easyocr", "fastplate", "ensemble"]


class Settings(BaseSettings):
    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_image_size_mb: int = Field(default=10, ge=1)
    log_level: str = "INFO"
    request_timeout_ms: int = Field(default=3000, ge=100)
    auth_mode: AuthMode = "api_key"
    api_key: str | None = None
    bearer_token: str | None = None
    max_concurrent_requests: int = Field(default=2, ge=1)
    model_path: Path = Path("app/models/plate_detector.pt")
    easyocr_model_dir: Path = Path("app/models/easyocr")
    fastplate_model_path: Path = Path("app/models/fast_plate_ocr/cct_s_relu_v1_global.onnx")
    fastplate_config_path: Path = Path("app/models/fast_plate_ocr/cct_s_relu_v1_global_plate_config.yaml")
    ocr_backend: OCRBackend = "ensemble"
    ocr_allowlist: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    correction_confidence_penalty: float = Field(default=0.97, ge=0.0, le=1.0)
    detector_confidence_floor_for_valid_ocr: float = Field(default=0.85, ge=0.0, le=1.0)
    enable_plate_crop_fallback: bool = True
    plate_crop_fallback_min_aspect_ratio: float = Field(default=2.0, ge=1.0)
    warmup_models_on_startup: bool = False
    ocr_max_width: int = Field(default=800, ge=128)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("auth_mode", mode="before")
    @classmethod
    def normalize_auth_mode(cls, value: str) -> str:
        return value.lower() if isinstance(value, str) else value

    @field_validator("ocr_backend", mode="before")
    @classmethod
    def normalize_ocr_backend(cls, value: str) -> str:
        return value.lower() if isinstance(value, str) else value

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def models_available(self) -> bool:
        easyocr_ready = self.ocr_backend == "fastplate" or self.easyocr_model_dir.exists()
        fastplate_ready = self.ocr_backend == "easyocr" or (
            self.fastplate_model_path.exists() and self.fastplate_config_path.exists()
        )
        return self.model_path.exists() and easyocr_ready and fastplate_ready


@lru_cache
def get_settings() -> Settings:
    return Settings()
