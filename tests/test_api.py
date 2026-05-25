import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.schemas import BoundingBox, RecognitionResponse


class FakePipeline:
    def process(self, image_bytes: bytes) -> RecognitionResponse:
        return RecognitionResponse(
            plate="123ABC01",
            formatted_plate="123 ABC 01",
            country="KZ",
            confidence=0.96,
            processing_ms=12,
            bbox=BoundingBox(x=1, y=2, width=3, height=4),
        )


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), color=(255, 255, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _client(settings: Settings | None = None) -> TestClient:
    settings = settings or Settings(auth_mode="none", max_image_size_mb=1)
    return TestClient(create_app(settings=settings, pipeline=FakePipeline()))


def test_recognize_multipart_file():
    client = _client()
    response = client.post(
        "/api/v1/recognize",
        files={"file": ("plate.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["plate"] == "123ABC01"


def test_ui_route_serves_upload_page():
    client = _client()
    response = client.get("/")
    assert response.status_code == 200
    assert "ANPR/LPR" in response.text
    assert "/api/v1/recognize" in response.text


def test_recognize_json_base64():
    client = _client()
    encoded = base64.b64encode(_png_bytes()).decode("ascii")
    response = client.post("/api/v1/recognize", json={"image_base64": encoded})
    assert response.status_code == 200
    assert response.json()["formatted_plate"] == "123 ABC 01"


def test_invalid_base64_returns_400():
    client = _client()
    response = client.post("/api/v1/recognize", json={"image_base64": "***"})
    assert response.status_code == 400
    assert response.json()["detail"]["error_code"] == "invalid_image"


def test_payload_size_limit_returns_413():
    client = _client(Settings(auth_mode="none", max_image_size_mb=1))
    oversized = b"x" * (1024 * 1024 + 1)
    response = client.post(
        "/api/v1/recognize",
        files={"file": ("big.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413
    assert response.json()["error_code"] == "image_too_large"
