import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.schemas import RecognitionResponse


class FakePipeline:
    def process(self, image_bytes: bytes) -> RecognitionResponse:
        return RecognitionResponse(plate=None, confidence=0, processing_ms=1, reason="plate_not_found")


def _encoded_png() -> str:
    buffer = BytesIO()
    Image.new("RGB", (1, 1), color=(0, 0, 0)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_api_key_auth_rejects_missing_key():
    app = create_app(
        settings=Settings(auth_mode="api_key", api_key="secret"),
        pipeline=FakePipeline(),
    )
    client = TestClient(app)
    response = client.post("/api/v1/recognize", json={"image_base64": _encoded_png()})
    assert response.status_code == 401
    assert response.json()["detail"]["error_code"] == "unauthorized"


def test_api_key_auth_accepts_valid_key():
    app = create_app(
        settings=Settings(auth_mode="api_key", api_key="secret"),
        pipeline=FakePipeline(),
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/recognize",
        json={"image_base64": _encoded_png()},
        headers={"x-api-key": "secret"},
    )
    assert response.status_code == 200
    assert response.json()["reason"] == "plate_not_found"


def test_request_id_is_propagated():
    client = TestClient(create_app(settings=Settings(auth_mode="none"), pipeline=FakePipeline()))
    response = client.get("/healthz", headers={"x-request-id": "rid-1"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "rid-1"
