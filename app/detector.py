from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import Settings
from app.schemas import BoundingBox


@dataclass(frozen=True)
class DetectionResult:
    bbox: BoundingBox
    confidence: float
    crop: np.ndarray


class PlateDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_path = Path(settings.model_path)
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path.exists():
            raise RuntimeError(f"YOLO model not found: {self.model_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed") from exc

        self._model = YOLO(str(self.model_path))
        return self._model

    def detect(self, image: np.ndarray) -> DetectionResult | None:
        model = self._load_model()
        results = model.predict(image, device="cpu", verbose=False)
        if not results:
            return None

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None

        best_idx = int(boxes.conf.argmax().item()) if hasattr(boxes.conf, "argmax") else 0
        xyxy = boxes.xyxy[best_idx].tolist()
        confidence = float(boxes.conf[best_idx].item())
        height, width = image.shape[:2]

        x1_raw, y1_raw, x2_raw, y2_raw = [int(round(value)) for value in xyxy]
        x1_raw = max(0, min(width - 1, x1_raw))
        y1_raw = max(0, min(height - 1, y1_raw))
        x2_raw = max(x1_raw + 1, min(width, x2_raw))
        y2_raw = max(y1_raw + 1, min(height, y2_raw))

        bbox = BoundingBox(x=x1_raw, y=y1_raw, width=x2_raw - x1_raw, height=y2_raw - y1_raw)

        # Apply proportional padding (0% vertical, 0% horizontal) to crop
        h_pad = 0
        w_pad = 0

        x1 = max(0, min(width - 1, x1_raw - w_pad))
        y1 = max(0, min(height - 1, y1_raw - h_pad))
        x2 = max(x1 + 1, min(width, x2_raw + w_pad))
        y2 = max(y1 + 1, min(height, y2_raw + h_pad))

        crop = image[y1:y2, x1:x2]
        return DetectionResult(bbox=bbox, confidence=confidence, crop=crop)
