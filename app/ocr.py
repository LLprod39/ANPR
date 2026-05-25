from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import Settings


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float
    backend: str = "easyocr"


class PlateOCR:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_dir = Path(settings.easyocr_model_dir)
        self._reader = None
        self._fastplate_reader = None

    def _load_reader(self):
        if self._reader is not None:
            return self._reader
        if not self.model_dir.exists():
            raise RuntimeError(f"EasyOCR model directory not found: {self.model_dir}")
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError("easyocr is not installed") from exc

        self._reader = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=str(self.model_dir),
            download_enabled=False,
            verbose=False,
        )
        return self._reader

    def recognize(self, image: np.ndarray) -> OCRResult | None:
        results = self.recognize_all(image)
        if not results:
            return None
        return max(results, key=lambda result: result.confidence)

    def recognize_all(self, image: np.ndarray) -> list[OCRResult]:
        results: list[OCRResult] = []
        if self.settings.ocr_backend in {"easyocr", "ensemble"}:
            easyocr_result = self._recognize_easyocr(image)
            if easyocr_result:
                results.append(easyocr_result)
        if self.settings.ocr_backend in {"fastplate", "ensemble"}:
            fastplate_result = self._recognize_fastplate(image)
            if fastplate_result:
                results.append(fastplate_result)
        return results

    def _recognize_easyocr(self, image: np.ndarray) -> OCRResult | None:
        reader = self._load_reader()
        results = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            allowlist=self.settings.ocr_allowlist,
            decoder="beamsearch",
        )
        if not results:
            return None

        ordered = sorted(results, key=lambda item: min(point[0] for point in item[0]))
        text = "".join(str(item[1]) for item in ordered)
        confidence = sum(float(item[2]) for item in ordered) / len(ordered)
        return OCRResult(text=text, confidence=confidence, backend="easyocr")

    def _load_fastplate_reader(self):
        if self._fastplate_reader is not None:
            return self._fastplate_reader
        model_path = Path(self.settings.fastplate_model_path)
        config_path = Path(self.settings.fastplate_config_path)
        if not model_path.exists() or not config_path.exists():
            raise RuntimeError(f"FastPlateOCR model files not found: {model_path}, {config_path}")
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError as exc:
            raise RuntimeError("fast-plate-ocr is not installed") from exc

        self._fastplate_reader = LicensePlateRecognizer(
            device="cpu",
            onnx_model_path=str(model_path),
            plate_config_path=str(config_path),
        )
        return self._fastplate_reader

    def _recognize_fastplate(self, image: np.ndarray) -> OCRResult | None:
        reader = self._load_fastplate_reader()
        prediction = reader.run_one(image, return_confidence=True)
        text = str(prediction.plate or "")
        if not text:
            return None
        confidence = float(prediction.char_probs.mean()) if prediction.char_probs is not None else 0.0
        return OCRResult(text=text, confidence=max(0.0, min(1.0, confidence)), backend="fastplate")
