from __future__ import annotations

import time
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.config import Settings
from app.detector import DetectionResult, PlateDetector
from app.ocr import PlateOCR
from app.postprocess import postprocess_plate
from app.schemas import BoundingBox, RecognitionResponse


class InvalidImageError(ValueError):
    pass


class RecognitionPipeline:
    def __init__(
        self,
        settings: Settings,
        detector: PlateDetector | None = None,
        ocr: PlateOCR | None = None,
    ):
        self.settings = settings
        self.detector = detector or PlateDetector(settings)
        self.ocr = ocr or PlateOCR(settings)

    def warmup(self) -> None:
        detector_model = self.detector._load_model()
        if self.settings.ocr_backend in {"easyocr", "ensemble"}:
            reader = self.ocr._load_reader()
        else:
            reader = None
        if self.settings.ocr_backend in {"fastplate", "ensemble"}:
            fastplate_reader = self.ocr._load_fastplate_reader()
        else:
            fastplate_reader = None
        dummy = np.full((96, 320, 3), 255, dtype=np.uint8)
        detector_model.predict(dummy, device="cpu", verbose=False)
        if reader is not None:
            reader.readtext(
                dummy,
                detail=1,
                paragraph=False,
                allowlist=self.settings.ocr_allowlist,
                decoder="beamsearch",
            )
        if fastplate_reader is not None:
            fastplate_reader.run_one(dummy, return_confidence=True)

    def process(self, image_bytes: bytes) -> RecognitionResponse:
        started = time.perf_counter()
        image = decode_image(image_bytes)
        detection = self.detector.detect(image)
        processing_ms = lambda: int((time.perf_counter() - started) * 1000)

        if not detection:
            detection = fallback_plate_crop_detection(image, self.settings)

        if not detection:
            return RecognitionResponse(
                plate=None,
                confidence=0.0,
                processing_ms=processing_ms(),
                reason="plate_not_found",
            )

        ocr_inputs = []

        # 1. Raw crop
        if detection.crop.shape[1] <= self.settings.ocr_max_width:
            ocr_inputs.append(("raw", detection.crop))

        # 2. Deskewed crop (if skew is detected)
        deskewed = deskew_plate_crop(detection.crop)
        if deskewed is not None:
            ocr_inputs.append(("deskewed_preprocessed", preprocess_plate_crop(deskewed, self.settings)))
            if deskewed.shape[1] <= self.settings.ocr_max_width:
                ocr_inputs.append(("deskewed_raw", deskewed))

        # 3. Standard preprocessed crop
        ocr_inputs.append(("preprocessed", preprocess_plate_crop(detection.crop, self.settings)))

        ocr_results = []
        for _, crop_variant in ocr_inputs:
            ocr_results.extend(self.ocr.recognize_all(crop_variant))
        if not ocr_results:
            return RecognitionResponse(
                plate=None,
                confidence=0.0,
                processing_ms=processing_ms(),
                bbox=detection.bbox,
                detector_confidence=round(detection.confidence, 4),
                crop_width=int(detection.crop.shape[1]),
                crop_height=int(detection.crop.shape[0]),
                reason="ocr_failed",
            )

        parsed_candidates = [
            (
                postprocess_plate(
                    result.text,
                    ocr_confidence=result.confidence,
                    detector_confidence=max(
                        detection.confidence,
                        self.settings.detector_confidence_floor_for_valid_ocr,
                    ),
                    correction_penalty=self.settings.correction_confidence_penalty,
                ),
                result,
            )
            for result in ocr_results
        ]
        valid_candidates = [(parsed, result) for parsed, result in parsed_candidates if parsed.valid and parsed.plate]
        if valid_candidates:
            parsed, ocr_result = sorted(valid_candidates, key=lambda item: item[0].confidence, reverse=True)[0]
        else:
            parsed, ocr_result = sorted(parsed_candidates, key=lambda item: item[1].confidence, reverse=True)[0]
        if not parsed.valid or not parsed.plate:
            return RecognitionResponse(
                plate=None,
                confidence=0.0,
                processing_ms=processing_ms(),
                bbox=detection.bbox,
                detector_confidence=round(detection.confidence, 4),
                ocr_text=ocr_result.text,
                ocr_backend=ocr_result.backend,
                ocr_confidence=round(ocr_result.confidence, 4),
                crop_width=int(detection.crop.shape[1]),
                crop_height=int(detection.crop.shape[0]),
                reason=parsed.reason or "invalid_plate_format",
            )

        if parsed.confidence < self.settings.confidence_threshold:
            return RecognitionResponse(
                plate=None,
                confidence=parsed.confidence,
                processing_ms=processing_ms(),
                bbox=detection.bbox,
                detector_confidence=round(detection.confidence, 4),
                ocr_text=ocr_result.text,
                ocr_backend=ocr_result.backend,
                ocr_confidence=round(ocr_result.confidence, 4),
                candidate_plate=parsed.plate,
                candidate_formatted_plate=parsed.formatted_plate,
                plate_type=parsed.plate_type,
                corrections=parsed.corrections,
                crop_width=int(detection.crop.shape[1]),
                crop_height=int(detection.crop.shape[0]),
                reason="confidence_below_threshold",
            )

        return RecognitionResponse(
            plate=parsed.plate,
            formatted_plate=parsed.formatted_plate,
            country="KZ",
            confidence=round(parsed.confidence, 4),
            processing_ms=processing_ms(),
            bbox=detection.bbox,
            detector_confidence=round(detection.confidence, 4),
            ocr_text=ocr_result.text,
            ocr_backend=ocr_result.backend,
            ocr_confidence=round(ocr_result.confidence, 4),
            candidate_plate=parsed.plate,
            candidate_formatted_plate=parsed.formatted_plate,
            plate_type=parsed.plate_type,
            corrections=parsed.corrections,
            crop_width=int(detection.crop.shape[1]),
            crop_height=int(detection.crop.shape[0]),
        )


def decode_image(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
            return np.asarray(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("invalid_image") from exc


def deskew_plate_crop(crop: np.ndarray) -> np.ndarray | None:
    if crop.size == 0:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop

    # Shave off 3% of the crop from each border to focus on text contours and avoid border artifacts
    h, w = gray.shape
    border_y = max(1, int(h * 0.03))
    border_x = max(1, int(w * 0.03))
    content_area = gray[border_y : h - border_y, border_x : w - border_x]
    if content_area.size == 0:
        return None

    # Thresholding (Otsu) to get a binary mask of text
    _, thresh = cv2.threshold(content_area, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find coordinates of all foreground (text) pixels
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 10:
        return None

    # Calculate skew angle
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # Normalize angle based on OpenCV version outputs
    if angle < -45:
        angle = -(90 + angle)
    elif angle > 45:
        angle = 90 - angle
    else:
        angle = -angle

    # Only correct reasonable tilts (1 to 15 degrees) to prevent wild rotations on noisy crops
    if abs(angle) < 1.0 or abs(angle) > 15.0:
        return None

    # Perform the rotation on the original color crop
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def preprocess_plate_crop(crop: np.ndarray, settings: Settings | None = None) -> np.ndarray:
    if crop.size == 0:
        return crop

    if crop.ndim == 3:
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    else:
        enhanced = crop

    filtered = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)
    height = filtered.shape[0]
    if 0 < height < 96:
        scale = min(4.0, 96 / height)
        filtered = cv2.resize(filtered, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if settings is not None and filtered.shape[1] > settings.ocr_max_width:
        scale = settings.ocr_max_width / filtered.shape[1]
        filtered = cv2.resize(filtered, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return filtered


def fallback_plate_crop_detection(image: np.ndarray, settings: Settings) -> DetectionResult | None:
    if not settings.enable_plate_crop_fallback:
        return None
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return None
    aspect_ratio = width / height
    if aspect_ratio < settings.plate_crop_fallback_min_aspect_ratio:
        return None
    return DetectionResult(
        bbox=BoundingBox(x=0, y=0, width=width, height=height),
        confidence=1.0,
        crop=image,
    )
