from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings


def main() -> int:
    parser = ArgumentParser(description="Smoke-check local ANPR model assets.")
    parser.add_argument(
        "--files-only",
        action="store_true",
        help="Check model files without importing EasyOCR/Ultralytics.",
    )
    args = parser.parse_args()

    settings = Settings()
    missing: list[str] = []

    if not settings.model_path.exists():
        missing.append(f"YOLO model file is missing: {settings.model_path}")
    if not settings.easyocr_model_dir.exists():
        missing.append(f"EasyOCR model directory is missing: {settings.easyocr_model_dir}")
    elif not any(settings.easyocr_model_dir.iterdir()):
        missing.append(f"EasyOCR model directory is empty: {settings.easyocr_model_dir}")
    if settings.ocr_backend in {"fastplate", "ensemble"}:
        if not settings.fastplate_model_path.exists():
            missing.append(f"FastPlateOCR model file is missing: {settings.fastplate_model_path}")
        if not settings.fastplate_config_path.exists():
            missing.append(f"FastPlateOCR config file is missing: {settings.fastplate_config_path}")

    if missing:
        for item in missing:
            print(item)
        return 2

    if args.files_only:
        print("Model files are present.")
        return 0

    try:
        import easyocr  # noqa: F401
        from fast_plate_ocr import LicensePlateRecognizer
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"Model dependency is not installed: {exc}")
        return 3

    YOLO(str(settings.model_path))
    easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory=str(settings.easyocr_model_dir),
        download_enabled=False,
        verbose=False,
    )
    if settings.ocr_backend in {"fastplate", "ensemble"}:
        LicensePlateRecognizer(
            device="cpu",
            onnx_model_path=str(settings.fastplate_model_path),
            plate_config_path=str(settings.fastplate_config_path),
        )
    print("Model smoke check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
