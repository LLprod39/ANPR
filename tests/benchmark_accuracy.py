from __future__ import annotations

import csv
import os
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import psutil
except ImportError:
    psutil = None

from app.config import Settings
from app.pipeline import RecognitionPipeline


ANNOTATIONS = ROOT / "tests" / "data" / "annotations.csv"


def main() -> int:
    settings = Settings()
    rows = list(_load_rows(ANNOTATIONS))
    if not rows:
        print("No annotations found. Fill tests/data/annotations.csv first.")
        return 2

    pipeline = RecognitionPipeline(settings)
    pipeline.warmup()
    exact = 0
    formatted = 0
    detected = 0
    timings: list[int] = []

    for row in rows:
        image_path = ROOT / row["image_path"]
        with image_path.open("rb") as handle:
            result = pipeline.process(handle.read())

        timings.append(result.processing_ms)
        if result.plate:
            detected += 1
        if result.plate == row["expected_plate"]:
            exact += 1
        if result.formatted_plate == row["formatted_plate"]:
            formatted += 1

    total = len(rows)
    avg = statistics.mean(timings) if timings else 0
    p95 = statistics.quantiles(timings, n=20)[18] if len(timings) >= 20 else max(timings, default=0)

    print(f"cpu={platform.processor() or platform.machine()}")
    print(f"python={platform.python_version()}")
    print(f"cpu_count={os.cpu_count()}")
    if psutil:
        print(f"memory_total_mb={round(psutil.virtual_memory().total / 1024 / 1024)}")
    print(f"max_concurrent_requests={settings.max_concurrent_requests}")
    print(f"exact_plate_accuracy={exact / total:.4f}")
    print(f"format_accuracy={formatted / total:.4f}")
    print(f"detection_rate={detected / total:.4f}")
    print(f"processing_ms_avg={avg:.2f}")
    print(f"processing_ms_p95={p95:.2f}")
    return 0


def _load_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        yield from reader


if __name__ == "__main__":
    raise SystemExit(main())
