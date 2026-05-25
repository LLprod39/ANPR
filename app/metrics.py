from __future__ import annotations

from starlette.responses import Response


class _NoopMetric:
    def labels(self, *args, **kwargs):
        return self

    def inc(self, *args, **kwargs) -> None:
        return None

    def observe(self, *args, **kwargs) -> None:
        return None


try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    REQUESTS_TOTAL = Counter("requests_total", "Total HTTP requests", ["path", "method", "status"])
    RECOGNITION_SUCCESS_TOTAL = Counter("recognition_success_total", "Successful recognitions")
    RECOGNITION_FAILURE_TOTAL = Counter("recognition_failure_total", "Failed recognitions", ["reason"])
    PROCESSING_LATENCY_MS = Histogram(
        "processing_latency_ms",
        "Recognition processing latency in milliseconds",
        buckets=(50, 100, 200, 300, 500, 750, 1000, 2000, 5000),
    )

    def metrics_response() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

except ImportError:
    REQUESTS_TOTAL = _NoopMetric()
    RECOGNITION_SUCCESS_TOTAL = _NoopMetric()
    RECOGNITION_FAILURE_TOTAL = _NoopMetric()
    PROCESSING_LATENCY_MS = _NoopMetric()

    def metrics_response() -> Response:
        return Response("# prometheus_client is not installed\n", media_type="text/plain")
