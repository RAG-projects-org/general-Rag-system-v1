import re

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator, metrics

DEFAULT_LATENCY_BUCKETS: tuple[float, ...] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)


def setup_metrics(
    app: FastAPI,
    metrics_path: str = "/metrics",
    latency_buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS,
) -> None:
    """Attach Prometheus HTTP instrumentation and expose the metrics endpoint.

    Args:
        app: FastAPI application instance to instrument.
        metrics_path: URL path where Prometheus metrics are exposed.
        latency_buckets: Histogram bucket boundaries (in seconds) for request latency.
    """
    instrumentator = Instrumentator(
        should_group_status_codes=False,
        should_group_untemplated=True,
        should_instrument_requests_inprogress=True,
        excluded_handlers=[f"^{re.escape(metrics_path)}$"],
        inprogress_name="http_requests_inprogress",
        inprogress_labels=True,
    )

    instrumentator.add(
        metrics.default(
            latency_lowr_buckets=latency_buckets,
        )
    )

    instrumentator.instrument(app).expose(
        app,
        endpoint=metrics_path,
        include_in_schema=False,
    )
