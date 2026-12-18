"""Prometheus metrics. GET /metrics prints the current value of each one."""

from prometheus_client import Counter, Gauge, Histogram

# Counter = only goes up. Use rate() in Prometheus to get requests per second.
REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests handled",
    ["method", "path", "status"],
)

# Histogram = counts values into buckets, so Prometheus can work out p95, p99.
REQUEST_SECONDS = Histogram(
    "http_request_duration_seconds",
    "Total time to handle a request, including upload and image decoding",
    ["path"],
)

INFERENCE_SECONDS = Histogram(
    "inference_duration_seconds",
    "Time spent inside OpenVINO only",
    # The default buckets start at 5 ms, too coarse for a model this fast.
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)

ERRORS = Counter(
    "prediction_errors_total",
    "Failed predictions by reason",
    ["reason"],
)
# Create each series at 0 now. Otherwise it would not exist until the first
# error, and an alert on it would have nothing to look at.
for reason in ("invalid_image", "too_large", "model_not_ready", "internal"):
    ERRORS.labels(reason=reason)

# Gauge = can go up and down.
MODEL_READY = Gauge("model_ready", "1 if the model is loaded, otherwise 0")
