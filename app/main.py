"""The HTTP layer: startup, the demo page, the three endpoints, and request metrics."""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import config, metrics
from app.model import ImageClassifier, InvalidImageError

logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("inference")

DEMO_PAGE = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup, before any request is accepted."""
    app.state.classifier = None
    try:
        start = time.perf_counter()
        app.state.classifier = ImageClassifier(
            config.MODEL_PATH, config.LABELS_PATH, config.DEVICE
        )
        metrics.MODEL_READY.set(1)
        log.info("Model ready on %s in %.2fs", config.DEVICE, time.perf_counter() - start)
    except Exception:
        # Stay up but report "not ready". A running container that says what is
        # wrong is easier to debug than one stuck in a restart loop.
        metrics.MODEL_READY.set(0)
        log.exception("Model failed to load; /health will return 503")
    yield  # the app serves requests here


app = FastAPI(title="OpenVINO Inference Service", lifespan=lifespan)


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    """Wraps every request to count it and time it."""
    start = time.perf_counter()
    status = 500  # used if the handler crashes
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Use the route we defined, not the raw URL. Otherwise a bot scanning
        # random URLs would create a new metric series for each one.
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.REQUESTS.labels(request.method, path, status).inc()
        metrics.REQUEST_SECONDS.labels(path).observe(time.perf_counter() - start)


@app.get("/", include_in_schema=False)
def demo_page():
    """A single HTML file that calls /health and /predict from the browser."""
    return FileResponse(DEMO_PAGE)


@app.get("/health")
def health():
    """200 when ready to serve, 503 when the model did not load."""
    ready = app.state.classifier is not None
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ok" if ready else "unavailable",
            "model_ready": ready,
            "device": config.DEVICE,
        },
    )


# This is "def", not "async def", on purpose. Inference keeps the CPU busy, and
# FastAPI runs plain "def" endpoints in a thread pool, so /health and /metrics
# still answer while a prediction is running.
@app.post("/predict")
def predict(file: UploadFile = File(description="A JPEG or PNG image")):
    classifier = app.state.classifier
    if classifier is None:
        metrics.ERRORS.labels("model_not_ready").inc()
        raise HTTPException(503, "Model is not ready")

    if file.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        metrics.ERRORS.labels("too_large").inc()
        raise HTTPException(413, f"Image is larger than {config.MAX_UPLOAD_MB} MB")

    try:
        result = classifier.predict(file.file.read())
    except InvalidImageError as exc:
        metrics.ERRORS.labels("invalid_image").inc()
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        metrics.ERRORS.labels("internal").inc()
        log.exception("Prediction failed")  # full details go to the logs only
        raise HTTPException(500, "Prediction failed") from exc

    metrics.INFERENCE_SECONDS.observe(result["inference_ms"] / 1000)
    log.info("Predicted %r in %s ms", result["label"], result["inference_ms"])
    return result


@app.get("/metrics")
def get_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
