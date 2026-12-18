# OpenVINO Inference Service

A small image classification API. Send it a photo and it returns what is in
it, how sure it is, and how long inference took. It runs on CPU with Intel
OpenVINO and a 14 MB MobileNetV2 model that knows 1,000 everyday classes.

```
photo -> FastAPI -> preprocess -> OpenVINO (CPU) -> JSON
            |
            +-> /health   for Docker and Kubernetes
            +-> /metrics  for Prometheus
```

## Run with Docker

```bash
docker build -t openvino-inference .
docker run --rm -d --name inference -p 8000:8000 openvino-inference
./scripts/smoke_test.sh
docker logs inference
docker stop inference
```

## Run locally

Needs Python 3.12 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
uvicorn app.main:app --port 8000
```

## Endpoints

```bash
curl -i localhost:8000/health
curl -F "file=@samples/cat.jpg" localhost:8000/predict
curl localhost:8000/metrics
```

Example prediction:

```json
{"label": "Egyptian cat", "class_id": 285, "confidence": 0.7891, "inference_ms": 3.16}
```

## Demo page

Open http://localhost:8000 and drop in a photo. It is one HTML file,
`app/static/index.html`, that calls the same API as the `curl` commands above.
Interactive API docs are at http://localhost:8000/docs.

## Responses

| Status from `/predict` | Meaning |
|---|---|
| 200 | Prediction returned |
| 400 | The file is not a readable image |
| 413 | The file is larger than `MAX_UPLOAD_MB` |
| 422 | The `file` field is missing |
| 503 | The model did not load; check the logs |

## Metrics

| Metric | Use it for |
|---|---|
| `http_requests_total` | Traffic and error rate, by path and status |
| `http_request_duration_seconds` | Full request latency |
| `inference_duration_seconds` | OpenVINO time only |
| `prediction_errors_total` | Why predictions fail |
| `model_ready` | Alert when this is 0 |

Example queries:

```promql
# 95th percentile latency of /predict
histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{path="/predict"}[5m])))

# share of /predict requests that fail
sum(rate(http_requests_total{path="/predict",status=~"[45].."}[5m])) / sum(rate(http_requests_total{path="/predict"}[5m]))
```

## Settings

| Variable | Default |
|---|---|
| `MODEL_PATH` | `models/mobilenetv2-12.onnx` |
| `LABELS_PATH` | `models/labels.txt` |
| `DEVICE` | `CPU` |
| `MAX_UPLOAD_MB` | `10` |
| `LOG_LEVEL` | `INFO` |

## Design choices

- **The model is baked into the image.** The container starts without network
  access, and an image tag always means one exact model.
- **A failed model load does not crash the app.** `/health` returns 503 and the
  logs say why. In Kubernetes, use `/health` as the *readiness* probe, so a pod
  without a model gets no traffic.
- **One process per container.** Prometheus counters live in process memory, so
  several uvicorn workers would each report different numbers. Scale by
  running more containers.
- **OpenVINO telemetry is off.** See `app/__init__.py`.

## Known limits

- The model always picks one of its 1,000 classes, even for things it has never
  seen. People, for example, are not a class. Treat low confidence as "don't know".
- There is no authentication. Put it behind a gateway before exposing it.
- `MAX_UPLOAD_MB` is checked after the upload arrives. Also set a body size
  limit on your ingress or load balancer.
