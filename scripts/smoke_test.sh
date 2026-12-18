#!/usr/bin/env bash
# Checks a running service from the outside. Works for local and Docker.
# Usage: ./scripts/smoke_test.sh [base_url]
set -euo pipefail

URL="${1:-http://localhost:8000}"
cd "$(dirname "$0")/.."

fail() { echo "FAIL: $1"; exit 1; }

# check NAME EXPECTED_STATUS EXPECTED_TEXT curl-arguments...
check() {
  local name="$1" want_status="$2" want_text="$3"; shift 3
  local out status body
  out="$(curl -sS --max-time 10 -w '\n%{http_code}' "$@")" || fail "$name: no response"
  status="${out##*$'\n'}"
  body="${out%$'\n'*}"
  [[ "$status" == "$want_status" ]] || fail "$name: HTTP $status, expected $want_status: $body"
  [[ "$body" == *"$want_text"* ]] || fail "$name: '$want_text' not found in: $body"
  echo "ok: $name"
}

echo "Waiting for $URL"
for _ in $(seq 30); do
  curl -fs "$URL/health" >/dev/null 2>&1 && break
  sleep 1
done

check "health"                 200 '"model_ready":true' "$URL/health"
check "demo page"              200 'Choose a photo'     "$URL/"
check "predict cat"            200 'cat'                -F "file=@samples/cat.jpg" "$URL/predict"
check "predict coffee"         200 'espresso'           -F "file=@samples/coffee.jpg" "$URL/predict"
check "reject a non-image"     400 'not a readable'     -F "file=@requirements.txt" "$URL/predict"
check "reject a missing file"  422 'file'               -X POST "$URL/predict"
check "metrics: requests"      200 'http_requests_total{method="POST",path="/predict",status="200"}' "$URL/metrics"
check "metrics: errors"        200 'prediction_errors_total{reason="invalid_image"}' "$URL/metrics"
check "metrics: inference"     200 'inference_duration_seconds_count' "$URL/metrics"

echo "All checks passed"
