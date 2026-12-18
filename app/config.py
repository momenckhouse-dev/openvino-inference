"""All settings in one place. Each one can be overridden with an environment variable."""

import os

# Where the model files live. scripts/download_model.py puts them here.
MODEL_PATH = os.getenv("MODEL_PATH", "models/mobilenetv2-12.onnx")
LABELS_PATH = os.getenv("LABELS_PATH", "models/labels.txt")

# Which hardware OpenVINO should use. "CPU" works everywhere.
DEVICE = os.getenv("DEVICE", "CPU")

# Reject uploads larger than this, so one request can't eat all the memory.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
