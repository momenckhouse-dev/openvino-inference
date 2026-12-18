"""Everything that touches OpenVINO lives in this file.

The flow for one image:

    image bytes -> preprocess() -> tensor -> OpenVINO -> 1000 raw scores -> label

Setup happens once, at startup (slow):   read_model -> reshape -> compile_model
Inference happens per request (fast):    create_infer_request -> infer
"""

import io
import time

import numpy as np
import openvino as ov
from PIL import Image, ImageOps

# The model was trained on images prepared in exactly this way, so we must do
# the same. Wrong values here don't crash anything; they just give bad answers.
IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # red, green, blue
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InvalidImageError(Exception):
    """The uploaded bytes are not an image we can read."""


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Turn an uploaded file into the array of numbers the model expects."""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)  # respect phone photo rotation
        image = image.convert("RGB")  # drop transparency, expand greyscale
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("File is not a readable image") from exc

    # Scale and centre-crop to a 224x224 square without stretching the image.
    image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

    pixels = np.asarray(image, dtype=np.float32) / 255.0  # 0..255 -> 0..1
    pixels = (pixels - MEAN) / STD

    # Pillow gives (height, width, channels). The model wants
    # (batch, channels, height, width), so reorder and add a batch of 1.
    return pixels.transpose(2, 0, 1)[np.newaxis, ...]


def softmax(scores: np.ndarray) -> np.ndarray:
    """Convert raw scores into probabilities that add up to 1."""
    exp = np.exp(scores - scores.max())  # subtracting max avoids overflow
    return exp / exp.sum()


class ImageClassifier:
    def __init__(self, model_path: str, labels_path: str, device: str):
        # Each line looks like "n02123045 tabby, tabby cat".
        # Drop the ID and keep the rest. Line number = class number.
        with open(labels_path, encoding="utf-8") as f:
            self.labels = [line.strip().split(" ", 1)[1] for line in f if line.strip()]

        # 1. Core is the entry point to the OpenVINO runtime.
        core = ov.Core()

        # 2. Read the model file. OpenVINO reads ONNX directly, so there is
        #    no separate conversion step.
        model = core.read_model(model_path)

        # 3. The model accepts any batch size. We always send one image, and
        #    fixing the shape lets OpenVINO optimise for exactly that.
        model.reshape([1, 3, IMAGE_SIZE, IMAGE_SIZE])

        # 4. Compile for the target device. This is the slow step: OpenVINO
        #    optimises the model for this specific CPU. Do it once, at startup.
        #    LATENCY means "answer one request as fast as possible"; the
        #    alternative, THROUGHPUT, favours many requests in parallel.
        self.compiled_model = core.compile_model(
            model, device, {"PERFORMANCE_HINT": "LATENCY"}
        )

        # 5. Warm up with a blank image, because the first run is slower. It
        #    also proves the model really works before we report "ready".
        self._infer(np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))

    def _infer(self, tensor: np.ndarray) -> np.ndarray:
        # The compiled model is shared by all requests. An InferRequest holds
        # the inputs and outputs of ONE run, so each call creates its own.
        # That is what makes simultaneous requests safe.
        request = self.compiled_model.create_infer_request()
        results = request.infer([tensor])
        return results[0][0]  # first output, first (only) image in the batch

    def predict(self, image_bytes: bytes) -> dict:
        tensor = preprocess(image_bytes)

        # Time only the OpenVINO call, not the upload or image decoding.
        start = time.perf_counter()
        scores = self._infer(tensor)
        inference_seconds = time.perf_counter() - start

        probabilities = softmax(scores)
        class_id = int(probabilities.argmax())
        return {
            "label": self.labels[class_id],
            "class_id": class_id,
            "confidence": round(float(probabilities[class_id]), 4),
            "inference_ms": round(inference_seconds * 1000, 2),
        }
