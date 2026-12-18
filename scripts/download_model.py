"""Download the model and its labels into ./models, and verify both checksums.

Used in two places: on your machine, and inside the Docker build.
It uses only the Python standard library, so it needs no pip install.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

# Pinned to one commit of the official ONNX Model Zoo, so every build gets
# the same files even if the repository changes later.
COMMIT = "c5cae0f1942c8d7727372c7b1f6b485aa39e4421"
FOLDER = "validated/vision/classification"

FILES = {
    "mobilenetv2-12.onnx": (  # 14 MB, 1000 ImageNet classes
        f"https://media.githubusercontent.com/media/onnx/models/{COMMIT}/{FOLDER}/mobilenet/model/mobilenetv2-12.onnx",
        "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    ),
    "labels.txt": (
        f"https://raw.githubusercontent.com/onnx/models/{COMMIT}/{FOLDER}/synset.txt",
        "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355",
    ),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    target = Path("models")
    target.mkdir(exist_ok=True)

    for name, (url, expected) in FILES.items():
        path = target / name
        if path.exists() and sha256(path.read_bytes()) == expected:
            print(f"{name}: already downloaded")
            continue

        print(f"{name}: downloading")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()

        # Check before saving, so a bad file never reaches the models folder.
        if sha256(data) != expected:
            sys.exit(f"{name}: checksum mismatch, refusing to use it")
        path.write_bytes(data)
        print(f"{name}: OK ({len(data) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
