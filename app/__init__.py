import os

# "import openvino" sends a usage ping to Google Analytics by default. This is
# Intel's own off switch. It must be set before that import, and this file
# always runs first. Set the variable to 0 yourself to turn it back on.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
