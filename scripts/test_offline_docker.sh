#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${1:-cocomply-slm:offline}"

if [ ! -f "models/quantized/cocomply-q8_0.gguf" ]; then
  echo "Error: models/quantized/cocomply-q8_0.gguf not found. Run ./deployment/quantize.sh first." >&2
  exit 1
fi

docker build -t "${IMAGE_NAME}" .
echo "Starting offline container (--network none) on http://127.0.0.1:8000 ..."
docker run --rm --network none -p 8000:8000 "${IMAGE_NAME}"
