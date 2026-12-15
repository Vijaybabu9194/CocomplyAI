#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

GGUF_PATH="${COCOMPLY_GGUF_PATH:-models/quantized/cocomply-q8_0.gguf}"
PORT="${PORT:-8000}"

if [ ! -f "${GGUF_PATH}" ]; then
  echo "Error: Quantized model not found at ${GGUF_PATH}. Run './deployment/quantize.sh' first." >&2
  exit 1
fi

if [ ! -x ".venv/bin/uvicorn" ]; then
  echo "Error: Virtual environment not found at .venv/. Install dependencies from requirements.txt first." >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export COCOMPLY_BACKEND="${COCOMPLY_BACKEND:-llamacpp}"
export COCOMPLY_GGUF_PATH="${GGUF_PATH}"

echo "Starting CoComply Self-Hosted SLM offline (${COCOMPLY_BACKEND} | ${COCOMPLY_GGUF_PATH}) on http://127.0.0.1:${PORT}"
echo "Web UI: http://127.0.0.1:${PORT}/  |  CLI: .venv/bin/python -m deployment.cli_chat"
exec .venv/bin/uvicorn deployment.server:app --host 127.0.0.1 --port "${PORT}"
