#!/usr/bin/env bash
set -euo pipefail

# One-command quantization & optional local offline server startup.
# Usage:
#   ./deployment/quantize.sh            # quantize only
#   ./deployment/quantize.sh --serve    # quantize + start FastAPI server on :8000

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
"${PYTHON_BIN}" -m deployment.quantize

if [[ "${1:-}" == "--serve" ]]; then
  echo "Starting offline FastAPI server at http://127.0.0.1:8000 ..."
  exec "${PYTHON_BIN%:python}uvicorn" deployment.server:app --host 127.0.0.1 --port 8000
fi
