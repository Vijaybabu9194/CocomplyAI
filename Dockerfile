# Multi-stage offline-ready Dockerfile for the CoComply Self-Hosted SLM
FROM debian:bookworm-slim AS llama-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git . \
    && cmake -B build -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
    && cmake --build build --target llama-server -j"$(nproc)"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    COCOMPLY_BACKEND=llamacpp \
    COCOMPLY_GGUF_PATH=/app/models/quantized/cocomply-q8_0.gguf \
    LLAMA_NGL=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=llama-builder /build/build/bin/llama-server /usr/local/bin/llama-server
COPY deployment/requirements-serve.txt /app/deployment/requirements-serve.txt
RUN pip install --no-cache-dir -r /app/deployment/requirements-serve.txt

COPY deployment /app/deployment
COPY models/quantized/cocomply-q8_0.gguf /app/models/quantized/cocomply-q8_0.gguf

EXPOSE 8000

CMD ["uvicorn", "deployment.server:app", "--host", "0.0.0.0", "--port", "8000"]
