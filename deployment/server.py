"""Self-hosted offline FastAPI server for the quantized CoComply SLM."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import httpx
from pydantic import BaseModel, Field

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

LOGGER = logging.getLogger("deployment.server")

SYSTEM_PROMPT = (
    "You are the CoComply AI Assistant, a self-hosted compliance and governance "
    "expert. Answer questions accurately and concisely using documented CoComply "
    "platform capabilities and terminology. If a question asks about undocumented "
    "features, private customer data, or topics outside CoComply's public "
    "documentation, clearly state that you do not have that information."
)

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

REFUSAL_MARKERS = (
    "do not have",
    "don't have",
    "outside the scope",
    "outside my scope",
    "cannot answer",
    "cannot assist",
    "cannot confirm",
    "cannot provide",
)


def find_llama_server_binary() -> str | None:
    """Locate llama-server on PATH or inside tools/llama.cpp/."""
    on_path = shutil.which("llama-server")
    if on_path:
        return on_path
    for cand in sorted(Path("tools/llama.cpp").glob("*/llama-server")):
        if cand.is_file():
            return str(cand)
    return None


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)
    max_tokens: int = Field(default=220, ge=16, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


class ChatResponse(BaseModel):
    answer: str
    backend: str
    model: str
    latency_ms: float
    tokens_generated: int | None = None


def filter_refusal_history(history: list[ChatTurn]) -> list[dict[str, str]]:
    """Drop prior refused turns from chat history to prevent 0.5B refusal bleed."""
    cleaned: list[dict[str, str]] = []
    pending_user: str | None = None

    for turn in history[-8:]:
        role = turn.role
        text = turn.content.strip()
        if not text:
            continue
        if role == "user":
            if pending_user is not None:
                cleaned.append({"role": "user", "content": pending_user})
            pending_user = text
        elif role == "assistant":
            low = text.lower()
            if any(m in low for m in REFUSAL_MARKERS):
                pending_user = None
            else:
                if pending_user is not None:
                    cleaned.append({"role": "user", "content": pending_user})
                    pending_user = None
                cleaned.append({"role": "assistant", "content": text})
    if pending_user is not None:
        cleaned.append({"role": "user", "content": pending_user})
    return cleaned


class LocalModelRuntime:
    """Manages local offline inference via llama.cpp (GGUF) or MLX 4-bit."""

    def __init__(self) -> None:
        self.backend = os.environ.get("COCOMPLY_BACKEND", "auto").lower()
        self.gguf_path = Path(os.environ.get("COCOMPLY_GGUF_PATH", "models/quantized/cocomply-q8_0.gguf"))
        self.mlx_path = Path(os.environ.get("COCOMPLY_MLX_PATH", "models/quantized/mlx-4bit"))
        self.llama_server_url = os.environ.get("LLAMA_SERVER_URL", "").strip()
        self.llama_proc: subprocess.Popen | None = None
        self.mlx_model: Any = None
        self.mlx_tokenizer: Any = None
        self.model_label = ""

    def startup(self) -> None:
        llama_bin = find_llama_server_binary()
        if self.backend == "auto":
            if self.llama_server_url or (self.gguf_path.exists() and llama_bin):
                self.backend = "llamacpp"
            elif self.mlx_path.exists():
                self.backend = "mlx"
            else:
                self.backend = "llamacpp"

        if self.backend == "llamacpp":
            if not self.llama_server_url:
                if not self.gguf_path.exists():
                    raise RuntimeError(f"GGUF model not found at {self.gguf_path}")
                if not llama_bin:
                    raise RuntimeError("llama-server binary not found on PATH or tools/llama.cpp")
                port = os.environ.get("LLAMA_SERVER_PORT", "8081")
                n_gpu_layers = os.environ.get("LLAMA_NGL", "0")
                cmd = [
                    llama_bin,
                    "-m",
                    str(self.gguf_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    port,
                    "-c",
                    "2048",
                    "-ngl",
                    n_gpu_layers,
                ]
                LOGGER.info("Starting local llama-server: %s", " ".join(cmd))
                self.llama_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.llama_server_url = f"http://127.0.0.1:{port}"
                self._wait_for_llama_server()
            self.model_label = self.gguf_path.name
        elif self.backend == "mlx":
            from mlx_lm import load

            if not self.mlx_path.exists():
                raise RuntimeError(f"MLX quantized model not found at {self.mlx_path}")
            self.mlx_model, self.mlx_tokenizer = load(str(self.mlx_path))
            self.model_label = str(self.mlx_path)
        else:
            raise ValueError(f"Unsupported COCOMPLY_BACKEND: {self.backend}")

    def _wait_for_llama_server(self, timeout_s: float = 45.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with httpx.Client(trust_env=False, timeout=2.0) as client:
                    resp = client.get(f"{self.llama_server_url}/health")
                if resp.status_code == 200:
                    return
            except httpx.RequestError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server did not become ready within {timeout_s}s")

    def shutdown(self) -> None:
        if self.llama_proc is not None and self.llama_proc.poll() is None:
            self.llama_proc.terminate()
            try:
                self.llama_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.llama_proc.kill()

    def generate_chat(
        self,
        message: str,
        history: list[ChatTurn],
        max_tokens: int,
        temperature: float,
    ) -> ChatResponse:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(filter_refusal_history(history))
        messages.append({"role": "user", "content": message.strip()})

        t0 = time.perf_counter()
        if self.backend == "llamacpp":
            payload: dict[str, Any] = {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "repeat_penalty": 1.0,
                "stream": False,
            }
            if temperature == 0.0:
                payload["top_k"] = 1
                payload["top_p"] = 1.0
            with httpx.Client(trust_env=False, timeout=120.0) as client:
                resp = client.post(
                    f"{self.llama_server_url}/v1/chat/completions",
                    json=payload,
                )
            resp.raise_for_status()
            data = resp.json()
            answer = data["choices"][0]["message"]["content"].strip()
            tok_count = data.get("usage", {}).get("completion_tokens")
        else:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_sampler

            prompt = self.mlx_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            sampler = make_sampler(temp=temperature)
            answer = generate(
                self.mlx_model,
                self.mlx_tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            ).strip()
            tok_count = len(self.mlx_tokenizer.encode(answer, add_special_tokens=False))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ChatResponse(
            answer=answer,
            backend=self.backend,
            model=self.model_label,
            latency_ms=latency_ms,
            tokens_generated=tok_count,
        )


runtime = LocalModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.startup()
    try:
        yield
    finally:
        runtime.shutdown()


app = FastAPI(title="CoComply Self-Hosted SLM API", version="1.0.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def web_ui() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        return HTMLResponse("<h1>CoComply SLM API</h1><p>POST /chat with {\"message\": \"...\"}</p>")
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": runtime.backend,
        "model": runtime.model_label,
        "offline_mode": True,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        return runtime.generate_chat(
            message=req.message,
            history=req.history,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        LOGGER.exception("Inference failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
