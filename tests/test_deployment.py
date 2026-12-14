"""Unit tests for Component 5 (quantization helpers, refusal history guard, FastAPI endpoints)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from deployment.quantize import dir_size_mb
from deployment.server import ChatResponse, ChatTurn, app, filter_refusal_history, runtime


def test_dir_size_mb(tmp_path: Path) -> None:
    f = tmp_path / "weights.bin"
    f.write_bytes(b"x" * (1024 * 1024))
    assert dir_size_mb(f) == 1.0
    assert dir_size_mb(tmp_path) == 1.0


def test_filter_refusal_history_prevents_refusal_bleed() -> None:
    history = [
        ChatTurn(role="user", content="hello"),
        ChatTurn(role="assistant", content="Hello! I'm CoComply."),
        ChatTurn(role="user", content="Who is Vijay"),
        ChatTurn(role="assistant", content="I cannot answer that because it is outside the scope."),
    ]
    cleaned = filter_refusal_history(history)
    assert len(cleaned) == 2
    assert cleaned[0]["content"] == "hello"
    assert cleaned[1]["content"] == "Hello! I'm CoComply."


def test_fastapi_health_chat_and_ui_offline() -> None:
    fake_resp = ChatResponse(
        answer="CoComply is a compliance and governance platform for banks.",
        backend="llamacpp",
        model="cocomply-q8_0.gguf",
        latency_ms=35.2,
        tokens_generated=12,
    )
    with patch.object(runtime, "startup", return_value=None), patch.object(
        runtime, "shutdown", return_value=None
    ), patch.object(runtime, "generate_chat", return_value=fake_resp):
        runtime.backend = "llamacpp"
        runtime.model_label = "cocomply-q8_0.gguf"
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["offline_mode"] is True

            ui = client.get("/")
            assert ui.status_code == 200
            assert "CoComply Self-Hosted AI Assistant" in ui.text

            chat = client.post("/chat", json={"message": "What is CoComply?"})
            assert chat.status_code == 200
            assert "CoComply" in chat.json()["answer"]


def test_llamacpp_greedy_sampling_disables_repeat_penalty() -> None:
    captured_json: dict = {}

    class DummyResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "OK"}}], "usage": {"completion_tokens": 1}}

    class DummyClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def post(self, url: str, json: dict) -> DummyResp:
            captured_json.update(json)
            return DummyResp()

    runtime.backend = "llamacpp"
    runtime.llama_server_url = "http://127.0.0.1:8081"
    runtime.model_label = "cocomply-q8_0.gguf"
    with patch("deployment.server.httpx.Client", DummyClient):
        out = runtime.generate_chat("who is vijay", [], max_tokens=64, temperature=0.0)
    assert out.answer == "OK"
    assert captured_json["repeat_penalty"] == 1.0
    assert captured_json["top_k"] == 1
    assert captured_json["top_p"] == 1.0
