"""Unit tests for Component 3 (config, ChatML conversion, and checkpoint selection)."""

from __future__ import annotations

import json
from pathlib import Path

from training.config import BASE_MODEL_ID, SYSTEM_PROMPT, SFTConfig
from training.prepare_sft_data import format_chat_record, prepare_sft_chat_files
from training.train_sft import select_best_checkpoint


def test_config_and_chat_formatting(tmp_path: Path) -> None:
    cfg = SFTConfig()
    assert cfg.base_model_id == BASE_MODEL_ID
    assert cfg.lora_rank == 16

    rec = format_chat_record({"instruction": "What is CoComply?", "input": "", "output": "A governance platform."})
    assert rec["messages"][0]["content"] == SYSTEM_PROMPT
    assert rec["messages"][1]["content"] == "What is CoComply?"
    assert rec["messages"][2]["content"] == "A governance platform."

    train_src = tmp_path / "train.jsonl"
    val_src = tmp_path / "val.jsonl"
    train_src.write_text(json.dumps({"instruction": "Q1", "input": "", "output": "A1"}) + "\n", encoding="utf-8")
    val_src.write_text(json.dumps({"instruction": "Q2", "input": "", "output": "A2", "is_refusal": True}) + "\n", encoding="utf-8")

    stats = prepare_sft_chat_files(train_src, val_src, tmp_path / "out")
    assert stats["train.jsonl"]["count"] == 1
    assert stats["valid.jsonl"]["refusal_count"] == 1


def test_select_best_checkpoint_ignores_step_zero(tmp_path: Path) -> None:
    for step in (50, 100, 150, 200):
        (tmp_path / f"{step:07d}_adapters.safetensors").write_text("stub", encoding="utf-8")

    val_history = [
        {"iteration": 0, "val_loss": 3.8},
        {"iteration": 49, "val_loss": 2.6},
        {"iteration": 99, "val_loss": 2.35},
        {"iteration": 149, "val_loss": 2.31},
        {"iteration": 199, "val_loss": 2.48},
    ]
    chosen, step, loss = select_best_checkpoint(tmp_path, val_history)
    assert step == 150
    assert loss == 2.31
    assert chosen.name == "0000150_adapters.safetensors"
