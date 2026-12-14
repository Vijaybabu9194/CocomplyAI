"""Centralized configuration for CoComply SLM training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL_LICENSE = "Apache-2.0"

SYSTEM_PROMPT = (
    "You are the CoComply AI Assistant, a self-hosted compliance and governance "
    "expert. Answer questions accurately and concisely using documented CoComply "
    "platform capabilities and terminology. If a question asks about undocumented "
    "features, private customer data, or topics outside CoComply's public "
    "documentation, clearly state that you do not have that information."
)


@dataclass(frozen=True)
class SFTConfig:
    """Hyperparameters and paths for Component 3 LoRA SFT."""

    base_model_id: str = BASE_MODEL_ID
    base_model_dir: Path = Path("models/base")
    train_jsonl: Path = Path("data/train.jsonl")
    val_jsonl: Path = Path("data/validation.jsonl")
    mlx_data_dir: Path = Path("data/sft_mlx")
    adapter_dir: Path = Path("models/sft/adapter")
    merged_dir: Path = Path("models/sft/merged")
    metrics_path: Path = Path("results/sft_metrics.json")

    # LoRA hyperparameters
    lora_rank: int = 16
    lora_scale: float = 2.0
    lora_dropout: float = 0.05
    num_layers: int = 24

    # Optimization hyperparameters (tuned for 0.5B quality + M1 8GB Metal watchdog safety)
    batch_size: int = 2
    grad_accumulation_steps: int = 2
    clear_cache_threshold: int = 1
    iters: int = 600
    learning_rate: float = 5e-5
    warmup_steps: int = 50
    max_seq_length: int = 768
    steps_per_eval: int = 100
    steps_per_report: int = 25
    save_every: int = 100
    seed: int = 42


@dataclass(frozen=True)
class DPOConfig:
    """Hyperparameters and paths for Component 4 Direct Preference Optimization."""

    sft_model_dir: Path = Path("models/sft/merged")
    train_jsonl: Path = Path("data/train.jsonl")
    val_jsonl: Path = Path("data/validation.jsonl")
    test_jsonl: Path = Path("data/test.jsonl")
    preferences_path: Path = Path("data/preferences.jsonl")
    preferences_stats_path: Path = Path("data/preferences_stats.json")
    adapter_dir: Path = Path("models/sft_dpo/adapter")
    merged_dir: Path = Path("models/sft_dpo/merged")
    metrics_path: Path = Path("results/dpo_metrics.json")

    # LoRA & DPO hyperparameters
    lora_rank: int = 16
    lora_scale: float = 2.0
    lora_dropout: float = 0.05
    num_layers: int = 24
    beta: float = 0.3
    sft_reg: float = 0.15
    epochs: int = 1
    learning_rate: float = 1.5e-5
    grad_accumulation_steps: int = 6
    max_seq_length: int = 640
    eval_every: int = 5
    seed: int = 42
