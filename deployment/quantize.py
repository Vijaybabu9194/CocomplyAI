"""Quantize the fused SFT+DPO model to MLX 4-bit and GGUF (F16, Q8_0, Q4_K_M)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys

from deployment.setup_llamacpp import ensure_llamacpp_tools

LOGGER = logging.getLogger("deployment.quantize")


def dir_size_mb(path: Path) -> float:
    """Return size in MB of a single file or directory tree."""
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def quantize_models(
    source_model_dir: Path = Path("models/sft_dpo/merged"),
    output_dir: Path = Path("models/quantized"),
    stats_path: Path = Path("results/quantization_stats.json"),
) -> dict:
    """Export MLX 4-bit and GGUF (F16, Q8_0, Q4_K_M) builds and record disk sizes."""
    if not source_model_dir.exists():
        raise FileNotFoundError(f"Source model directory not found: {source_model_dir}")

    bins = ensure_llamacpp_tools()
    quantize_bin = bins["llama_quantize"]
    converter_script = bins["converter"]
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. MLX 4-bit build
    mlx_4bit_dir = output_dir / "mlx-4bit"
    if mlx_4bit_dir.exists():
        shutil.rmtree(mlx_4bit_dir)
    LOGGER.info("Converting %s -> MLX 4-bit (%s)...", source_model_dir, mlx_4bit_dir)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            str(source_model_dir),
            "--mlx-path",
            str(mlx_4bit_dir),
            "-q",
            "--q-bits",
            "4",
        ],
        check=True,
    )

    # 2. HuggingFace -> GGUF F16
    gguf_f16 = output_dir / "cocomply-f16.gguf"
    LOGGER.info("Converting %s -> GGUF F16 (%s)...", source_model_dir, gguf_f16)
    subprocess.run(
        [
            sys.executable,
            converter_script,
            str(source_model_dir),
            "--outfile",
            str(gguf_f16),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    # 3. GGUF Q8_0 & Q4_K_M
    gguf_q8 = output_dir / "cocomply-q8_0.gguf"
    gguf_q4 = output_dir / "cocomply-q4_k_m.gguf"
    for qtype, target in (("Q8_0", gguf_q8), ("Q4_K_M", gguf_q4)):
        LOGGER.info("Quantizing %s -> %s (%s)...", gguf_f16.name, target.name, qtype)
        subprocess.run([quantize_bin, str(gguf_f16), str(target), qtype], check=True)

    fp16_mb = dir_size_mb(source_model_dir)
    mlx_mb = dir_size_mb(mlx_4bit_dir)
    q8_mb = dir_size_mb(gguf_q8)
    q4_mb = dir_size_mb(gguf_q4)

    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_model_dir": str(source_model_dir),
        "artifacts": {
            "fp16_merged_mb": fp16_mb,
            "mlx_4bit_mb": mlx_mb,
            "gguf_f16_mb": dir_size_mb(gguf_f16),
            "gguf_q8_0_mb": q8_mb,
            "gguf_q4_k_m_mb": q4_mb,
        },
        "compression_vs_fp16": {
            "mlx_4bit_ratio": round(fp16_mb / max(0.01, mlx_mb), 2),
            "gguf_q8_0_ratio": round(fp16_mb / max(0.01, q8_mb), 2),
            "gguf_q4_k_m_ratio": round(fp16_mb / max(0.01, q4_mb), 2),
        },
        "paths": {
            "mlx_4bit": str(mlx_4bit_dir),
            "gguf_f16": str(gguf_f16),
            "gguf_q8_0": str(gguf_q8),
            "gguf_q4_k_m": str(gguf_q4),
        },
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    LOGGER.info("Quantization complete -> %s", stats_path)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Quantize CoComply SLM to MLX 4-bit and GGUF.")
    parser.add_argument("--source", type=Path, default=Path("models/sft_dpo/merged"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/quantized"))
    parser.add_argument("--stats-path", type=Path, default=Path("results/quantization_stats.json"))
    args = parser.parse_args()
    stats = quantize_models(args.source, args.output_dir, args.stats_path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
