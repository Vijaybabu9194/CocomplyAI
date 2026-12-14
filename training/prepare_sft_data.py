"""Convert prepared Alpaca JSONL splits into prompt-masked MLX ChatML JSONLs.

Reads data/train.jsonl and data/validation.jsonl without modifying them, wraps
each example with SYSTEM_PROMPT, writes data/sft_mlx/{train,valid}.jsonl, and
computes token-length statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from training.config import SYSTEM_PROMPT

LOGGER = logging.getLogger("training.prepare_sft_data")


def format_chat_record(row: dict, system_prompt: str = SYSTEM_PROMPT) -> dict:
    """Convert a single instruction/output record into ChatML messages format."""
    user_msg = str(row["instruction"]).strip()
    extra_input = str(row.get("input", "")).strip()
    if extra_input:
        user_msg = f"{user_msg}\n\n{extra_input}"

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": str(row["output"]).strip()},
        ]
    }


def prepare_sft_chat_files(
    train_jsonl: Path = Path("data/train.jsonl"),
    val_jsonl: Path = Path("data/validation.jsonl"),
    output_dir: Path = Path("data/sft_mlx"),
    system_prompt: str = SYSTEM_PROMPT,
) -> dict:
    """Write train.jsonl and valid.jsonl in MLX ChatDataset format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for src_path, dst_name in ((train_jsonl, "train.jsonl"), (val_jsonl, "valid.jsonl")):
        if not src_path.exists():
            raise FileNotFoundError(f"Prepared dataset file not found: {src_path}")

        rows = [
            json.loads(line)
            for line in src_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dst_path = output_dir / dst_name
        word_lengths = []
        refusal_count = 0

        with dst_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                chat_rec = format_chat_record(row, system_prompt=system_prompt)
                fh.write(json.dumps(chat_rec, ensure_ascii=False) + "\n")
                total_words = sum(len(m["content"].split()) for m in chat_rec["messages"])
                word_lengths.append(total_words)
                if row.get("is_refusal", False):
                    refusal_count += 1

        summary[dst_name] = {
            "count": len(rows),
            "refusal_count": refusal_count,
            "in_scope_count": len(rows) - refusal_count,
            "max_words": max(word_lengths) if word_lengths else 0,
            "avg_words": round(sum(word_lengths) / max(1, len(word_lengths)), 1),
        }

    LOGGER.info("Prepared MLX SFT chat files in %s: %s", output_dir, summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MLX ChatML datasets for SFT.")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/validation.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_mlx"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    stats = prepare_sft_chat_files(args.train_jsonl, args.val_jsonl, args.output_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
