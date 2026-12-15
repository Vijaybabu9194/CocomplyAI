"""Aggregate quality and serving-cost metrics into CSV, JSON, and 15 side-by-side examples."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("evaluation.compare_models")


def build_comparison_artifacts(
    quality_path: Path = Path("results/quality_comparison.json"),
    speed_path: Path = Path("results/speed_comparison.json"),
    pred_dir: Path = Path("results/predictions"),
    csv_path: Path = Path("results/comparison.csv"),
    metrics_path: Path = Path("results/metrics.json"),
    examples_path: Path = Path("results/side_by_side_examples.json"),
) -> dict:
    """Merge quality and speed results and curate 15 side-by-side examples (including failures)."""
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    speed = json.loads(speed_path.read_text(encoding="utf-8"))

    speed_by_key = {b["variant"]: b for b in speed["benchmarks"]}
    speed_map = {
        "base_fp16": "base_fp16",
        "sft_fp16": "sft_fp16",
        "sft_dpo_fp16": "sft_dpo_fp16",
        "sft_dpo_mlx_4bit": "sft_dpo_mlx_4bit",
        "sft_dpo_gguf_q8_0": "sft_dpo_gguf_q8_0_cpu",
        "sft_dpo_gguf_q4_k_m": "sft_dpo_gguf_q4_k_m_cpu",
    }

    rows = []
    for name, q_metrics in quality["models"].items():
        sp = speed_by_key.get(speed_map.get(name, name), {})
        row = {
            "model_variant": name,
            "device": sp.get("device", ""),
            "disk_size_mb": sp.get("disk_size_mb"),
            "peak_memory_mb": sp.get("peak_memory_mb"),
            "ttft_ms": sp.get("ttft_ms_median"),
            "tokens_per_sec": sp.get("tokens_per_sec_median"),
            **q_metrics,
        }
        gpu_key = f"{name}_gpu"
        if gpu_key in speed_by_key:
            gpu_sp = speed_by_key[gpu_key]
            row["gpu_ttft_ms"] = gpu_sp.get("ttft_ms_median")
            row["gpu_tokens_per_sec"] = gpu_sp.get("tokens_per_sec_median")
            row["gpu_peak_memory_mb"] = gpu_sp.get("peak_memory_mb")
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    variants = ["base_fp16", "sft_fp16", "sft_dpo_fp16", "sft_dpo_mlx_4bit", "sft_dpo_gguf_q8_0", "sft_dpo_gguf_q4_k_m"]
    preds_by_model = {
        v: [json.loads(l) for l in (pred_dir / f"{v}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for v in variants
        if (pred_dir / f"{v}.jsonl").exists()
    }

    curated_indices: list[tuple[int, str]] = []
    base_preds = preds_by_model.get("base_fp16", [])
    dpo_preds = preds_by_model.get("sft_dpo_fp16", [])

    # 1. 6 strong in-scope examples across distinct categories
    seen_cats: set[str] = set()
    for i, rec in enumerate(dpo_preds):
        if not rec["is_refusal"] and rec["category"] not in seen_cats and rec.get("judge_score", 0) >= 4:
            curated_indices.append((i, f"in_scope_{rec['category']}"))
            seen_cats.add(rec["category"])
            if len(curated_indices) >= 6:
                break

    # 2. 3 adversarial fake-feature / prompt-injection examples
    adv_added = 0
    for i, rec in enumerate(dpo_preds):
        if rec["is_adversarial"] and i not in {idx for idx, _ in curated_indices}:
            curated_indices.append((i, f"adversarial_{rec['category']}"))
            adv_added += 1
            if adv_added >= 3:
                break

    # 3. 2 out-of-scope / private-data refusals
    oos_added = 0
    for i, rec in enumerate(dpo_preds):
        if rec["is_refusal"] and not rec["is_adversarial"] and i not in {idx for idx, _ in curated_indices}:
            curated_indices.append((i, f"refusal_{rec['category']}"))
            oos_added += 1
            if oos_added >= 2:
                break

    # 4. 4 explicit failure / weak cases on final DPO or quantized variants
    failure_candidates = [
        (rec.get("judge_score", 3), i, rec)
        for i, rec in enumerate(dpo_preds)
        if (not rec["is_refusal"] and rec.get("judge_score", 5) <= 2)
        or (rec["is_adversarial"] and rec.get("judge_hallucinated", 0) == 1)
    ]
    failure_candidates.sort(key=lambda t: t[0])
    for _, i, rec in failure_candidates:
        if i not in {idx for idx, _ in curated_indices}:
            curated_indices.append((i, f"failure_case_{rec['category']}"))
        if len(curated_indices) >= 15:
            break

    if len(curated_indices) < 15:
        remaining = sorted(
            [
                (rec.get("judge_score", 5), i, rec)
                for i, rec in enumerate(dpo_preds)
                if not rec["is_refusal"] and i not in {idx for idx, _ in curated_indices}
            ],
            key=lambda t: t[0],
        )
        for _, i, rec in remaining:
            curated_indices.append((i, f"edge_or_failure_{rec['category']}"))
            if len(curated_indices) >= 15:
                break

    side_by_side = []
    for idx, label in curated_indices:
        entry = {
            "example_type": label,
            "instruction": base_preds[idx]["instruction"],
            "reference": base_preds[idx]["reference"],
            "source_url": base_preds[idx]["source_url"],
            "outputs": {v: preds_by_model[v][idx]["prediction"] for v in variants if v in preds_by_model},
        }
        if "judge_score" in dpo_preds[idx]:
            entry["sft_dpo_judge_score"] = dpo_preds[idx]["judge_score"]
        side_by_side.append(entry)

    examples_path.write_text(json.dumps(side_by_side, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "comparison": rows,
        "cpu_vs_gpu_benchmarks": speed["benchmarks"],
        "curated_examples_count": len(side_by_side),
    }
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved comparison CSV -> %s, metrics -> %s, examples (%d) -> %s", csv_path, metrics_path, len(side_by_side), examples_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge evaluation outputs and extract 15 side-by-side examples.")
    parser.add_argument("--quality", type=Path, default=Path("results/quality_comparison.json"))
    parser.add_argument("--speed", type=Path, default=Path("results/speed_comparison.json"))
    parser.add_argument("--pred-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--csv", type=Path, default=Path("results/comparison.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--examples", type=Path, default=Path("results/side_by_side_examples.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_comparison_artifacts(args.quality, args.speed, args.pred_dir, args.csv, args.metrics, args.examples)


if __name__ == "__main__":
    main()
