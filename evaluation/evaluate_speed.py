"""Benchmark disk size, inference RAM/VRAM, TTFT, and tokens/sec on CPU and GPU.

Measures:
  - Apple M1 GPU (Metal / MLX): base_fp16, sft_fp16, sft_dpo_fp16, sft_dpo_mlx_4bit
  - Apple M1 GPU (llama.cpp Metal -ngl 99): sft_dpo_gguf_q8_0_gpu, sft_dpo_gguf_q4_k_m_gpu
  - Apple M1 CPU (llama.cpp -ngl 0): sft_dpo_gguf_f16_cpu, sft_dpo_gguf_q8_0_cpu, sft_dpo_gguf_q4_k_m_cpu
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import statistics
import subprocess
import time

import httpx

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from deployment.quantize import dir_size_mb
from deployment.server import find_llama_server_binary
from training.config import SYSTEM_PROMPT

LOGGER = logging.getLogger("evaluation.evaluate_speed")

BENCHMARK_PROMPTS = [
    "What is CoComply?",
    "How does CoComply's Evidence Vault support regulatory audits?",
    "What are the primary responsibilities of the Risk / Compliance team in Module 4 — Assurance & Audit?",
    "What is Asset Certification in CoComply?",
    "How does Agent Coco assist data stewards and compliance teams?",
]


def get_process_rss_mb(pid: int) -> float:
    """Read resident set size (MB) for a subprocess on macOS/Linux via ps."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 1)
    except Exception:
        return 0.0


def benchmark_mlx_model(
    name: str,
    model_path: Path,
    max_tokens: int = 80,
) -> dict:
    """Measure disk size, Metal peak memory, TTFT (ms), and decode tok/s via stream_generate."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.reset_peak_memory()
    model, tokenizer = load(str(model_path))
    sampler = make_sampler(temp=0.0)

    def run_once(user_q: str) -> tuple[float, float, int]:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        t_start = time.perf_counter()
        ttft_ms = None
        last_resp = None
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t_start) * 1000.0
            last_resp = resp
        gen_tps = float(last_resp.generation_tps) if last_resp else 0.0
        gen_toks = int(last_resp.generation_tokens) if last_resp else 0
        return ttft_ms or 0.0, gen_tps, gen_toks

    run_once("What is CoComply?")

    ttfts, tps_list = [], []
    for q in BENCHMARK_PROMPTS:
        ttft, tps, _ = run_once(q)
        ttfts.append(ttft)
        tps_list.append(tps)

    peak_mem_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
    del model, tokenizer
    mx.clear_cache()

    return {
        "variant": name,
        "device": "Apple M1 GPU (Metal / MLX)",
        "disk_size_mb": dir_size_mb(model_path),
        "peak_memory_mb": peak_mem_mb,
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "tokens_per_sec_median": round(statistics.median(tps_list), 2),
    }


def benchmark_llamacpp_model(
    name: str,
    gguf_path: Path,
    n_gpu_layers: int,
    device_label: str,
    port: int,
    max_tokens: int = 80,
) -> dict:
    """Measure disk size, RSS memory, streaming SSE TTFT (ms), and decode tok/s on llama-server."""
    llama_bin = find_llama_server_binary()
    if not llama_bin:
        raise RuntimeError("llama-server binary not found")

    cmd = [
        llama_bin,
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "2048",
        "-ngl",
        str(n_gpu_layers),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ttfts: list[float] = []
    tps_list: list[float] = []
    peak_rss = 0.0

    try:
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            for _ in range(60):
                try:
                    if client.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"llama-server failed to start for {name}")

            def stream_once(user_q: str) -> tuple[float, float]:
                t_start = time.perf_counter()
                first_tok_t = None
                gen_toks = 0
                payload = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_q},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                    "stream": True,
                }
                with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                        if delta:
                            if first_tok_t is None:
                                first_tok_t = time.perf_counter()
                            gen_toks += 1
                t_end = time.perf_counter()
                ttft_ms = ((first_tok_t or t_end) - t_start) * 1000.0
                decode_s = max(1e-4, t_end - (first_tok_t or t_start))
                return ttft_ms, gen_toks / decode_s

            stream_once("What is CoComply?")
            peak_rss = max(peak_rss, get_process_rss_mb(proc.pid))

            for q in BENCHMARK_PROMPTS:
                ttft, tps = stream_once(q)
                ttfts.append(ttft)
                tps_list.append(tps)
                peak_rss = max(peak_rss, get_process_rss_mb(proc.pid))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return {
        "variant": name,
        "device": device_label,
        "disk_size_mb": dir_size_mb(gguf_path),
        "peak_memory_mb": peak_rss,
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "tokens_per_sec_median": round(statistics.median(tps_list), 2),
    }


def run_speed_benchmarks(output_path: Path = Path("results/speed_comparison.json")) -> dict:
    """Run CPU and GPU speed/memory benchmarks across all precision variants."""
    results: list[dict] = []

    for name, path in (
        ("base_fp16", Path("models/base")),
        ("sft_fp16", Path("models/sft/merged")),
        ("sft_dpo_fp16", Path("models/sft_dpo/merged")),
        ("sft_dpo_mlx_4bit", Path("models/quantized/mlx-4bit")),
    ):
        LOGGER.info("Benchmarking MLX GPU: %s ...", name)
        results.append(benchmark_mlx_model(name, path))

    gguf_specs = [
        ("sft_dpo_gguf_f16_cpu", Path("models/quantized/cocomply-f16.gguf"), 0, "Apple M1 CPU (llama.cpp -ngl 0)", 8091),
        ("sft_dpo_gguf_q8_0_cpu", Path("models/quantized/cocomply-q8_0.gguf"), 0, "Apple M1 CPU (llama.cpp -ngl 0)", 8092),
        ("sft_dpo_gguf_q8_0_gpu", Path("models/quantized/cocomply-q8_0.gguf"), 99, "Apple M1 GPU (llama.cpp Metal -ngl 99)", 8093),
        ("sft_dpo_gguf_q4_k_m_cpu", Path("models/quantized/cocomply-q4_k_m.gguf"), 0, "Apple M1 CPU (llama.cpp -ngl 0)", 8094),
        ("sft_dpo_gguf_q4_k_m_gpu", Path("models/quantized/cocomply-q4_k_m.gguf"), 99, "Apple M1 GPU (llama.cpp Metal -ngl 99)", 8095),
    ]
    for name, gpath, ngl, label, port in gguf_specs:
        LOGGER.info("Benchmarking %s (%s) ...", name, label)
        results.append(benchmark_llamacpp_model(name, gpath, ngl, label, port))

    payload = {
        "benchmarked_at": datetime.now(timezone.utc).isoformat(),
        "hardware": "Apple M1 (8 cores: 4P+4E, 8 GB Unified Memory)",
        "prompts_count": len(BENCHMARK_PROMPTS),
        "benchmarks": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Speed benchmarks saved -> %s", output_path)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU & GPU inference cost across CoComply models.")
    parser.add_argument("--output", type=Path, default=Path("results/speed_comparison.json"))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    payload = run_speed_benchmarks(output_path=args.output)
    print(json.dumps(payload["benchmarks"], indent=2))


if __name__ == "__main__":
    main()
