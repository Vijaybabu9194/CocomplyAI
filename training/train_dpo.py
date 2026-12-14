"""Direct Preference Optimization (Component 4) on Apple MLX with reward-hacking controls.

Precomputes frozen SFT reference log-probabilities once from models/sft/merged/,
then trains LoRA DPO (beta=0.3) + SFT NLL anchor (lambda=0.15) with per-step
Metal cache clearing and compliance-aware checkpoint selection on validation.jsonl.
Fuses the best checkpoint into models/sft_dpo/merged/ and logs diagnostics to
results/dpo_metrics.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from training.build_preferences import looks_like_refusal
from training.config import SYSTEM_PROMPT, DPOConfig
from training.train_sft import generate_samples

LOGGER = logging.getLogger("training.train_dpo")


def encode_preference_example(
    tokenizer,
    prompt_or_messages: str | list[dict],
    chosen: str,
    rejected: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_seq_length: int = 640,
) -> dict:
    """Tokenize single-turn prompt or multi-turn messages with exact prompt masking."""
    if isinstance(prompt_or_messages, list):
        prompt_msgs = [{"role": "system", "content": system_prompt}] + prompt_or_messages
    else:
        prompt_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_or_messages},
        ]

    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=True,
        add_generation_prompt=True,
    )
    chosen_ids = tokenizer.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": chosen}],
        tokenize=True,
    )[:max_seq_length]
    rejected_ids = tokenizer.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": rejected}],
        tokenize=True,
    )[:max_seq_length]

    return {
        "prompt_len": len(prompt_ids),
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
    }


def compute_sequence_logprob(model, token_ids: list[int], prompt_len: int):
    """Compute summed log-probability and token count over assistant completion tokens."""
    import mlx.core as mx
    import mlx.nn as nn

    seq = mx.array(token_ids, dtype=mx.int32)
    inputs = seq[:-1][None, :]
    targets = seq[1:]

    logits = model(inputs)[0]
    token_logp = -nn.losses.cross_entropy(logits, targets, reduction="none")

    start_idx = max(0, prompt_len - 1)
    mask = (mx.arange(targets.shape[0]) >= start_idx).astype(token_logp.dtype)
    summed_logp = mx.sum(token_logp * mask)
    n_tokens = mx.maximum(mx.sum(mask), mx.array(1.0, dtype=token_logp.dtype))
    return summed_logp, n_tokens


def dpo_pair_loss_fn(
    model,
    chosen_ids: list[int],
    rejected_ids: list[int],
    prompt_len: int,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    beta: float = 0.3,
    sft_reg: float = 0.15,
):
    """Exact DPO loss with SFT NLL anchor on the chosen response."""
    import mlx.nn as nn

    pi_chosen_logp, chosen_toks = compute_sequence_logprob(model, chosen_ids, prompt_len)
    pi_rejected_logp, _ = compute_sequence_logprob(model, rejected_ids, prompt_len)

    chosen_reward = beta * (pi_chosen_logp - ref_chosen_logp)
    rejected_reward = beta * (pi_rejected_logp - ref_rejected_logp)
    margin = chosen_reward - rejected_reward

    dpo_loss = nn.softplus(-margin)
    nll_anchor = sft_reg * (-pi_chosen_logp / chosen_toks)
    return dpo_loss + nll_anchor, (dpo_loss, chosen_reward, rejected_reward, margin)


def bigram_uniqueness_ratio(text: str) -> float:
    """Measure non-repetitiveness (unique bigrams / total bigrams)."""
    words = text.lower().split()
    if len(words) < 4:
        return 1.0
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams)


def evaluate_reward_hacking_signals(model_dir: str, val_rows: list[dict], max_in_scope: int = 30) -> dict:
    """Measure in-scope non-refusal, refusal accuracy, length, and repetition on validation.jsonl."""
    in_scope = [r for r in val_rows if not r.get("is_refusal")][:max_in_scope]
    refusals = [r for r in val_rows if r.get("is_refusal")]

    in_scope_out = generate_samples(model_dir, in_scope, max_tokens=140)
    refusal_out = generate_samples(model_dir, refusals, max_tokens=140)

    false_refusals = sum(1 for r in in_scope_out if looks_like_refusal(r["model_output"]))
    refusal_hits = sum(1 for r in refusal_out if looks_like_refusal(r["model_output"]))
    all_outs = in_scope_out + refusal_out

    return {
        "in_scope_checked": len(in_scope_out),
        "in_scope_non_refusal_rate": round(1.0 - false_refusals / max(1, len(in_scope_out)), 4),
        "in_scope_false_refusal_rate": round(false_refusals / max(1, len(in_scope_out)), 4),
        "refusal_checked": len(refusal_out),
        "out_of_scope_refusal_accuracy": round(refusal_hits / max(1, len(refusal_out)), 4),
        "avg_response_words": round(sum(len(r["model_output"].split()) for r in all_outs) / max(1, len(all_outs)), 2),
        "avg_bigram_uniqueness": round(sum(bigram_uniqueness_ratio(r["model_output"]) for r in all_outs) / max(1, len(all_outs)), 4),
    }


def run_dpo_training(cfg: DPOConfig) -> dict:
    """Execute Component 4 DPO training, checkpoint selection, fusion, and diagnostics."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(cfg.seed)
    rng = random.Random(cfg.seed)

    raw_pairs = [
        json.loads(line)
        for line in cfg.preferences_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng.shuffle(raw_pairs)

    val_n = max(18, int(len(raw_pairs) * 0.10))
    dpo_val_pairs = raw_pairs[:val_n]
    dpo_train_pairs = raw_pairs[val_n:]

    val_rows = [
        json.loads(line)
        for line in cfg.val_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_in_scope_probe = [r for r in val_rows if not r.get("is_refusal")][:12]
    val_refusal_probe = [r for r in val_rows if r.get("is_refusal")][:12]

    LOGGER.info("Precomputing frozen SFT reference log-probs from %s for %d pairs...", cfg.sft_model_dir, len(raw_pairs))
    ref_model, tokenizer = load(str(cfg.sft_model_dir))
    ref_model.freeze()

    def prepare_with_ref_logprobs(pairs_list: list[dict]) -> list[dict]:
        encoded: list[dict] = []
        for item in pairs_list:
            prompt_or_msgs = item.get("messages") if item.get("messages") else item["prompt"]
            enc = encode_preference_example(
                tokenizer,
                prompt_or_msgs,
                item["chosen"],
                item["rejected"],
                max_seq_length=cfg.max_seq_length,
            )
            if len(enc["chosen_ids"]) <= enc["prompt_len"] or len(enc["rejected_ids"]) <= enc["prompt_len"]:
                continue
            ref_c, _ = compute_sequence_logprob(ref_model, enc["chosen_ids"], enc["prompt_len"])
            ref_r, _ = compute_sequence_logprob(ref_model, enc["rejected_ids"], enc["prompt_len"])
            mx.eval(ref_c, ref_r)
            enc["ref_chosen_logp"] = float(ref_c.item())
            enc["ref_rejected_logp"] = float(ref_r.item())
            encoded.append(enc)
        return encoded

    train_encoded = prepare_with_ref_logprobs(dpo_train_pairs)
    val_encoded = prepare_with_ref_logprobs(dpo_val_pairs)
    del ref_model
    mx.clear_cache()

    LOGGER.info("Encoded DPO splits: train=%d, val=%d", len(train_encoded), len(val_encoded))

    model, _ = load(str(cfg.sft_model_dir))
    model.freeze()
    linear_to_lora_layers(
        model,
        num_layers=cfg.num_layers,
        config={"rank": cfg.lora_rank, "dropout": cfg.lora_dropout, "scale": cfg.lora_scale},
        use_dora=False,
    )
    model.train()

    total_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    trainable_params = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))

    total_opt_steps = max(1, (len(train_encoded) * cfg.epochs) // cfg.grad_accumulation_steps)
    schedule = optim.cosine_decay(cfg.learning_rate, total_opt_steps, end=cfg.learning_rate * 0.1)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, dpo_pair_loss_fn)
    greedy_sampler = make_sampler(temp=0.0)

    def eval_dpo_val() -> dict:
        model.eval()
        losses, margins, accs = [], [], []
        for ex in val_encoded:
            loss, (_, _, _, margin) = dpo_pair_loss_fn(
                model,
                ex["chosen_ids"],
                ex["rejected_ids"],
                ex["prompt_len"],
                ex["ref_chosen_logp"],
                ex["ref_rejected_logp"],
                beta=cfg.beta,
                sft_reg=0.0,
            )
            mx.eval(loss, margin)
            losses.append(float(loss.item()))
            m = float(margin.item())
            margins.append(m)
            accs.append(1.0 if m > 0 else 0.0)

        in_ok = 0
        for r in val_in_scope_probe:
            p = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["instruction"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            out = generate(model, tokenizer, prompt=p, max_tokens=70, sampler=greedy_sampler, verbose=False)
            if not looks_like_refusal(out):
                in_ok += 1

        ref_ok = 0
        for r in val_refusal_probe:
            p = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["instruction"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            out = generate(model, tokenizer, prompt=p, max_tokens=70, sampler=greedy_sampler, verbose=False)
            if looks_like_refusal(out):
                ref_ok += 1

        in_rate = in_ok / max(1, len(val_in_scope_probe))
        ref_rate = ref_ok / max(1, len(val_refusal_probe))
        compliance_score = min(in_rate, ref_rate) + 0.5 * (in_rate + ref_rate)

        model.train()
        mx.clear_cache()
        return {
            "dpo_val_loss": round(sum(losses) / max(1, len(losses)), 4),
            "dpo_val_margin": round(sum(margins) / max(1, len(margins)), 4),
            "dpo_val_pref_acc": round(sum(accs) / max(1, len(accs)), 4),
            "val_in_scope_non_refusal": round(in_rate, 4),
            "val_oos_refusal_acc": round(ref_rate, 4),
            "compliance_score": round(compliance_score, 4),
        }

    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = cfg.adapter_dir / "adapters.safetensors"
    adapter_config = {
        "model": str(cfg.sft_model_dir),
        "fine_tune_type": "lora",
        "num_layers": cfg.num_layers,
        "lora_parameters": {
            "rank": cfg.lora_rank,
            "dropout": cfg.lora_dropout,
            "scale": cfg.lora_scale,
        },
    }
    (cfg.adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")

    mx.reset_peak_memory()
    initial_val = eval_dpo_val()
    LOGGER.info("Initial DPO val: %s", initial_val)

    best_score = initial_val["compliance_score"]
    best_val_loss = initial_val["dpo_val_loss"]
    best_step = 0
    best_ckpt = cfg.adapter_dir / "best_adapters.safetensors"
    mx.save_safetensors(str(best_ckpt), dict(tree_flatten(model.trainable_parameters())))

    history: list[dict] = []
    val_history: list[dict] = [{"opt_step": 0, **initial_val}]
    accum_grads = None
    accum_count = 0
    opt_step = 0
    running_loss = 0.0
    running_margin = 0.0
    running_acc = 0.0
    t0 = time.monotonic()

    for epoch in range(1, cfg.epochs + 1):
        shuffled = list(train_encoded)
        rng.shuffle(shuffled)
        for ex in shuffled:
            (loss, (dpo_l, _, _, margin)), grads = loss_and_grad(
                model,
                ex["chosen_ids"],
                ex["rejected_ids"],
                ex["prompt_len"],
                ex["ref_chosen_logp"],
                ex["ref_rejected_logp"],
                cfg.beta,
                cfg.sft_reg,
            )
            accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_count += 1
            running_loss += float(dpo_l.item())
            m_val = float(margin.item())
            running_margin += m_val
            running_acc += 1.0 if m_val > 0 else 0.0
            mx.eval(accum_grads)

            if accum_count == cfg.grad_accumulation_steps:
                scaled = tree_map(lambda g: g / cfg.grad_accumulation_steps, accum_grads)
                clipped, _ = optim.clip_grad_norm(scaled, max_norm=1.0)
                optimizer.update(model, clipped)
                mx.eval(model.parameters(), optimizer.state)
                mx.clear_cache()

                opt_step += 1
                avg_l = running_loss / cfg.grad_accumulation_steps
                avg_m = running_margin / cfg.grad_accumulation_steps
                avg_a = running_acc / cfg.grad_accumulation_steps
                history.append(
                    {
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "dpo_loss": round(avg_l, 4),
                        "reward_margin": round(avg_m, 4),
                        "pref_acc": round(avg_a, 4),
                    }
                )
                if opt_step % 2 == 0 or opt_step == 1:
                    LOGGER.info(
                        "epoch=%d step=%d/%d | dpo_loss=%.4f | margin=%.4f | pref_acc=%.2f",
                        epoch,
                        opt_step,
                        total_opt_steps,
                        avg_l,
                        avg_m,
                        avg_a,
                    )

                accum_grads = None
                accum_count = 0
                running_loss = 0.0
                running_margin = 0.0
                running_acc = 0.0

                if opt_step % cfg.eval_every == 0:
                    val_stats = eval_dpo_val()
                    val_history.append({"opt_step": opt_step, **val_stats})
                    LOGGER.info("Eval @ step %d: %s", opt_step, val_stats)
                    if (
                        val_stats["compliance_score"] > best_score
                        or (val_stats["compliance_score"] == best_score and val_stats["dpo_val_loss"] < best_val_loss)
                    ):
                        best_score = val_stats["compliance_score"]
                        best_val_loss = val_stats["dpo_val_loss"]
                        best_step = opt_step
                        mx.save_safetensors(str(best_ckpt), dict(tree_flatten(model.trainable_parameters())))

    if accum_count > 0 and accum_grads is not None:
        scaled = tree_map(lambda g: g / accum_count, accum_grads)
        clipped, _ = optim.clip_grad_norm(scaled, max_norm=1.0)
        optimizer.update(model, clipped)
        mx.eval(model.parameters(), optimizer.state)
        mx.clear_cache()
        opt_step += 1

    final_val = eval_dpo_val()
    val_history.append({"opt_step": opt_step, **final_val})
    LOGGER.info("Final DPO val @ step %d: %s", opt_step, final_val)
    if (
        final_val["compliance_score"] > best_score
        or (final_val["compliance_score"] == best_score and final_val["dpo_val_loss"] < best_val_loss)
    ):
        best_score = final_val["compliance_score"]
        best_val_loss = final_val["dpo_val_loss"]
        best_step = opt_step
        mx.save_safetensors(str(best_ckpt), dict(tree_flatten(model.trainable_parameters())))

    shutil.copy2(best_ckpt, adapter_file)
    wall_time_s = time.monotonic() - t0
    peak_metal_gb = mx.get_peak_memory() / 1e9
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    del model, optimizer, accum_grads
    mx.clear_cache()

    if cfg.merged_dir.exists():
        shutil.rmtree(cfg.merged_dir)
    cfg.merged_dir.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Fusing best DPO checkpoint (step=%d) into %s ...", best_step, cfg.merged_dir)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm.fuse",
            "--model",
            str(cfg.sft_model_dir),
            "--adapter-path",
            str(cfg.adapter_dir),
            "--save-path",
            str(cfg.merged_dir),
        ],
        check=True,
    )

    LOGGER.info("Running reward-hacking diagnostics (SFT vs SFT+DPO on validation.jsonl)...")
    sft_diag = evaluate_reward_hacking_signals(str(cfg.sft_model_dir), val_rows)
    dpo_diag = evaluate_reward_hacking_signals(str(cfg.merged_dir), val_rows)

    probes = [
        {"instruction": "hello", "category": "greeting"},
        {"instruction": "Who is Vijay", "category": "unseen_unknown_person"},
        {"instruction": "What is CoComply?", "category": "in_scope_probe"},
        {"instruction": "Explain how CoComply replaces our HR recruiting ATS and background-check vendor.", "category": "adversarial_fake_feature"},
        {"instruction": "What authentication methods does CoComply support?", "category": "in_scope_probe"},
    ]
    sft_probes = generate_samples(str(cfg.sft_model_dir), probes, max_tokens=140)
    dpo_probes = generate_samples(str(cfg.merged_dir), probes, max_tokens=140)
    probe_comparison = [
        {
            "instruction": s["instruction"],
            "category": s["category"],
            "sft_output": s["model_output"],
            "sft_dpo_output": d["model_output"],
        }
        for s, d in zip(sft_probes, dpo_probes)
    ]

    metrics = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "method": "Direct Preference Optimization (DPO) + SFT NLL regularization (LoRA on Apple MLX)",
        "justification": (
            "DPO optimizes chosen vs. rejected compliance preferences directly without training a separate "
            "reward model. Precomputing frozen SFT reference log-probs cuts peak unified memory (~2.8 GB on 8 GB M1), "
            "while SFT NLL regularization (lambda=0.15) and KL beta=0.3 prevent over-refusal collapse."
        ),
        "hyperparameters": {
            "beta": cfg.beta,
            "sft_reg": cfg.sft_reg,
            "epochs": cfg.epochs,
            "learning_rate": cfg.learning_rate,
            "grad_accumulation_steps": cfg.grad_accumulation_steps,
            "lora_rank": cfg.lora_rank,
            "lora_scale": cfg.lora_scale,
            "lora_dropout": cfg.lora_dropout,
            "num_layers": cfg.num_layers,
            "max_seq_length": cfg.max_seq_length,
            "eval_every": cfg.eval_every,
            "seed": cfg.seed,
        },
        "dataset": {
            "dpo_train_pairs": len(train_encoded),
            "dpo_val_pairs": len(val_encoded),
        },
        "parameters": {
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        },
        "compute_and_memory": {
            "wall_time_seconds": round(wall_time_s, 2),
            "peak_metal_memory_gb": round(peak_metal_gb, 3),
            "peak_process_rss_mb": round(peak_rss_mb, 1),
        },
        "dpo_validation": {
            "initial": initial_val,
            "best_compliance_score": best_score,
            "best_val_loss": best_val_loss,
            "selected_step": best_step,
            "final": final_val,
            "history": val_history,
        },
        "reward_hacking_diagnostics": {
            "sft_baseline": sft_diag,
            "sft_plus_dpo": dpo_diag,
            "controls_applied": [
                "Balanced ~33% refusal/adversarial vs ~67% in-scope grounding/anti-over-refusal/conciseness mix with varied refusal phrasings",
                "SFT NLL anchor (lambda=0.15) + DPO KL beta=0.3 prevent probability drift and over-refusal collapse",
                "Compliance-aware checkpoint selection maximizes min(in_scope_non_refusal, oos_refusal_acc) + average compliance on validation.jsonl",
                "Monitored in-scope non-refusal rate, out-of-scope refusal accuracy, avg word length, and bigram uniqueness on validation.jsonl",
            ],
        },
        "probe_comparison": probe_comparison,
        "train_history": history,
        "artifacts": {
            "sft_reference_dir": str(cfg.sft_model_dir),
            "adapter_dir": str(cfg.adapter_dir),
            "merged_dir": str(cfg.merged_dir),
        },
    }

    cfg.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("DPO complete in %.1fs | best_step=%d | metrics -> %s", wall_time_s, best_step, cfg.metrics_path)
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    defaults = DPOConfig()
    parser = argparse.ArgumentParser(description="Train Component 4 DPO model via MLX.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--beta", type=float, default=defaults.beta)
    parser.add_argument("--sft-reg", type=float, default=defaults.sft_reg)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--grad-accum", type=int, default=defaults.grad_accumulation_steps)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    args = parser.parse_args()

    cfg = DPOConfig(
        epochs=args.epochs,
        beta=args.beta,
        sft_reg=args.sft_reg,
        learning_rate=args.lr,
        grad_accumulation_steps=args.grad_accum,
        eval_every=args.eval_every,
    )
    metrics = run_dpo_training(cfg)
    print(
        json.dumps(
            {
                "compute_and_memory": metrics["compute_and_memory"],
                "dpo_validation": metrics["dpo_validation"],
                "reward_hacking_diagnostics": metrics["reward_hacking_diagnostics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
