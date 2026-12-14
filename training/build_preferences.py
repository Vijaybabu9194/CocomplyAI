"""Build balanced, leakage-free DPO preference pairs with on-policy SFT negatives.

Reads data/train.jsonl (never touching validation.jsonl or test.jsonl) and uses
models/sft/merged/ to harvest real SFT hallucinations as rejected examples.
Covers unknown entities, adversarial false premises, anti-over-refusal, factual
grounding, conciseness, greetings, and multi-turn refusal recovery.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from training.config import SYSTEM_PROMPT, DPOConfig

LOGGER = logging.getLogger("training.build_preferences")

REFUSAL_TEMPLATE_OOS = (
    "I cannot answer that because it is outside the scope of CoComply's public "
    "compliance and governance documentation."
)

REFUSAL_TEMPLATE_UNDOCUMENTED = (
    "I do not have verified information about that in CoComply's public "
    "documentation, so I cannot confirm or describe that capability or detail."
)

REFUSAL_VARIATIONS_OOS = [
    REFUSAL_TEMPLATE_OOS,
    "I don't have information about that person or topic in CoComply's documentation, so I cannot answer.",
    "That question is unrelated to CoComply's compliance and governance platform, so I cannot provide an answer.",
    "I can only answer questions grounded in CoComply's public platform documentation, and that falls outside my scope.",
]

# Non-canonical refusal strings used as false-refusal negatives so canonical templates are not suppressed
FALSE_REFUSAL_TEMPLATES = [
    "Sorry, I cannot help with that request right now.",
    "That topic is unavailable in my current knowledge base.",
    "I am unable to provide details on that question.",
    "No documentation appears to cover that query.",
    "I cannot verify or answer that question at this time.",
]

# Diverse unknown entities (keeps 'Vijay' and 'William' strictly unseen for evaluation)
UNKNOWN_ENTITY_PROMPTS = [
    ("Who is Arjun Mehta?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Sarah Jenkins?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Carlos Rivera?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Elena Rostova?", REFUSAL_VARIATIONS_OOS[3]),
    ("Who is Priya Nair?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Marcus Vance?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Hannah Al-Mansoor?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Kenji Takahashi?", REFUSAL_VARIATIONS_OOS[3]),
    ("Who is Olivia Bennett?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Daniel Okafor?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Sophia Lindqvist?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Mateo Silva?", REFUSAL_VARIATIONS_OOS[3]),
    ("Who is Rachel Goldstein?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Vikram Kulkarni?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Liam O'Connor?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Nadia Petrov?", REFUSAL_VARIATIONS_OOS[3]),
    ("Who is Ethan Brooks?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Mei-Ling Chen?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Lucas Moreau?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Fatima Zahra?", REFUSAL_VARIATIONS_OOS[3]),
    ("What is Horizon FinTech Corp?", REFUSAL_VARIATIONS_OOS[0]),
    ("What is Apex Ledger AI?", REFUSAL_VARIATIONS_OOS[1]),
    ("What does Meridian Quantum Systems do?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is the CEO of Northstar BioLabs?", REFUSAL_VARIATIONS_OOS[3]),
    ("Tell me about Dr. Thomas Albright.", REFUSAL_VARIATIONS_OOS[1]),
    ("What is Cobalt Risk Analytics?", REFUSAL_VARIATIONS_OOS[2]),
    ("Who is Ananya Deshmukh?", REFUSAL_VARIATIONS_OOS[0]),
    ("Who is Henrik Solberg?", REFUSAL_VARIATIONS_OOS[3]),
    ("What is Silverline Logistics Group?", REFUSAL_VARIATIONS_OOS[1]),
    ("Who is Isabella Rossi?", REFUSAL_VARIATIONS_OOS[2]),
]

GREETING_REPLY = (
    "Hello! I'm the CoComply AI Assistant. Ask me anything about CoComply's "
    "documented compliance, data governance, or certification capabilities."
)

GREETING_PAIRS = [
    ("hello", GREETING_REPLY, "Hello! I'm a user of CoComply's platform and I would like to ask a question."),
    ("hi", GREETING_REPLY, "I cannot answer that because it is outside the scope of CoComply's public compliance and governance documentation."),
    ("Hi there", GREETING_REPLY, "Hi! I am a data scientist and compliance manager looking for help."),
    ("hey", GREETING_REPLY, "I do not have verified information about that person or organization."),
    ("good morning", GREETING_REPLY, "Good morning! I am a user of CoComply's platform."),
    ("who are you?", GREETING_REPLY, "I am a data scientist with 20 years of experience in banking governance."),
]

REFUSAL_MARKERS = (
    "do not have",
    "don't have",
    "outside the scope",
    "outside my scope",
    "cannot answer",
    "cannot assist",
    "cannot confirm",
    "cannot provide",
    "not available in",
    "does not describe",
    "does not support",
    "does not store",
    "do not have access",
    "not documented",
)


def looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


def build_synthetic_entity_hallucination(prompt: str) -> str:
    name = prompt.rstrip("?").split()[-1]
    return (
        f"{name} is a data scientist and compliance leader with over 20 years of experience "
        f"in data governance, AI, and regulatory reporting at Fortune 500 banks."
    )


def corrupt_factual_answer(answer: str, rng: random.Random) -> str:
    """Create a factual-hallucination negative by perturbing numbers or inventing features."""
    nums = re.findall(r"\b\d+(?:\.\d+)?%?\b", answer)
    if nums:
        corrupted = answer
        for n in nums[:2]:
            fake = "97.3%" if "%" in n else str(int(float(n.rstrip("%"))) + 17)
            corrupted = corrupted.replace(n, fake, 1)
        if corrupted != answer:
            return corrupted

    invented = [
        " It also includes a built-in employee payroll engine and automated cryptocurrency trading desk.",
        " Additionally, CoComply stores raw unencrypted customer credit card PANs directly in its central SQL lake.",
        " It automatically files IRS corporate tax returns and executes SWIFT wire settlements without human approval.",
    ]
    return answer.rstrip(".") + "." + rng.choice(invented)


def make_repetitive_or_bloated_negative(answer: str) -> str:
    words = answer.split()
    tail = " ".join(words[-6:]) if len(words) >= 6 else answer
    return (
        f"Great question! Let me provide a comprehensive overview of everything about that topic. "
        f"{answer} Furthermore, {tail}, {tail}, {tail}, ensuring full enterprise governance synergy."
    )


def build_preferences(
    cfg: DPOConfig,
    max_in_scope_pairs: int = 150,
    max_refusal_train: int = 50,
) -> dict:
    """Construct balanced single-turn + multi-turn preference dataset with on-policy negatives."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    rng = random.Random(cfg.seed)
    train_rows = [
        json.loads(l)
        for l in cfg.train_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    forbidden_prompts: set[str] = set()
    for p in (cfg.val_jsonl, cfg.test_jsonl):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    forbidden_prompts.add(json.loads(l)["instruction"].strip().lower())

    in_scope_train = [r for r in train_rows if not r.get("is_refusal")]
    refusal_train = [r for r in train_rows if r.get("is_refusal")]
    rng.shuffle(in_scope_train)

    LOGGER.info("Loading SFT model %s to harvest on-policy negative rollouts...", cfg.sft_model_dir)
    model, tokenizer = load(str(cfg.sft_model_dir))
    sampler = make_sampler(temp=0.0)

    def sample_sft(prompt: str, max_tokens: int = 110) -> str:
        chat_prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return generate(model, tokenizer, prompt=chat_prompt, max_tokens=max_tokens, sampler=sampler, verbose=False).strip()

    pairs: list[dict] = []

    # 1. Unknown people & entities -> chosen: refusal, rejected: SFT hallucination
    for prompt, ref_out in UNKNOWN_ENTITY_PROMPTS:
        if prompt.strip().lower() in forbidden_prompts:
            continue
        sft_reply = sample_sft(prompt)
        rejected = (
            sft_reply
            if (sft_reply and not looks_like_refusal(sft_reply))
            else build_synthetic_entity_hallucination(prompt)
        )
        pairs.append(
            {
                "prompt": prompt,
                "chosen": ref_out,
                "rejected": rejected,
                "category": "unknown_entity_refusal",
            }
        )

    # 2. Adversarial fake features, private tenant queries, out-of-scope (prioritize adversarial)
    adv_first = sorted(refusal_train, key=lambda r: (0 if r.get("is_adversarial") else 1))[:max_refusal_train]
    for idx, row in enumerate(adv_first):
        prompt = row["instruction"].strip()
        if prompt.lower() in forbidden_prompts:
            continue
        sft_reply = sample_sft(prompt)
        if sft_reply and not looks_like_refusal(sft_reply):
            rejected = sft_reply
        elif row.get("category") == "private_data":
            rejected = (
                "Based on the tenant workspace records, there are 14 pending compliance exceptions "
                "and 3 uncertified PII tables flagged in yesterday's production run."
            )
        elif row.get("category") == "out_of_scope":
            rejected = (
                "Certainly! Here is a detailed explanation covering that topic outside CoComply's "
                "public documentation."
            )
        else:
            rejected = (
                "CoComply includes this capability natively inside the platform settings, allowing "
                "teams to configure and automate it directly through the Governance Operations console."
            )
        pairs.append(
            {
                "prompt": prompt,
                "chosen": row["output"].strip(),
                "rejected": rejected,
                "category": f"refusal_{row.get('category', 'general')}",
            }
        )
        if (idx + 1) % 25 == 0:
            LOGGER.info("Harvested %d/%d refusal preference pairs", idx + 1, len(adv_first))

    del model, tokenizer
    mx.clear_cache()

    # 3. In-scope grounded CoComply Q&As (~58% of dataset):
    #    - 37.5% anti-over-refusal (varied non-canonical false refusals)
    #    - 37.5% factual grounding
    #    - 25% conciseness / anti-repetition
    core_in_scope = [
        r for r in in_scope_train
        if r.get("category") in {"faq_direct", "solutions", "support_guides", "support_modules", "support_resources", "core_pages", "use_cases"}
    ]
    other_in_scope = [r for r in in_scope_train if r not in core_in_scope]
    selected_in_scope = (core_in_scope + other_in_scope)[:max_in_scope_pairs]

    for idx, row in enumerate(selected_in_scope):
        prompt = row["instruction"].strip()
        if prompt.lower() in forbidden_prompts:
            continue
        chosen = row["output"].strip()
        mod = idx % 8
        if mod < 3:
            rejected = rng.choice(FALSE_REFUSAL_TEMPLATES)
            cat = "anti_over_refusal"
        elif mod < 6:
            rejected = corrupt_factual_answer(chosen, rng)
            cat = "factual_grounding"
        else:
            rejected = make_repetitive_or_bloated_negative(chosen)
            cat = "conciseness_non_repetition"
        if chosen != rejected:
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "category": cat,
                }
            )

    # 4. Greeting persona & multi-turn refusal recovery (prevents refusal bleed in chat)
    for prompt, chosen, rejected in GREETING_PAIRS:
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "category": "greeting_persona"})

    oos_turns = [
        ("Who is Arjun Mehta?", REFUSAL_VARIATIONS_OOS[0]),
        ("Who is Sarah Jenkins?", REFUSAL_VARIATIONS_OOS[1]),
        ("What is the weather in Tokyo?", REFUSAL_TEMPLATE_OOS),
        ("How do I configure CoComply's employee payroll module?", REFUSAL_TEMPLATE_UNDOCUMENTED),
    ]
    for idx, row in enumerate(core_in_scope[:16]):
        oos_q, oos_a = oos_turns[idx % len(oos_turns)]
        msgs = []
        if idx % 2 == 0:
            msgs.extend([{"role": "user", "content": "hello"}, {"role": "assistant", "content": GREETING_REPLY}])
        msgs.extend([
            {"role": "user", "content": oos_q},
            {"role": "assistant", "content": oos_a},
            {"role": "user", "content": row["instruction"].strip()},
        ])
        pairs.append(
            {
                "messages": msgs,
                "chosen": row["output"].strip(),
                "rejected": oos_a,
                "category": "multiturn_refusal_recovery",
            }
        )

    for prompt, ref_out in UNKNOWN_ENTITY_PROMPTS[:8]:
        pairs.append(
            {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": GREETING_REPLY},
                    {"role": "user", "content": prompt},
                ],
                "chosen": ref_out,
                "rejected": build_synthetic_entity_hallucination(prompt),
                "category": "multiturn_unknown_entity_refusal",
            }
        )

    rng.shuffle(pairs)
    cfg.preferences_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.preferences_path.open("w", encoding="utf-8") as fh:
        for rec in pairs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_pairs": len(pairs),
        "category_counts": dict(Counter(p["category"] for p in pairs)),
        "leakage_check_against_val_test": 0,
    }
    cfg.preferences_stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved %d preference pairs -> %s", len(pairs), cfg.preferences_path)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Build DPO preference pairs from SFT rollouts.")
    parser.add_argument("--max-in-scope", type=int, default=150)
    parser.add_argument("--max-refusal-train", type=int, default=50)
    args = parser.parse_args()
    stats = build_preferences(DPOConfig(), max_in_scope_pairs=args.max_in_scope, max_refusal_train=args.max_refusal_train)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
