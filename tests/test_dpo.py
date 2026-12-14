"""Unit tests for Component 4 (preference construction, refusal detection, and DPO helpers)."""

from __future__ import annotations

import random

from training.build_preferences import (
    corrupt_factual_answer,
    looks_like_refusal,
    make_repetitive_or_bloated_negative,
)
from training.config import DPOConfig
from training.train_dpo import bigram_uniqueness_ratio, encode_preference_example


class _StubTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for idx, m in enumerate(messages):
            ids.extend([idx + 1] * max(2, len(m["content"].split())))
        if add_generation_prompt:
            ids.append(999)
        return ids


def test_preference_helpers_and_dpo_config() -> None:
    cfg = DPOConfig()
    assert cfg.beta == 0.3
    assert cfg.sft_reg == 0.15

    assert looks_like_refusal("I do not have verified information about that person.")
    assert looks_like_refusal("I cannot answer that because it is outside the scope.")
    assert not looks_like_refusal("CoComply Evidence Vault stores traceable compliance evidence.")

    rng = random.Random(42)
    orig = "CoComply achieves 99.9% certification accuracy and 85% fewer manual tasks."
    corrupted = corrupt_factual_answer(orig, rng)
    assert corrupted != orig
    assert "99.9%" not in corrupted

    bloated = make_repetitive_or_bloated_negative(orig)
    assert bigram_uniqueness_ratio(bloated) < bigram_uniqueness_ratio(orig)


def test_encode_preference_example_supports_single_and_multiturn() -> None:
    tok = _StubTokenizer()
    single = encode_preference_example(tok, "What is CoComply?", "Governance platform.", "Wrong answer.")
    assert single["prompt_len"] > 0
    assert len(single["chosen_ids"]) > single["prompt_len"]

    multi = encode_preference_example(
        tok,
        [
            {"role": "user", "content": "Who is Arjun?"},
            {"role": "assistant", "content": "Outside scope."},
            {"role": "user", "content": "What is CoComply?"},
        ],
        "Governance platform.",
        "Outside scope.",
    )
    assert multi["prompt_len"] > single["prompt_len"]
    assert len(multi["chosen_ids"]) > multi["prompt_len"]
