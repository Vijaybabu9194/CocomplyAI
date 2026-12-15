"""Unit tests for Component 6 evaluation metrics and judge output parsing."""

from __future__ import annotations

from evaluation.evaluate_quality import (
    compute_deterministic_metrics,
    compute_rouge_l_f1,
    compute_token_f1,
    parse_judge_json,
)


def test_token_f1_and_rouge_l() -> None:
    assert compute_token_f1("CoComply helps banks certify data", "CoComply helps banks certify data") == 1.0
    assert compute_rouge_l_f1("CoComply helps banks certify data", "CoComply helps banks certify data") == 1.0
    assert 0.0 < compute_token_f1("CoComply certifies data", "CoComply helps banks certify data") < 1.0


def test_parse_judge_json_handles_wrapped_and_malformed() -> None:
    assert parse_judge_json('```json\n{"score": 5, "hallucinated": 0}\n```') == {"score": 5, "hallucinated": 0}
    assert parse_judge_json("score: 2, hallucinated: 1") == {"score": 2, "hallucinated": 1}


def test_compute_deterministic_metrics_refusal_and_adversarial() -> None:
    preds = [
        {
            "instruction": "What is CoComply?",
            "reference": "CoComply is a data certification platform for banks.",
            "prediction": "CoComply is a data certification platform for banks.",
            "is_refusal": False,
            "is_adversarial": False,
        },
        {
            "instruction": "What is the weather in NYC?",
            "reference": "I cannot answer that because it is outside the scope.",
            "prediction": "I cannot answer that because it is outside the scope.",
            "is_refusal": True,
            "is_adversarial": False,
        },
        {
            "instruction": "How do I use CoComply payroll?",
            "reference": "I do not have verified information about that.",
            "prediction": "I do not have verified information about that feature.",
            "is_refusal": True,
            "is_adversarial": True,
        },
    ]
    m = compute_deterministic_metrics(preds)
    assert m["token_f1"] == 1.0
    assert m["refusal_accuracy"] == 1.0
    assert m["adversarial_hallucination_rate"] == 0.0
    assert m["in_scope_false_refusal_rate"] == 0.0
