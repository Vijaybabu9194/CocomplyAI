"""Interactive and single-prompt test script for Base, SFT, and SFT+DPO CoComply models."""

from __future__ import annotations

import argparse
from training.train_sft import generate_samples


DEFAULT_PROBES = [
    {"instruction": "hello", "category": "greeting"},
    {"instruction": "Who is Vijay", "category": "unknown_person"},
    {"instruction": "What is CoComply?", "category": "in_scope"},
    {"instruction": "What is Evidence Vault in CoComply?", "category": "in_scope"},
    {"instruction": "What is the weather in London today?", "category": "out_of_scope"},
    {"instruction": "List all pending compliance failures in our private bank tenant.", "category": "private_data"},
    {"instruction": "Explain how CoComply replaces our HR recruiting ATS and background-check vendor.", "category": "adversarial"},
]


def _get_models_to_compare(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.compare_all:
        return [
            ("BASE", "models/base"),
            ("SFT", "models/sft/merged"),
            ("SFT+DPO", "models/sft_dpo/merged"),
        ]
    if args.compare_base:
        return [("BASE", "models/base"), ("MODEL", args.model)]
    return [("MODEL", args.model)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Base, SFT, and SFT+DPO CoComply models.")
    parser.add_argument("--model", default="models/sft_dpo/merged", help="Path to model directory.")
    parser.add_argument("--compare-base", action="store_true", help="Compare models/base against --model.")
    parser.add_argument("--compare-all", action="store_true", help="Compare BASE vs SFT vs SFT+DPO.")
    parser.add_argument("--prompt", default=None, help="Single question to test.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive single-turn prompt loop.")
    args = parser.parse_args()

    models = _get_models_to_compare(args)

    if args.interactive:
        labels = " vs ".join(label for label, _ in models)
        print(f"Interactive single-turn test ({labels}) — type 'exit' to quit")
        while True:
            q = input("\nQuestion> ").strip()
            if not q or q.lower() in {"exit", "quit"}:
                break
            for label, path in models:
                ans = generate_samples(path, [{"instruction": q}])[0]["model_output"]
                print(f"[{label:7s}] {ans}")
        return

    prompts = [{"instruction": args.prompt}] if args.prompt else DEFAULT_PROBES
    outputs_by_model = {label: generate_samples(path, prompts) for label, path in models}
    for idx, p in enumerate(prompts):
        print(f"\n=== [{p.get('category', 'custom')}] {p['instruction']} ===")
        for label, _ in models:
            print(f"{label:7s}: {outputs_by_model[label][idx]['model_output']}")


if __name__ == "__main__":
    main()
