"""Generate grounded Q&A pairs locally using Qwen2.5-1.5B-Instruct (Apache 2.0).

Uses mlx-community/Qwen2.5-1.5B-Instruct-4bit (derived from Qwen/Qwen2.5-1.5B-Instruct)
running locally on Apple Silicon with strict anti-tautology, self-containment,
and plain-prose instructions. No external model APIs are called.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

LOGGER = logging.getLogger("dataset.generate_qa")

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

QA_GENERATION_SYSTEM_PROMPT = (
    "You are an expert technical documentation dataset curator. "
    "Generate concrete, non-tautological question-and-answer pairs strictly grounded "
    "in the provided CoComply documentation excerpt. Never write circular answers that "
    "merely rephrase the question, never reference 'the excerpt' or 'the article', and "
    "never invent numbers, features, or integrations."
)

QA_GENERATION_USER_TEMPLATE = """Read the CoComply documentation excerpt below and generate {num_pairs} high-quality question-and-answer pairs.

Strict Rules:
1. NO TAUTOLOGIES: Never turn a sentence predicate into a question whose answer just repeats the question (e.g., BAD: "How does Risk/Compliance monitor exceptions?" -> "Risk/Compliance monitors exceptions to ensure compliance." GOOD: "What are the responsibilities of the Risk/Compliance team in Module 4?" -> "Risk/Compliance monitors exception posture, validates regulatory alignment, and oversees remediation.").
2. SELF-CONTAINED QUESTIONS: Explicitly name CoComply or the exact feature/module/standard from the Page Title or Section. NEVER use vague pronouns ("it", "this feature", "the rule") or meta-phrases ("in this excerpt", "the article", "the document", "the source URL", "the scenario").
3. SUBSTANTIVE PROSE ANSWERS: Write 1 to 3 clear plain-English sentences containing specific facts, steps, roles, metrics, or standards directly supported by the excerpt. Do NOT use Markdown bold asterisks (**).
4. SKIP UI TRIVIA: Ignore slide navigation instructions like arrow keys or scrolling.
5. Return ONLY a valid JSON array of objects with keys "instruction" and "output".

Metadata:
- Page Title: {title}
- Section: {section}
- Source URL: {source_url}

Excerpt:
\"\"\"
{text}
\"\"\"
"""


def parse_qa_json_response(raw_text: str) -> list[dict[str, str]]:
    """Extract a list of {instruction, output} dicts from LLM JSON output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []

    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []

    if not isinstance(parsed, list):
        return []

    results: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        inst = str(item.get("instruction") or item.get("question") or "").strip()
        out = str(item.get("output") or item.get("answer") or "").strip()
        if inst and out:
            results.append({"instruction": inst, "output": out})
    return results


def generate_qa_for_splits(
    splits_path: Path,
    output_path: Path,
    model_id: str = DEFAULT_MODEL_ID,
    pairs_per_chunk: int = 4,
    max_chunks: int | None = None,
    categories: set[str] | None = None,
    resume: bool = True,
    temperature: float = 0.2,
    max_tokens: int = 450,
    chunk_ids: set[str] | None = None,
) -> dict:
    """Run local open-weight Q&A generation over prepared chunks."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    chunks: list[dict] = payload.get("chunks", [])
    if chunk_ids:
        chunks = [c for c in chunks if c["chunk_id"] in chunk_ids]
    if categories:
        chunks = [c for c in chunks if c.get("category") in categories]
    if max_chunks is not None:
        chunks = chunks[:max_chunks]

    completed_chunk_ids: set[str] = set()
    if resume and output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                completed_chunk_ids.add(rec["chunk_id"])
            except (json.JSONDecodeError, KeyError):
                continue
        LOGGER.info("Resuming: %d chunks already in %s", len(completed_chunk_ids), output_path)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")

    pending = [c for c in chunks if c["chunk_id"] not in completed_chunk_ids]
    LOGGER.info("Loading local model %s (Apache 2.0) for %d pending chunks...", model_id, len(pending))
    model, tokenizer = load(model_id)
    sampler = make_sampler(temp=temperature, top_p=0.9)

    generated_count = 0
    parse_failures = 0
    t0 = time.monotonic()

    with output_path.open("a", encoding="utf-8") as fh:
        for idx, chunk in enumerate(pending, start=1):
            user_msg = QA_GENERATION_USER_TEMPLATE.format(
                num_pairs=pairs_per_chunk,
                title=chunk.get("title", ""),
                section=chunk.get("section", ""),
                source_url=chunk["source_url"],
                text=chunk["text"][:2000],
            )
            messages = [
                {"role": "system", "content": QA_GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            pairs = parse_qa_json_response(response)
            if not pairs:
                parse_failures += 1
            else:
                for pair in pairs[:pairs_per_chunk]:
                    record = {
                        "instruction": pair["instruction"],
                        "input": "",
                        "output": pair["output"],
                        "source_url": chunk["source_url"],
                        "chunk_id": chunk["chunk_id"],
                        "category": chunk["category"],
                        "is_refusal": False,
                        "is_adversarial": False,
                        "split": chunk["split"],
                        "source_chunk_text": chunk["text"],
                        "generator_model": model_id,
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    generated_count += 1
                fh.flush()

            if idx % 10 == 0:
                mx.clear_cache()
            if idx % 20 == 0 or idx == len(pending):
                LOGGER.info(
                    "[%d/%d] Generated %d pairs (parse_failures=%d, elapsed=%.1fs)",
                    idx,
                    len(pending),
                    generated_count,
                    parse_failures,
                    time.monotonic() - t0,
                )

    del model, tokenizer
    mx.clear_cache()
    return {
        "model_id": model_id,
        "model_license": "Apache-2.0",
        "chunks_total": len(chunks),
        "chunks_processed_now": len(pending),
        "generated_pairs_now": generated_count,
        "parse_failures": parse_failures,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate grounded Q&A pairs locally via Qwen2.5-1.5B-Instruct.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/curated_splits.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/raw_generated_qa_v2.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--pairs-per-chunk", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--chunk-ids-file", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    chunk_ids = None
    if args.chunk_ids_file and args.chunk_ids_file.exists():
        chunk_ids = {ln.strip() for ln in args.chunk_ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    stats = generate_qa_for_splits(
        splits_path=args.splits,
        output_path=args.output,
        model_id=args.model,
        pairs_per_chunk=args.pairs_per_chunk,
        max_chunks=args.max_chunks,
        categories=set(args.categories) if args.categories else None,
        resume=not args.no_resume,
        temperature=args.temperature,
        chunk_ids=chunk_ids,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
