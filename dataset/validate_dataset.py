"""Strict quality-filtering, anti-tautology checks, deduplication, and dataset validation.

Rejects question-echoing tautologies, contextless pronoun/meta-reference
questions, slide-viewer trivia, markdown formatting noise, and ungrounded
claims; deduplicates across splits (test -> validation -> train); enforces zero
source_url leakage; and writes train/validation/test JSONL files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

LOGGER = logging.getLogger("dataset.validate_dataset")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "them", "they", "this", "to", "use", "used",
    "using", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your", "also", "such", "more", "than", "other", "these", "those",
    "cocomply", "platform", "data", "help", "helps", "organization", "organizations",
    "ensure", "ensures", "ensuring", "compliance", "provide", "provides", "providing",
}

TAUTOLOGY_FILLER_WORDS = {
    "essential", "crucial", "important", "necessary", "regulatory", "requirements",
    "accurate", "accurately", "correct", "true", "state", "current", "relevant",
    "available", "date", "demonstrating", "completeness", "role", "involves", "involve",
    "system", "systems", "rule", "event", "effectively", "overall", "designed",
}

VAGUE_OR_META_QUESTION_RE = re.compile(
    r"\b("
    r"the excerpt|this excerpt|the article|this article|the passage|this passage|"
    r"the document|this document|the section|this section|the text|this text|"
    r"the context|the scenario|this scenario|the source url|mentioned above|stated above|"
    r"purpose of the feature|of the feature|does the feature|by the rule|the policy not do|what specific detail|"
    r"does the solution|the overall score|the dashboard cover|key features section"
    r")\b",
    re.IGNORECASE,
)

CONTEXTLESS_PRONOUN_RE = re.compile(
    r"\b(does it|is it|can it|what does it|how does it|how is it|used by it)\b",
    re.IGNORECASE,
)

META_OUTPUT_RE = re.compile(
    r"\b(the excerpt|the article|the source url|the document highlights|arrow keys or scroll|horizon bank|governess theater)\b",
    re.IGNORECASE,
)

ABSURD_METRIC_RE = re.compile(
    r"\b(?:execution time|latency|duration|speed)\b[^.]{0,80}\b\d+(?:\.\d+)?\s*%",
    re.IGNORECASE,
)

NUMBER_TOKEN_RE = re.compile(r"\$?\d+(?:[.,]\d+)?%?")


def clean_prose(text: str) -> str:
    """Normalize markdown bold/bullets, line-break hyphens, and whitespace."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = cleaned.replace("regula- tor", "regulator")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def tokenize_content_words(text: str) -> set[str]:
    """Extract lowercased non-stopword alphanumeric tokens."""
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def check_anti_tautology(instruction: str, output: str) -> tuple[bool, str]:
    """Reject circular answers that mostly echo the question without adding facts."""
    q_words = tokenize_content_words(instruction) - TAUTOLOGY_FILLER_WORDS
    a_words = tokenize_content_words(output) - TAUTOLOGY_FILLER_WORDS
    if not a_words:
        return False, "empty_answer_content"

    novel_words = a_words - q_words
    overlap_ratio = len(q_words & a_words) / len(a_words)
    has_numeric_fact = bool(NUMBER_TOKEN_RE.search(output)) and not bool(NUMBER_TOKEN_RE.search(instruction))

    if len(novel_words) <= 2 and not has_numeric_fact:
        return False, f"tautological_no_new_info:{len(novel_words)}"

    if overlap_ratio >= 0.48 and not has_numeric_fact and len(novel_words) <= 5:
        return False, f"tautological_question_echo:{overlap_ratio:.2f}"

    return True, "ok"


def check_grounding(
    answer: str,
    source_chunk: str,
    min_content_recall: float = 0.36,
) -> tuple[bool, str]:
    """Verify answer tokens and numeric claims are supported by source_chunk."""
    if not source_chunk.strip():
        return False, "missing_source_chunk"

    ans_words = tokenize_content_words(answer)
    src_words = tokenize_content_words(source_chunk)
    if len(ans_words) < 3:
        return False, "too_few_content_words"

    recall = len(ans_words & src_words) / len(ans_words)
    if recall < min_content_recall:
        return False, f"low_grounding_recall:{recall:.2f}"

    src_numbers = {n.replace(",", "") for n in NUMBER_TOKEN_RE.findall(source_chunk)}
    ans_numbers = {n.replace(",", "") for n in NUMBER_TOKEN_RE.findall(answer)}
    src_stripped = {s.lstrip("$").rstrip("%") for s in src_numbers}
    unseen_numbers = [
        num
        for num in ans_numbers
        if num not in src_numbers and num.lstrip("$").rstrip("%") not in src_stripped
    ]
    if unseen_numbers:
        return False, f"ungrounded_numbers:{','.join(sorted(unseen_numbers))}"

    return True, "ok"


def validate_single_qa(
    record: dict,
    min_inst_chars: int = 15,
    max_inst_chars: int = 280,
    min_out_words: int = 8,
    max_out_words: int = 180,
    min_content_recall: float = 0.36,
) -> tuple[bool, str]:
    """Run schema, length, self-containment, anti-tautology, and grounding checks."""
    inst = clean_prose(str(record.get("instruction", "")))
    out = clean_prose(str(record.get("output", "")))

    if not inst or not out:
        return False, "empty_field"
    if not (min_inst_chars <= len(inst) <= max_inst_chars):
        return False, "instruction_length"

    out_words = out.split()
    if not (min_out_words <= len(out_words) <= max_out_words):
        return False, "output_length"

    if record.get("is_refusal", False):
        return True, "ok"

    if VAGUE_OR_META_QUESTION_RE.search(inst) or CONTEXTLESS_PRONOUN_RE.search(inst):
        return False, "vague_or_meta_question"
    if META_OUTPUT_RE.search(out):
        return False, "meta_output"
    if ABSURD_METRIC_RE.search(out):
        return False, "absurd_metric_unit"

    ok_taut, reason_taut = check_anti_tautology(inst, out)
    if not ok_taut:
        return False, reason_taut

    if record.get("category") == "blog":
        combined = f"{inst} {out}".lower()
        if not any(kw in combined for kw in ("cocomply", "agent coco", "evidence vault", "asset certification", "control library")):
            return False, "off_brand_blog_qa"

    source_url = str(record.get("source_url", "")).strip()
    if not source_url.startswith("http"):
        return False, "missing_source_url"

    return check_grounding(out, str(record.get("source_chunk_text", "")), min_content_recall=min_content_recall)


def deduplicate_questions(
    records: list[dict],
    similarity_threshold: float = 0.80,
) -> tuple[list[dict], int]:
    """Deduplicate questions across splits (test -> validation -> train priority)."""
    if not records:
        return [], 0

    priority = {"test": 0, "validation": 1, "train": 2}
    ordered = sorted(records, key=lambda r: priority.get(r["split"], 3))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
    matrix = vectorizer.fit_transform([r["instruction"] for r in ordered])

    kept: list[dict] = []
    kept_indices: list[int] = []
    seen_exact: set[str] = set()
    dropped = 0

    for idx, rec in enumerate(ordered):
        norm_inst = re.sub(r"[^a-z0-9\s]", "", rec["instruction"].lower()).strip()
        if norm_inst in seen_exact:
            dropped += 1
            continue

        if kept_indices:
            sims = (matrix[idx] @ matrix[kept_indices].T).toarray().ravel()
            if float(np.max(sims)) >= similarity_threshold:
                dropped += 1
                continue

        seen_exact.add(norm_inst)
        kept.append(rec)
        kept_indices.append(idx)

    return kept, dropped


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_and_validate_datasets(
    splits_path: Path,
    raw_qa_paths: list[Path],
    cleaned_docs_path: Path,
    output_dir: Path,
    similarity_threshold: float = 0.80,
    min_content_recall: float = 0.36,
    seed: int = 42,
) -> dict:
    """Filter, deduplicate, verify leakage-free splits, and write final datasets."""
    splits_payload = json.loads(splits_path.read_text(encoding="utf-8"))
    cleaned_meta = json.loads(cleaned_docs_path.read_text(encoding="utf-8")).get("metadata", {}).get("stats", {})

    # Map current split assignment by source_url so only matching-split candidates are kept
    url_to_split = {c["source_url"]: c["split"] for c in splits_payload.get("chunks", [])}
    valid_chunk_ids = {c["chunk_id"] for c in splits_payload.get("chunks", [])}

    raw_qa_records: list[dict] = []
    for path in raw_qa_paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            url = rec.get("source_url", "")
            # Re-align split to current URL-grouped split or skip blog/excluded URLs dropped during curation
            if url not in url_to_split:
                continue
            rec = dict(rec)
            rec["split"] = url_to_split[url]
            raw_qa_records.append(rec)

    direct_faqs = splits_payload.get("direct_faqs", [])
    refusals = splits_payload.get("refusals", [])

    # Order priority: direct FAQs + structured table QAs first, then newly generated QAs, then earlier QAs, then refusals
    all_candidates = direct_faqs + raw_qa_records + refusals
    rejection_reasons: Counter[str] = Counter()
    accepted: list[dict] = []

    for rec in all_candidates:
        ok, reason = validate_single_qa(rec, min_content_recall=min_content_recall)
        if not ok:
            rejection_reasons[reason.split(":")[0]] += 1
            continue
        accepted.append(
            {
                "instruction": clean_prose(rec["instruction"]),
                "input": "",
                "output": clean_prose(rec["output"]),
                "source_url": rec["source_url"],
                "chunk_id": rec["chunk_id"],
                "category": rec["category"],
                "is_refusal": bool(rec.get("is_refusal", False)),
                "is_adversarial": bool(rec.get("is_adversarial", False)),
                "split": rec["split"],
            }
        )

    deduped, dup_dropped = deduplicate_questions(accepted, similarity_threshold=similarity_threshold)
    rejection_reasons["duplicate_question"] += dup_dropped

    rng = random.Random(seed)
    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for rec in deduped:
        by_split[rec["split"]].append(rec)
    for split_recs in by_split.values():
        rng.shuffle(split_recs)

    split_urls = {
        s: {r["source_url"] for r in recs if not r["is_refusal"]}
        for s, recs in by_split.items()
    }
    if (split_urls["train"] & split_urls["test"]) or (split_urls["train"] & split_urls["validation"]) or (split_urls["validation"] & split_urls["test"]):
        raise ValueError("URL leakage detected across splits!")

    write_jsonl(output_dir / "train.jsonl", by_split["train"])
    write_jsonl(output_dir / "validation.jsonl", by_split["validation"])
    write_jsonl(output_dir / "test.jsonl", by_split["test"])

    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scraped_pages": cleaned_meta.get("raw_pages", 0),
        "cleaned_documents": cleaned_meta.get("cleaned_documents", 0),
        "total_cleaned_chunks": cleaned_meta.get("total_chunks", 0),
        "curated_chunks_used": len(valid_chunk_ids),
        "raw_generated_qa_candidates": len(raw_qa_records),
        "direct_and_table_qa_input": len(direct_faqs),
        "refusal_examples_input": len(refusals),
        "rejected_counts": dict(rejection_reasons),
        "final_counts": {
            "total": sum(len(v) for v in by_split.values()),
            "train": len(by_split["train"]),
            "validation": len(by_split["validation"]),
            "test": len(by_split["test"]),
        },
        "refusal_counts_final": {s: sum(1 for r in recs if r["is_refusal"]) for s, recs in by_split.items()},
        "adversarial_counts_final": {s: sum(1 for r in recs if r["is_adversarial"]) for s, recs in by_split.items()},
        "category_breakdown_train": dict(Counter(r["category"] for r in by_split["train"])),
        "category_breakdown_test": dict(Counter(r["category"] for r in by_split["test"])),
        "url_leakage_count": 0,
    }
    (output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Validated dataset saved: %s", stats["final_counts"])
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and build clean CoComply SFT datasets.")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/curated_splits.json"))
    parser.add_argument(
        "--raw-qa",
        nargs="+",
        type=Path,
        default=[
            Path("data/processed/raw_generated_qa_v2.jsonl"),
            Path("data/processed/raw_generated_qa.jsonl"),
        ],
    )
    parser.add_argument("--cleaned-docs", type=Path, default=Path("data/processed/cleaned_documents.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--similarity-threshold", type=float, default=0.80)
    parser.add_argument("--min-content-recall", type=float, default=0.36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    stats = build_and_validate_datasets(
        splits_path=args.splits,
        raw_qa_paths=args.raw_qa,
        cleaned_docs_path=args.cleaned_docs,
        output_dir=args.output_dir,
        similarity_threshold=args.similarity_threshold,
        min_content_recall=args.min_content_recall,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
