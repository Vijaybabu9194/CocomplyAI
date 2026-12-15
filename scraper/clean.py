"""Clean, deduplicate, and chunk raw scraped CoComply HTML pages.

Reads data/raw/scraped_pages.json, strips navigation/footer/cookie boilerplate,
deduplicates pages and boilerplate lines, preserves source_url provenance on every
document and chunk, and writes data/processed/cleaned_documents.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Iterable

from bs4 import BeautifulSoup
import pandas as pd
import trafilatura

LOGGER = logging.getLogger("scraper.clean")

NOISE_TAGS = (
    "script", "style", "noscript", "svg", "iframe", "canvas",
    "nav", "footer", "aside", "form",
)

NOISE_SELECTORS = (
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[aria-label*='breadcrumb' i]",
    "[class*='cookie' i]",
    "[id*='cookie' i]",
    "[class*='consent' i]",
    "[id*='consent' i]",
    "[class*='navbar' i]",
    "[class*='nav-menu' i]",
    "[class*='footer' i]",
    "[class*='sidebar' i]",
    "[class*='newsletter' i]",
)

BOILERPLATE_EXACT_LINES = {
    "skip to content",
    "skip to main content",
    "accept all",
    "accept cookies",
    "reject all",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms and conditions",
    "sign in",
    "log in",
    "get started",
    "book a demo",
    "request a demo",
    "all rights reserved",
}

HEADING_LINE_RE = re.compile(r"^(#{1,4})\s+(.+)$")


@dataclass
class TextChunk:
    """A self-contained chunk of CoComply documentation tied to its source URL."""

    chunk_id: str
    doc_id: str
    source_url: str
    domain: str
    title: str
    section: str
    word_count: int
    text: str


@dataclass
class CleanedDocument:
    """A cleaned, deduplicated web document with provenance and chunks."""

    doc_id: str
    source_url: str
    domain: str
    title: str
    meta_description: str
    word_count: int
    char_count: int
    text: str
    chunks: list[TextChunk]


def repair_mojibake(text: str) -> str:
    """Repair UTF-8 bytes that were mistakenly decoded as ISO-8859-1/latin-1."""
    if not text:
        return text
    try:
        repaired = text.encode("latin-1").decode("utf-8")
        return repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def strip_html_noise(html: str) -> tuple[str, str, str]:
    """Remove navigation/footer/cookie DOM elements and extract title & meta description."""
    soup = BeautifulSoup(html, "lxml")

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta_tag and meta_tag.get("content"):
        meta_desc = meta_tag["content"].strip()

    for tag_name in NOISE_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()

    for selector in NOISE_SELECTORS:
        for el in soup.select(selector):
            el.decompose()

    return str(soup), title, meta_desc


def _bs4_fallback_extract(cleaned_html: str) -> str:
    """Fallback structured text extraction preserving headings and paragraphs."""
    soup = BeautifulSoup(cleaned_html, "lxml")
    root = soup.find("main") or soup.find("article") or soup.body or soup

    lines: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        # Skip nested paragraphs/list items inside already-collected blocks where needed
        if el.name == "p" and el.find_parent("li") is not None:
            continue
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if not text:
            continue
        if el.name.startswith("h") and len(el.name) == 2 and el.name[1].isdigit():
            level = int(el.name[1])
            lines.append(f"{'#' * level} {text}")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    return "\n\n".join(lines)


def extract_clean_markdown(html: str, source_url: str) -> tuple[str, str, str]:
    """Extract clean article/page text with headings using trafilatura + BS4 fallback."""
    html = repair_mojibake(html)
    cleaned_html, title, meta_desc = strip_html_noise(html)

    extracted = trafilatura.extract(
        cleaned_html,
        url=source_url,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_recall=True,
        deduplicate=True,
    ) or ""

    fallback = _bs4_fallback_extract(cleaned_html)

    # Marketing landing pages sometimes get stripped too aggressively by trafilatura;
    # prefer trafilatura when substantial, otherwise fall back to structured BS4 main text.
    if len(extracted.split()) >= 40:
        text = extracted
    elif len(fallback.split()) > len(extracted.split()):
        text = fallback
    else:
        text = extracted

    # Ensure page title isn't lost if it contains a cleaner heading
    if not title:
        for line in text.splitlines():
            m = HEADING_LINE_RE.match(line.strip())
            if m:
                title = m.group(2).strip()
                break

    return normalize_text(text), normalize_line(title), normalize_line(meta_desc)


def normalize_line(text: str) -> str:
    """Collapse internal whitespace on a single line."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text: str) -> str:
    """Normalize blank lines, strip boilerplate, and drop intra-page duplicate blocks."""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        lower = line.lstrip("#- ").lower()
        if lower in BOILERPLATE_EXACT_LINES:
            continue
        if re.match(r"^©\s*\d{4}.*", line):
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines).strip()
    joined = re.sub(r"\n{3,}", "\n\n", joined)

    # Deduplicate repeated non-heading blocks within the same page (e.g. responsive DOM clones)
    deduped_blocks: list[str] = []
    seen_blocks: set[str] = set()
    for block in joined.split("\n\n"):
        stripped = block.strip()
        if not stripped:
            continue
        if HEADING_LINE_RE.match(stripped) or len(stripped) < 25:
            deduped_blocks.append(stripped)
            continue
        key = re.sub(r"\s+", " ", stripped.lower())
        if key in seen_blocks:
            continue
        seen_blocks.add(key)
        deduped_blocks.append(stripped)

    return "\n\n".join(deduped_blocks)


def remove_cross_page_boilerplate(docs: list[dict], domain_threshold: float = 0.45) -> None:
    """Drop short repeated lines appearing on >=45% of pages within a domain."""
    by_domain: dict[str, list[dict]] = {}
    for doc in docs:
        by_domain.setdefault(doc["domain"], []).append(doc)

    for domain, domain_docs in by_domain.items():
        if len(domain_docs) < 5:
            continue
        line_doc_counts: Counter[str] = Counter()
        for doc in domain_docs:
            unique_lines = {
                line.strip()
                for line in doc["text"].splitlines()
                if line.strip() and not HEADING_LINE_RE.match(line.strip()) and len(line.strip()) <= 140
            }
            for line in unique_lines:
                line_doc_counts[line] += 1

        min_docs = max(3, int(len(domain_docs) * domain_threshold))
        repeated = {line for line, count in line_doc_counts.items() if count >= min_docs}
        if not repeated:
            continue

        LOGGER.info("Removing %d repeated boilerplate lines for domain %s", len(repeated), domain)
        for doc in domain_docs:
            kept = [line for line in doc["text"].splitlines() if line.strip() not in repeated]
            doc["text"] = normalize_text("\n".join(kept))


def text_fingerprint(text: str) -> str:
    """Compute SHA-256 fingerprint over lowercased alphanumeric text."""
    canonical = re.sub(r"[^a-z0-9\s]", "", text.lower())
    canonical = re.sub(r"\s+", " ", canonical).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    """Build k-word shingles for near-duplicate Jaccard comparison."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def split_into_chunks(
    doc_id: str,
    source_url: str,
    domain: str,
    title: str,
    text: str,
    max_words: int = 350,
    overlap_words: int = 50,
    min_chunk_words: int = 80,
) -> list[TextChunk]:
    """Split cleaned markdown text into heading-aware chunks, merging tiny sections."""
    sections: list[tuple[str, list[str]]] = []
    current_section = title or "Overview"
    current_paragraphs: list[str] = []

    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        heading_match = HEADING_LINE_RE.match(block)
        if heading_match:
            if current_paragraphs:
                sections.append((current_section, current_paragraphs))
                current_paragraphs = []
            current_section = heading_match.group(2).strip()
        else:
            current_paragraphs.append(block)

    if current_paragraphs:
        sections.append((current_section, current_paragraphs))

    # Merge consecutive short sections so tiny 10-word subheadings stay coherent
    merged_sections: list[tuple[str, list[str]]] = []
    for sec_name, paras in sections:
        sec_text = f"{sec_name}: " + "\n".join(paras)
        sec_words = len(sec_text.split())
        if (
            merged_sections
            and len(" ".join(merged_sections[-1][1]).split()) < min_chunk_words
            and len(" ".join(merged_sections[-1][1]).split()) + sec_words <= max_words
        ):
            prev_name, prev_paras = merged_sections[-1]
            combined_name = prev_name if sec_name == prev_name else f"{prev_name} | {sec_name}"
            merged_sections[-1] = (combined_name, prev_paras + [f"{sec_name}:"] + paras)
        else:
            merged_sections.append((sec_name, paras))

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for section_name, paragraphs in merged_sections:
        buffer_words: list[str] = []
        for para in paragraphs:
            para_words = para.split()
            if len(para_words) > max_words:
                if buffer_words:
                    chunk_idx += 1
                    chunk_text = " ".join(buffer_words)
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}_c{chunk_idx:03d}",
                            doc_id=doc_id,
                            source_url=source_url,
                            domain=domain,
                            title=title,
                            section=section_name,
                            word_count=len(buffer_words),
                            text=chunk_text,
                        )
                    )
                    buffer_words = []

                step = max(1, max_words - overlap_words)
                for start in range(0, len(para_words), step):
                    window = para_words[start : start + max_words]
                    if len(window) < 20 and chunks:
                        break
                    chunk_idx += 1
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}_c{chunk_idx:03d}",
                            doc_id=doc_id,
                            source_url=source_url,
                            domain=domain,
                            title=title,
                            section=section_name,
                            word_count=len(window),
                            text=" ".join(window),
                        )
                    )
                continue

            if buffer_words and len(buffer_words) + len(para_words) > max_words:
                chunk_idx += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_c{chunk_idx:03d}",
                        doc_id=doc_id,
                        source_url=source_url,
                        domain=domain,
                        title=title,
                        section=section_name,
                        word_count=len(buffer_words),
                        text=" ".join(buffer_words),
                    )
                )
                overlap = buffer_words[-overlap_words:] if overlap_words > 0 else []
                buffer_words = overlap + para_words
            else:
                buffer_words.extend(para_words)

        if buffer_words:
            chunk_idx += 1
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}_c{chunk_idx:03d}",
                    doc_id=doc_id,
                    source_url=source_url,
                    domain=domain,
                    title=title,
                    section=section_name,
                    word_count=len(buffer_words),
                    text=" ".join(buffer_words),
                )
            )

    return chunks


def clean_corpus(
    input_path: Path,
    output_path: Path,
    summary_csv_path: Path | None = None,
    min_words: int = 25,
    near_dup_threshold: float = 0.90,
    max_chunk_words: int = 350,
    chunk_overlap_words: int = 50,
) -> dict:
    """Clean raw scraped pages into deduplicated documents & provenance-tracked chunks."""
    raw_payload = json.loads(input_path.read_text(encoding="utf-8"))
    raw_pages = raw_payload.get("pages", [])

    candidates: list[dict] = []
    dropped_short = 0

    for page in raw_pages:
        source_url = page["url"]
        if page.get("markdown_content"):
            text = normalize_text(repair_mojibake(page["markdown_content"]))
            title = repair_mojibake(page.get("title", ""))
            meta_desc = ""
        else:
            text, title, meta_desc = extract_clean_markdown(page["html"], source_url)
        if len(text.split()) < min_words:
            dropped_short += 1
            LOGGER.debug("Dropped low-content page (%d words): %s", len(text.split()), source_url)
            continue

        candidates.append(
            {
                "source_url": source_url,
                "domain": page.get("domain", ""),
                "title": repair_mojibake(title or page.get("title", "")),
                "meta_description": repair_mojibake(meta_desc),
                "text": text,
            }
        )

    remove_cross_page_boilerplate(candidates)

    seen_hashes: set[str] = set()
    kept_shingles: list[set[tuple[str, ...]]] = []
    exact_dups = 0
    near_dups = 0
    documents: list[CleanedDocument] = []

    for cand in candidates:
        words = cand["text"].split()
        if len(words) < min_words:
            dropped_short += 1
            continue

        fp = text_fingerprint(cand["text"])
        if fp in seen_hashes:
            exact_dups += 1
            continue

        shingles = word_shingles(cand["text"])
        if any(jaccard_similarity(shingles, prev) >= near_dup_threshold for prev in kept_shingles):
            near_dups += 1
            continue

        seen_hashes.add(fp)
        kept_shingles.append(shingles)

        doc_id = f"doc_{len(documents) + 1:04d}"
        chunks = split_into_chunks(
            doc_id=doc_id,
            source_url=cand["source_url"],
            domain=cand["domain"],
            title=cand["title"],
            text=cand["text"],
            max_words=max_chunk_words,
            overlap_words=chunk_overlap_words,
        )
        documents.append(
            CleanedDocument(
                doc_id=doc_id,
                source_url=cand["source_url"],
                domain=cand["domain"],
                title=cand["title"],
                meta_description=cand["meta_description"],
                word_count=len(words),
                char_count=len(cand["text"]),
                text=cand["text"],
                chunks=chunks,
            )
        )

    domain_counts: Counter[str] = Counter(doc.domain for doc in documents)
    total_chunks = sum(len(doc.chunks) for doc in documents)
    total_words = sum(doc.word_count for doc in documents)

    stats = {
        "raw_pages": len(raw_pages),
        "cleaned_documents": len(documents),
        "dropped_low_content": dropped_short,
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
        "total_chunks": total_chunks,
        "total_words": total_words,
        "documents_by_domain": dict(domain_counts),
    }

    output_payload = {
        "metadata": {
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "source_file": str(input_path),
            "stats": stats,
        },
        "documents": [asdict(doc) for doc in documents],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if summary_csv_path is not None:
        summary_rows = [
            {
                "doc_id": doc.doc_id,
                "domain": doc.domain,
                "source_url": doc.source_url,
                "title": doc.title,
                "word_count": doc.word_count,
                "num_chunks": len(doc.chunks),
            }
            for doc in documents
        ]
        summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    LOGGER.info("Cleaned %d/%d pages into %d chunks -> %s", len(documents), len(raw_pages), total_chunks, output_path)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and deduplicate scraped CoComply pages.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/scraped_pages.json"),
        help="Input raw scraped JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/cleaned_documents.json"),
        help="Output cleaned documents JSON file.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("data/processed/corpus_summary.csv"),
        help="Optional CSV summary of cleaned documents.",
    )
    parser.add_argument("--min-words", type=int, default=25)
    parser.add_argument("--near-dup-threshold", type=float, default=0.90)
    parser.add_argument("--max-chunk-words", type=int, default=350)
    parser.add_argument("--chunk-overlap-words", type=int, default=50)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    stats = clean_corpus(
        input_path=args.input,
        output_path=args.output,
        summary_csv_path=args.summary_csv,
        min_words=args.min_words,
        near_dup_threshold=args.near_dup_threshold,
        max_chunk_words=args.max_chunk_words,
        chunk_overlap_words=args.chunk_overlap_words,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
