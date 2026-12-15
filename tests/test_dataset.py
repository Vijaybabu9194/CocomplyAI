"""Unit tests for upgraded Component 2 (structured extraction, anti-tautology, strict validation)."""

from __future__ import annotations

from dataset.prepare_dataset import clean_chunk_text, extract_structured_table_qas
from dataset.validate_dataset import check_anti_tautology, validate_single_qa


def test_clean_chunk_text_strips_slide_ui() -> None:
    raw = "Use ↑ ↓ arrows or scroll CoComply · Module 4 & Audit Slide 3 of 10 Evidence Vault stores artifacts."
    cleaned = clean_chunk_text(raw)
    assert "arrows" not in cleaned.lower()
    assert "Slide 3 of 10" not in cleaned
    assert "Evidence Vault stores artifacts." in cleaned


def test_extract_structured_table_qas_parses_roles_without_tautology() -> None:
    doc = {
        "doc_id": "doc_0008",
        "source_url": "https://support.cocomply.ai/documentation/module-4",
        "title": "Module 4: Assurance & Audit | CoComply Support",
        "category": "support_guides",
        "text": (
            "| Role | Primary Responsibilities |\n"
            "|------|--------------------------|\n"
            "| Internal Audit | Independently review evidence, validate traceability, and confirm audit readiness |\n"
            "| Risk / Compliance | Monitor exception posture, validate regulatory alignment, and oversee remediation |\n"
        ),
    }
    qas = extract_structured_table_qas(doc, "train")
    assert len(qas) == 3
    assert any("Risk / Compliance" in q["instruction"] and "responsibilities" in q["instruction"].lower() for q in qas)


def test_validate_single_qa_rejects_tautology_and_vague_questions() -> None:
    taut = {
        "instruction": "How does the Risk/Compliance team monitor exceptions and validate regulatory alignment?",
        "output": "The Risk/Compliance team monitors exceptions and validates regulatory alignment to ensure compliance and oversee remediation.",
        "source_url": "https://support.cocomply.ai/documentation/module-4",
        "category": "support_guides",
        "source_chunk_text": "Risk / Compliance Monitor exception posture, validate regulatory alignment, and oversee remediation",
        "is_refusal": False,
    }
    ok, reason = validate_single_qa(taut)
    assert not ok
    assert reason.startswith("tautological")

    vague = {
        "instruction": "Which submissions does it support?",
        "output": "It supports automated data traceability and validation for FR Y-14 and Basel RWA.",
        "source_url": "https://cocomply.ai/use-cases/regulatory-reporting",
        "category": "use_cases",
        "source_chunk_text": "automated data traceability and validation for FR Y-14, Basel RWA, SOX 404b",
        "is_refusal": False,
    }
    ok2, reason2 = validate_single_qa(vague)
    assert not ok2
    assert reason2 == "vague_or_meta_question"

    ok3, _ = check_anti_tautology(
        "What are the primary responsibilities of the Risk / Compliance team in Module 4?",
        "In CoComply's Module 4, the Risk / Compliance team is responsible for monitoring exception posture, validating regulatory alignment, and overseeing remediation.",
    )
    assert ok3
