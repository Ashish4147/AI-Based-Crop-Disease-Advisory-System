"""Offline tests for the KB dose gate; no model, LLM, or network calls."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dose_gate import (  # noqa: E402
    DOSE_GATE_NOTICE,
    PHI_LABEL_NOTICE,
    contains_dose_like,
    sanitize,
    validate_answer,
)
from llm_responder import _format_verified_context  # noqa: E402
from rag_retrieval import HybridRetriever, get_evidence  # noqa: E402
from recommendation_engine import build_recommendation  # noqa: E402


def _rows() -> list[dict[str, str]]:
    with (ROOT / "Full_KB_Dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _row(rows: list[dict[str, str]], crop: str, disease: str, feature: str) -> dict[str, str]:
    matches = [
        item for item in rows
        if item["Crop"] == crop
        and item["Disease"] == disease
        and item["Features"].strip().lower() == feature
    ]
    assert len(matches) == 1, (crop, disease, feature, len(matches))
    return matches[0]


def _assert_no_dose(text: str) -> None:
    assert not contains_dose_like(text), text


def _assert_no_dose_or_phi(text: str) -> None:
    descriptive_durations = re.compile(
        r"\b\d+(?:\s*[-–]\s*\d+)?\s+days?\s+after\s+"
        r"(?:symptom(?:s)?|symptom appearance|symptoms? appear(?:ance)?)\b",
        re.IGNORECASE,
    )
    assert not contains_dose_like(descriptive_durations.sub("", text)), text
    assert not re.search(r"\bpre[- ]harvest\s+interval\b", text, re.IGNORECASE), text


def _assert_no_concentration(text: str) -> None:
    assert not re.search(
        r"(?<![A-Za-z])\d+(?:\.\d+)?(?:\s*(?:[-–]|\bto\b)\s*\d+(?:\.\d+)?)?\s*(?:%|percent\b|g\s*/\s*l\b)",
        text,
        re.IGNORECASE,
    ), text


def main() -> None:
    rows = _rows()
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
    assert len(retriever.documents) == 17
    assert not [
        (row["Crop"], row["Disease"])
        for row in rows
        if row["Features"].strip().lower() == "pesticides"
        and row["Dosage_Verified"].strip().casefold().startswith("available")
    ]

    for crop, disease in (
        ("Tomato", "Early Blight"),
        ("Tomato", "Late Blight"),
        ("Tomato", "Target Spot"),
    ):
        doc = next(item for item in retriever.documents if item.crop == crop and item.disease == disease)
        for feature in doc.gated_features:
            _assert_no_dose(doc.sections[feature])
        recommendation = build_recommendation(get_evidence(
            retriever, crop=crop, disease=disease
        ))
        assert recommendation.dose_gate_notice
        assert DOSE_GATE_NOTICE in _format_verified_context(recommendation)
        assert doc.gated_features

    for doc in retriever.documents:
        verdict = get_evidence(retriever, crop=doc.crop, disease=doc.disease)
        assert verdict.result is not None and verdict.result.document is not None
        retrieved_doc = verdict.result.document
        assert retrieved_doc.crop == doc.crop and retrieved_doc.disease == doc.disease
        for feature, text in retrieved_doc.sections.items():
            _assert_no_dose_or_phi(text)
            if feature in {
                "pesticides", "physical_biological", "stage_advice",
                "application_schedule", "phi_safety",
            }:
                _assert_no_concentration(text)

        recommendation = build_recommendation(verdict)
        assert recommendation.dose_gate_notice, (doc.crop, doc.disease)
        assert DOSE_GATE_NOTICE in _format_verified_context(recommendation)
        formatted = _format_verified_context(recommendation)
        _assert_no_dose_or_phi(formatted)
        for action in recommendation.candidate_actions:
            _assert_no_dose_or_phi(action.text)
            _assert_no_concentration(action.text)
        if recommendation.selected_action is not None:
            _assert_no_dose_or_phi(recommendation.selected_action.text)
            _assert_no_concentration(recommendation.selected_action.text)
        if recommendation.pesticide_option is not None:
            _assert_no_dose_or_phi(recommendation.pesticide_option)
            _assert_no_concentration(recommendation.pesticide_option)

    rice_blight = build_recommendation(
        get_evidence(retriever, crop="Rice", disease="Bacterial Leaf Blight")
    )
    assert rice_blight.selected_action is not None
    assert rice_blight.selected_action.action_type == "physical_biological"
    assert not rice_blight.dosage_verified
    assert rice_blight.dose_gate_notice
    assert DOSE_GATE_NOTICE in _format_verified_context(rice_blight)

    rice_leaf_blast = build_recommendation(
        get_evidence(retriever, crop="Rice", disease="Leaf Blast")
    )
    assert rice_leaf_blast.selected_action is not None
    assert not rice_leaf_blast.dosage_verified
    assert rice_leaf_blast.dose_gate_notice
    assert DOSE_GATE_NOTICE in _format_verified_context(rice_leaf_blast)

    for crop, disease, feature in (
        ("Rice", "Bacterial Leaf Blight", "pesticides"),
        ("Rice", "Brown Spot", "pesticides"),
        ("Tomato", "Verticillium Wilt", "pesticides"),
        ("Rice", "Bacterial Leaf Blight", "application_schedule"),
        ("Rice", "Bacterial Leaf Blight", "stage_advice"),
        ("Rice", "Brown Spot", "application_schedule"),
        ("Rice", "Brown Spot", "stage_advice"),
        ("Tomato", "Verticillium Wilt", "physical_biological"),
    ):
        row = _row(rows, crop, disease, feature)
        assert row["Dosage_Verified"] == "Not available"
        _assert_no_dose(sanitize(feature, row["Description"], row["Dosage_Verified"]))

    tomato_wilt_pesticides = _row(rows, "Tomato", "Verticillium Wilt", "pesticides")
    assert tomato_wilt_pesticides["Description"] == (
        "IMPORTANT: this is a soilborne vascular fungus -- once a plant is infected, "
        "foliar/chemical sprays generally do not provide reliable control, per extension "
        "sources. Prevention (see preventive/physical_biological) is the primary "
        "recommendation for this disease, not a rescue spray. No official Indian dose "
        "recommendation was found for this disease; consult your local agriculture "
        "officer or KVK."
    )
    tomato_wilt_biological = _row(rows, "Tomato", "Verticillium Wilt", "physical_biological")
    assert tomato_wilt_biological["Description"] == (
        "Remove and destroy infected plant debris including roots -- do not compost it. "
        "Sanitize tools and equipment between fields to avoid spreading infested soil."
    )

    for crop, disease in (("Rice", "Bacterial Leaf Blight"), ("Rice", "Brown Spot")):
        row = _row(rows, crop, disease, "phi_safety")
        assert not row["Dosage_Verified"].startswith("Available")
        assert sanitize("phi_safety", row["Description"], row["Dosage_Verified"]) == PHI_LABEL_NOTICE

    gated_allowed = sanitize(
        "pesticides",
        "Copper hydroxide (Dosage: 1 kg/ha)",
        "Not available",
    ) + "\n" + DOSE_GATE_NOTICE
    cleaned = validate_answer(
        "Keep the leaves dry. Spray 2 gm/lit of water on the plant.",
        gated_allowed,
    )
    assert "2 gm/lit" not in cleaned
    assert DOSE_GATE_NOTICE in cleaned

    verified_allowed = "Spray 2 gm/lit of water as stated in the verified KB."
    kept = validate_answer("Spray 2 gm/lit of water as stated in the verified KB.", verified_allowed)
    assert "2 gm/lit" in kept
    removed = validate_answer("Spray 3 gm/lit of water instead.", verified_allowed)
    assert "3 gm/lit" not in removed
    assert "Captan 50% WP" in validate_answer("Use Captan 50% WP.", "Captan 50% WP.")

    target = _row(rows, "Tomato", "Target Spot", "pesticides")
    target_sanitized = sanitize("pesticides", target["Description"], target["Dosage_Verified"])
    assert "Acibenzolar-S-methyl (Dosage: as given by product label)" in target_sanitized

    expanded_units = sanitize(
        "stage_advice",
        "Bexfond at 7-28 fl oz per acre; Stargus at 6-8 fl oz per 1,000 ft of row; "
        "apply 3 quarts and 100 gallons.",
        "Not available",
    )
    for unit_fragment in ("7-28 fl oz", "6-8 fl oz", "per 1,000 ft", "3 quarts", "100 gallons"):
        assert unit_fragment not in expanded_units, (unit_fragment, expanded_units)
    _assert_no_dose(expanded_units)

    to_range_sanitized = sanitize(
        "stage_advice",
        "Use 100 to 150 ppm; apply 1.87 to 2.50 litre of water.",
        "Not available",
    )
    assert "100 to 150 ppm" not in to_range_sanitized
    assert "1.87 to 2.50 litre" not in to_range_sanitized
    _assert_no_dose(to_range_sanitized)

    early = next(item for item in retriever.documents if item.crop == "Tomato" and item.disease == "Early Blight")
    print("Tomato Early Blight / pesticides (sanitized):")
    print(early.sections["pesticides"])
    print("Tomato Early Blight / phi_safety (verified row, unchanged):")
    print(early.sections["phi_safety"])
    print("Fixed PHI line:", PHI_LABEL_NOTICE)
    print("Fixed advice line:", DOSE_GATE_NOTICE)
    print("test_dose_gate.py: PASS")


if __name__ == "__main__":
    main()
