"""Offline checks for the grounded Why this result panel."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from explainability import build_why_this_result
from image_classifier import OOD_MESSAGE
from rag_retrieval import HybridRetriever
from safety_policy import crop_mismatch_message


OLD_OBSERVATIONS = {"brown spot on leaf", "curled leaf edges", "dark green leaf"}
NO_NUMBER = re.compile(r"\d")


def _assert_no_observations(panel: dict) -> None:
    text = repr(panel).casefold()
    if "observation" in text or any(item.casefold() in text for item in OLD_OBSERVATIONS):
        raise AssertionError(f"Free-text visual observation leaked into panel: {panel!r}")


def _assert_no_score_words(panel: dict) -> None:
    text = repr(panel).casefold()
    for word in ("probability", "confidence", "score"):
        if word in text:
            raise AssertionError(f"Score/confidence field leaked into panel: {panel!r}")


def main() -> None:
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))

    direct = build_why_this_result(
        {"status": "direct_match"},
        "verified",
        "Tomato",
        "Early Blight",
        retriever,
    )
    expected_direct = "The photo pattern matched Early Blight strongly, above the safety level for Tomato."
    if direct["why_this_answer"] != expected_direct:
        raise AssertionError(direct)
    symptoms = direct["known_symptoms"]["lines"]
    kb_lines = next(
        document.sections["symptoms"].splitlines()
        for document in retriever.documents
        if document.crop == "Tomato" and document.disease == "Early Blight"
    )
    kb_lines = [line.strip() for line in kb_lines if line.strip()]
    if symptoms != kb_lines[:3] or len(symptoms) > 3:
        raise AssertionError(f"Direct symptom lines were not exact first three KB lines: {symptoms!r}")
    if NO_NUMBER.search(direct["why_this_answer"]):
        raise AssertionError("Direct why sentence contains a number")
    _assert_no_observations(direct)
    _assert_no_score_words(direct)

    cases = [
        (
            "healthy",
            build_why_this_result({"status": "healthy"}, "healthy", "Rice", None, retriever),
            "The photo pattern matched a healthy Rice leaf.",
        ),
        (
            "needs_confirmation",
            build_why_this_result(
                {"status": "needs_confirmation", "candidates": ["Brown Spot"]},
                "needs_confirmation",
                "Rice",
                None,
                retriever,
            ),
            "Brown Spot and similar diseases look alike in photos, so your confirmation is needed.",
        ),
        (
            "uncertain",
            build_why_this_result(
                {"status": "uncertain", "candidates": ["Early Blight"]},
                "uncertain",
                "Potato",
                None,
                retriever,
            ),
            "The model is not confident enough to name one disease.",
        ),
    ]
    for label, panel, expected in cases:
        if panel["why_this_answer"] != expected:
            raise AssertionError(f"{label}: {panel!r}")
        if label in {"needs_confirmation", "uncertain"}:
            if panel["known_symptoms"] is None:
                raise AssertionError(f"{label} omitted top-candidate KB symptoms")
            if "not visually verified" not in panel["known_symptoms"]["label"]:
                raise AssertionError(f"{label} did not distinguish typical KB signs from image observations")
            if label == "needs_confirmation":
                symptom_text = " ".join(panel["known_symptoms"]["lines"]).casefold()
                if "brown spots" not in symptom_text or "dark brown margin" not in symptom_text:
                    raise AssertionError(f"Rice Brown Spot explanation omitted its KB visual cues: {symptom_text}")
        elif panel["known_symptoms"] is not None:
            raise AssertionError(f"{label} unexpectedly included KB symptoms")
        if NO_NUMBER.search(panel["why_this_answer"]):
            raise AssertionError(f"{label} why sentence contains a number")
        _assert_no_observations(panel)
        _assert_no_score_words(panel)

    mismatch_text = crop_mismatch_message("Tomato", "Rice")
    mismatch = build_why_this_result(
        {"status": "identified"},
        "crop_mismatch",
        "Tomato",
        None,
        retriever,
        existing_message=mismatch_text,
    )
    if mismatch["why_this_answer"] != mismatch_text or mismatch["model_attention"] is not None:
        raise AssertionError(f"Crop mismatch panel is not message-only: {mismatch!r}")
    ood = build_why_this_result(
        {"status": "not_a_target_leaf"},
        "not_a_target_leaf",
        None,
        None,
        retriever,
        existing_message=OOD_MESSAGE,
    )
    if ood["why_this_answer"] != OOD_MESSAGE or ood["model_attention"] is not None:
        raise AssertionError(f"OOD panel is not message-only: {ood!r}")
    _assert_no_observations(mismatch)
    _assert_no_observations(ood)

    print("Why this result panel checks: PASS")
    print("Statuses checked: direct_match, healthy, needs_confirmation, uncertain, crop_mismatch, not_a_target_leaf")
    print(f"Direct KB symptom lines shown: {len(symptoms)} (maximum 3; exact trimmed KB lines)")


if __name__ == "__main__":
    main()
