"""Offline checks for fixed Tamil output and script-safe translation fallback."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from explainability import build_why_this_result
from image_classifier import EXPECTED_CLASS_NAMES, LABEL_MAP
from rag_retrieval import HybridRetriever
from safety_policy import build_unconfirmed_response
from tamil_glossary import (
    CROP_NAMES_TA,
    FIXED_TAMIL_STRINGS,
    DISEASE_NAMES_TA,
    is_valid_tamil_translation,
    tamil_candidate_name,
)


REQUIRED_FIXED_KEYS = {
    "needs_confirmation",
    "uncertain",
    "candidate_heading",
    "best_match_tag",
    "also_possible_tag",
    "confirm_flow_accuracy_line",
    "symptoms_heading",
    "favourable_conditions_heading",
    "safe_steps",
    "choose_candidate",
    "none_of_these_button",
    "crop_mismatch",
    "not_a_target_leaf",
    "not_sure",
    "why_healthy",
    "why_needs_confirmation",
    "why_uncertain",
    "why_identified",
    "candidate_diseases_generic",
    "why_heading",
    "dose_gate_notice",
    "phi_label_notice",
    "healthy_caveat",
    "candidate_prompt",
    "known_symptoms_heading",
}
STAT_FILE = ROOT / "experiment_results_v4" / "policy_innerval" / "confirm_flow_stat.txt"


def _check_fixed_strings() -> None:
    missing = REQUIRED_FIXED_KEYS.difference(FIXED_TAMIL_STRINGS)
    if missing:
        raise AssertionError(f"Fixed Tamil strings missing: {sorted(missing)}")
    for name, text in FIXED_TAMIL_STRINGS.items():
        if not is_valid_tamil_translation(text):
            raise AssertionError(f"Fixed string contains a non-Tamil/non-Latin script: {name}")


def _check_validator() -> None:
    if is_valid_tamil_translation("இலை 유사"):
        raise AssertionError("The script validator accepted Korean text.")
    if not is_valid_tamil_translation("தக்காளி leaf, 25% (42°C)."):
        raise AssertionError("The script validator rejected ordinary Tamil and English.")


def _check_all_classifier_labels() -> None:
    if len(EXPECTED_CLASS_NAMES) != 17:
        raise AssertionError(f"Expected 17 classifier labels, found {len(EXPECTED_CLASS_NAMES)}")
    if not DISEASE_NAMES_TA:
        raise AssertionError("No disease glossary entries were loaded.")
    for class_name in EXPECTED_CLASS_NAMES:
        crop, disease = LABEL_MAP[class_name]
        label = tamil_candidate_name(crop, disease)
        if not label.startswith(f"{CROP_NAMES_TA[crop]} — "):
            raise AssertionError(f"Crop was not localized for {class_name}: {label}")
        if not any("\u0B80" <= char <= "\u0BFF" for char in label):
            raise AssertionError(f"Disease name was not localized for {class_name}: {label}")


def _check_per_item_fallback() -> None:
    import web_app

    class ScriptMixTranslator:
        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def translate(self, text: str) -> tuple[str, bool]:
            self.calls[text] = self.calls.get(text, 0) + 1
            if text == "First line":
                return ("இலை 유사", False) if self.calls[text] == 1 else ("முதல் வரி", True)
            if text == "Second line":
                return "இலை 유사", False
            return {
                "Header line": "சரிபார்க்கப்பட்ட சூழல் Tomato Rice Leaf Blast",
                "Source one": "மூலம்: KB source",
                "Source two": "மூலம்: Official source",
                "Orphan units": "ஒரு kg விதைக்கு; per kg seed; per acre; 10 g per acre",
            }[text], True

    previous_client = web_app.llm_client
    translator = ScriptMixTranslator()
    web_app.llm_client = translator
    previous_translate = web_app.translate_answer_to_tamil

    def mock_translate(text: str, _context: str, _client: object) -> tuple[str, bool]:
        return translator.translate(text)

    web_app.translate_answer_to_tamil = mock_translate
    result = {
        "answer": (
            "First line\nSecond line\nHeader line\nSource one\nSource two\nOrphan units"
        )
    }
    try:
        web_app._translate_result_to_tamil(result)
    finally:
        web_app.llm_client = previous_client
        web_app.translate_answer_to_tamil = previous_translate

    answer = result["answer"]
    if not answer.startswith("முதல் வரி\nSecond line\nதகவல் ஆதாரம் தக்காளி குலை நோய்"):
        raise AssertionError(f"Retry or Tamil glossary localization failed: {answer!r}")
    if translator.calls != {
        "First line": 2,
        "Second line": 2,
        "Header line": 1,
        "Source one": 1,
        "Source two": 1,
        "Orphan units": 1,
    }:
        raise AssertionError(f"Translation was not retried once per failed line: {translator.calls!r}")
    if result["translation_safety_passed"]:
        raise AssertionError("The translation safety flag should record the rejected line.")
    if answer.count("மூலம்:") != 1 or "KB source; Official source" not in answer:
        raise AssertionError(f"Tamil source heading was not consolidated: {answer!r}")
    if "சரிபார்க்கப்பட்ட சூழல்" in answer or "Tomato" in answer or "Rice Leaf Blast" in answer:
        raise AssertionError(f"English header or glossary names remained untranslated: {answer!r}")
    if "ஒரு kg விதைக்கு" in answer or "per kg seed" in answer or "per acre;" in answer:
        raise AssertionError(f"Orphan units remained in the answer: {answer!r}")
    if "10 g per acre" not in answer:
        raise AssertionError(f"A unit phrase with a preceding dose was removed: {answer!r}")


def _displayed_accuracy_percent() -> int:
    text = STAT_FILE.read_text(encoding="utf-8")
    match = re.search(
        r"Displayed needs_confirmation value X:\s*(\d+)%",
        text,
    )
    if not match:
        raise AssertionError("Displayed needs_confirmation value is missing from confirm_flow_stat.txt")
    return int(match.group(1))


def _assert_no_number_or_percent(text: str, label: str) -> None:
    if "%" in text or re.search(r"\d", text):
        raise AssertionError(f"{label} unexpectedly contains a number or percentage: {text!r}")


def _check_observation_echo() -> None:
    import web_app

    observations = ("yellowing leaf", "brown spot on leaf")
    for observation in observations:
        response = (
            "[UNVERIFIED / UNAVAILABLE]\n"
            f"Please consult your local agriculture officer. (Farmer's question: \"{observation}\")"
        )
        cleaned = web_app._remove_farmer_question_echo(response)
        if observation in cleaned:
            raise AssertionError(f"Farmer text remained at the end of the response: {cleaned!r}")
        payload = {"answer": cleaned, "status": "abstain"}
        if "original_question" in payload or observation in repr(payload):
            raise AssertionError(f"Free-text observation leaked into payload: {payload!r}")


def _print_needs_confirmation_response() -> None:
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
    candidate = next(
        (
            document.disease
            for document in retriever.documents
            if document.crop == "Rice"
            and document.disease.casefold() in {"leaf blast", "rice leaf blast"}
        ),
        None,
    )
    if candidate is None:
        raise AssertionError("No Rice Leaf Blast KB candidate was found for the offline response.")
    second_candidate = next(
        (
            document.disease
            for document in retriever.documents
            if document.crop == "Rice"
            and document.disease.casefold() in {"brown spot", "rice brown spot"}
        ),
        None,
    )
    if second_candidate is None:
        raise AssertionError("No Rice Brown Spot KB candidate was found for the offline response.")
    response, candidate_data = build_unconfirmed_response(
        "Rice",
        [(candidate, 0.8), (second_candidate, 0.2)],
        retriever,
        status="needs_confirmation",
        language="ta",
    )
    if not response.startswith(FIXED_TAMIL_STRINGS["needs_confirmation"]):
        raise AssertionError("The Tamil needs_confirmation response has the wrong fixed opening.")
    if FIXED_TAMIL_STRINGS["safe_steps"] not in response:
        raise AssertionError("The Tamil needs_confirmation response omitted fixed safe steps.")
    if len(candidate_data) != 2 or not candidate_data[0]["label"].startswith("நெல் — "):
        raise AssertionError("Rice disease candidate was not rendered in Tamil.")
    expected_percent = _displayed_accuracy_percent()
    expected_accuracy = FIXED_TAMIL_STRINGS["confirm_flow_accuracy_line"].replace(
        "W", str(100 - expected_percent)
    ) + " " + FIXED_TAMIL_STRINGS["symptoms_above_instruction"]
    if response.count(expected_accuracy) != 1:
        raise AssertionError("Tamil accuracy line is missing or differs from confirm_flow_stat.txt.")
    expected_tags = (
        FIXED_TAMIL_STRINGS["best_match_tag"],
        FIXED_TAMIL_STRINGS["also_possible_tag"],
    )
    if tuple(item.get("tag") for item in candidate_data) != expected_tags:
        raise AssertionError("Tamil candidate tags or order changed.")
    if any(f"{tag}:" not in response for tag in expected_tags):
        raise AssertionError("Tamil candidate tags are missing from the static response.")

    uncertain_response, uncertain_data = build_unconfirmed_response(
        "Rice",
        [(candidate, 0.8)],
        retriever,
        status="uncertain",
        language="ta",
    )
    if expected_accuracy in uncertain_response or "%" in uncertain_response:
        raise AssertionError("Tamil accuracy percentage appeared in an uncertain response.")
    if FIXED_TAMIL_STRINGS["also_possible_tag"] in uncertain_response:
        raise AssertionError("A second-candidate tag appeared with only one uncertain candidate.")
    if not uncertain_data or uncertain_data[0].get("tag") != FIXED_TAMIL_STRINGS["best_match_tag"]:
        raise AssertionError("Uncertain Tamil candidate is missing its first-list tag.")
    _assert_no_number_or_percent(uncertain_response, "Tamil uncertain response")
    for label, text in (
        ("Tamil crop mismatch", FIXED_TAMIL_STRINGS["crop_mismatch"].format(
            predicted_crop="தக்காளி", declared_crop="நெல்"
        )),
        ("Tamil OOD", FIXED_TAMIL_STRINGS["not_a_target_leaf"]),
        ("Tamil not-sure", FIXED_TAMIL_STRINGS["not_sure"]),
    ):
        _assert_no_number_or_percent(text, label)

    why = build_why_this_result(
        {"status": "needs_confirmation", "candidates": [candidate]},
        "needs_confirmation",
        "Rice",
        None,
        retriever,
    )
    if not is_valid_tamil_translation(why["why_this_answer_tamil"]):
        raise AssertionError("The fixed needs_confirmation explanation is not valid Tamil output.")
    fixed_why_cases = (
        build_why_this_result({"status": "healthy"}, "healthy", "Rice", None, retriever),
        build_why_this_result({"status": "uncertain"}, "uncertain", "Potato", None, retriever),
        build_why_this_result(
            {"status": "identified"},
            "direct_match",
            "Rice",
            "Leaf Blast",
            retriever,
        ),
        build_why_this_result(
            {"status": "identified"},
            "crop_mismatch",
            "Tomato",
            None,
            retriever,
            existing_message="The photo looks like a tomato leaf, but you selected rice.",
        ),
        build_why_this_result(
            {"status": "not_a_target_leaf"},
            "not_a_target_leaf",
            None,
            None,
            retriever,
            existing_message="Not a target leaf.",
        ),
    )
    for fixed_why in fixed_why_cases:
        if not is_valid_tamil_translation(fixed_why["why_this_answer_tamil"]):
            raise AssertionError(f"A fixed status explanation contains another script: {fixed_why!r}")

    print("===== Full Tamil needs_confirmation response =====")
    print(response)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _check_fixed_strings()
    _check_validator()
    _check_all_classifier_labels()
    _check_per_item_fallback()
    _check_observation_echo()
    _print_needs_confirmation_response()
    print("Fixed strings, 17 disease labels, Tamil script validation, per-item fallback, and observation checks: PASS")


if __name__ == "__main__":
    main()
