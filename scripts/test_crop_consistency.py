from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safety_policy import (
    UNCONFIRMED_NONE_OF_THESE_MESSAGE,
    UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL,
    apply_crop_consistency,
    crop_mismatch_message,
    crop_mismatch_message_tamil,
)
from scripts.test_frozen_safety_policy import classify_synthetic_probabilities


def _assert_no_disease_dose_or_product_text(text: str) -> None:
    lowered = text.casefold()
    forbidden = (
        "disease", "diagnos", "dose", "dosage", "fungicide", "pesticide",
        "product", "chemical", "spray", "kg", "ml", "g/", "days",
    )
    if any(token in lowered for token in forbidden):
        raise AssertionError(f"Forbidden disease/dose/product text found: {text}")
    if re.search(r"\b\d+(?:\.\d+)?\b", text):
        raise AssertionError(f"Numeric dose-like text found: {text}")


def test_matching_crop_preserves_today_result() -> None:
    result = classify_synthetic_probabilities({
        "Tomato Late Blight": 0.96,
        "Tomato Early Blight": 0.02,
        "Tomato Healthy": 0.02,
    })
    gated_status = apply_crop_consistency(result.status, result.crop, "Tomato")
    if result.status != "direct_match" or result.disease != "Late Blight":
        raise AssertionError(f"Unexpected fixed-vector baseline result: {result}")
    if gated_status != result.status:
        raise AssertionError(f"Matching crop changed the existing status: {gated_status}")


def test_mismatch_abstains_without_sensitive_advice() -> None:
    result = classify_synthetic_probabilities({
        "Tomato Late Blight": 0.96,
        "Tomato Early Blight": 0.02,
        "Tomato Healthy": 0.02,
    })
    gated_status = apply_crop_consistency(result.status, result.crop, "Potato")
    message = crop_mismatch_message(result.crop, "Potato")
    if gated_status != "crop_mismatch":
        raise AssertionError(f"Crop mismatch did not gate the answer: {gated_status}")
    if "tomato" not in message.lower() or "potato" not in message.lower():
        raise AssertionError(f"Crop names missing from mismatch message: {message}")
    _assert_no_disease_dose_or_product_text(message)


def test_ood_status_has_priority() -> None:
    if apply_crop_consistency("not_a_target_leaf", "Tomato", "Potato") != "not_a_target_leaf":
        raise AssertionError("Crop mismatch overrode the OOD status")


def test_missing_crop_preserves_today_behaviour() -> None:
    for status, predicted in (("direct_match", "Tomato"), ("uncertain", "Tomato"), ("healthy", "Rice")):
        if apply_crop_consistency(status, predicted, None) != status:
            raise AssertionError(f"Missing crop changed status {status}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    test_matching_crop_preserves_today_result()
    test_mismatch_abstains_without_sensitive_advice()
    test_ood_status_has_priority()
    test_missing_crop_preserves_today_behaviour()

    print("Crop-consistency tests: PASS")
    print("\nCROP MISMATCH ENGLISH")
    print(crop_mismatch_message("Tomato", "Potato"))
    print("\nCROP MISMATCH TAMIL")
    print(crop_mismatch_message_tamil("Tomato", "Potato"))
    print("\nNONE-OF-THESE ENGLISH")
    print(UNCONFIRMED_NONE_OF_THESE_MESSAGE)
    print("\nNONE-OF-THESE TAMIL")
    print(UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL)


if __name__ == "__main__":
    main()
