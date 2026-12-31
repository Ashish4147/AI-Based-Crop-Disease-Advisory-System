"""Synthetic offline tests for the frozen safety policy; no model is loaded."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import image_classifier as image_classifier_module
from image_classifier import (
    CONFUSABLE_GROUPS,
    CROP_THRESHOLDS,
    EXPECTED_CLASS_NAMES,
    GROUP_RELEASED_CLASSES,
    ImageClassifier,
)
from llm_responder import MockLLMClient, generate_healthy_response, generate_response
from nasa_power_client import MockNASAPowerClient
from rag_retrieval import HybridRetriever, get_evidence
from recommendation_engine import build_recommendation
from safety_policy import (
    append_healthy_caveat,
    build_unconfirmed_response,
    order_candidates_by_classifier_confidence,
)
from weather_candidate_ranking import rank_candidates
from weather_provider import MockWeatherProvider


CACHE = ROOT / "experiment_results_v4" / "policy_innerval" / "inner_val_predictions.csv"
REQUIRED = [
    r"Rice_Brown Spot__aug_0_96",
    r"Tomato___Spider_mites.*FL 1546",
    r"Rice_Bacterial Leaf Blight__IMG_20231018_144000",
    r"Tomato___Early_blight__.*RS_Erly.B 7782",
    r"Tomato___Target_Spot__.*FL 8183",
]
CORRECT_CLASSES = [
    "Tomato Septoria",
    "Tomato Early Blight",
    "Rice Leaf Blast",
    "Potato Healthy",
    "Tomato Healthy",
]


def classify_synthetic_probabilities(probabilities: dict[str, float]):
    values = np.zeros(len(EXPECTED_CLASS_NAMES), dtype=np.float64)
    for label, probability in probabilities.items():
        values[EXPECTED_CLASS_NAMES.index(label)] = probability

    class FixedModel:
        def predict(self, _inputs, verbose=0):
            return values.reshape(1, -1)

    classifier = ImageClassifier.__new__(ImageClassifier)
    classifier.model = FixedModel()
    classifier.class_names = list(EXPECTED_CLASS_NAMES)
    classifier.temperature = 1.0
    classifier.ood_gate = None
    original_load_image = image_classifier_module.load_image
    image_classifier_module.load_image = lambda _path: np.zeros((224, 224, 3), dtype=np.float32)
    try:
        return classifier.classify_image("synthetic-inner-val-policy-test.jpg")
    finally:
        image_classifier_module.load_image = original_load_image


def test_rice_group_policy() -> None:
    if ("Rice Brown Spot", "Rice Leaf Blast") not in CONFUSABLE_GROUPS:
        raise AssertionError("The selected Rice Brown Spot/Leaf Blast group is missing")
    high_group = classify_synthetic_probabilities({
        "Rice Leaf Blast": 0.92,
        "Rice Brown Spot": 0.04,
        "Rice Bacterial Leaf Blight": 0.02,
        "Rice Healthy": 0.02,
    })
    low_confidence_brown_spot = classify_synthetic_probabilities({
        "Rice Brown Spot": 0.84,
        "Rice Leaf Blast": 0.06,
        "Rice Bacterial Leaf Blight": 0.05,
        "Rice Healthy": 0.05,
    })
    high_confidence_brown_spot = classify_synthetic_probabilities({
        "Rice Brown Spot": 0.92,
        "Rice Leaf Blast": 0.04,
        "Rice Bacterial Leaf Blight": 0.02,
        "Rice Healthy": 0.02,
    })
    if high_group.status != "needs_confirmation":
        raise AssertionError("High-confidence Rice Leaf Blast bypassed group confirmation")
    if high_confidence_brown_spot.status != "needs_confirmation":
        raise AssertionError("High-confidence Rice Brown Spot bypassed group confirmation")
    if low_confidence_brown_spot.status != "needs_confirmation":
        raise AssertionError("Low-confidence Rice Brown Spot did not follow the group rule")

    low_outside_group = classify_synthetic_probabilities({
        "Rice Bacterial Leaf Blight": 0.84,
        "Rice Brown Spot": 0.06,
        "Rice Leaf Blast": 0.05,
        "Rice Healthy": 0.05,
    })
    high_outside_group = classify_synthetic_probabilities({
        "Rice Bacterial Leaf Blight": 0.93,
        "Rice Brown Spot": 0.03,
        "Rice Leaf Blast": 0.02,
        "Rice Healthy": 0.00,
    })
    if low_outside_group.status != "uncertain":
        raise AssertionError("Rice outside the group bypassed the 0.90 threshold below threshold")
    if high_outside_group.status != "direct_match":
        raise AssertionError("Rice outside the group failed to pass the 0.90 threshold above threshold")
    if CROP_THRESHOLDS["Rice"] != 0.90:
        raise AssertionError("Rice threshold was not restored to 0.90")
    print("Rice policy tests: Brown Spot and Leaf Blast require confirmation at high confidence.")


def test_tomato_threshold_policy() -> None:
    low_confidence_non_group = classify_synthetic_probabilities({
        "Tomato Mosaic Virus": 0.89,
        "Tomato Late Blight": 0.05,
        "Tomato Healthy": 0.03,
        "Tomato Leaf Mold": 0.03,
    })
    high_confidence_non_group = classify_synthetic_probabilities({
        "Tomato Mosaic Virus": 0.92,
        "Tomato Late Blight": 0.04,
        "Tomato Healthy": 0.02,
        "Tomato Leaf Mold": 0.02,
    })
    high_confidence_confusable = classify_synthetic_probabilities({
        "Tomato Early Blight": 0.96,
        "Tomato Target Spot": 0.02,
        "Tomato Healthy": 0.01,
        "Tomato Late Blight": 0.01,
    })
    high_confidence_released_septoria = classify_synthetic_probabilities({
        "Tomato Septoria": 0.96,
        "Tomato Early Blight": 0.02,
        "Tomato Healthy": 0.01,
        "Tomato Late Blight": 0.01,
    })
    high_confidence_released_spider_mites = classify_synthetic_probabilities({
        "Tomato Spider Mites": 0.96,
        "Tomato Target Spot": 0.02,
        "Tomato Healthy": 0.01,
        "Tomato Late Blight": 0.01,
    })
    high_confidence_nonreleased = classify_synthetic_probabilities({
        "Tomato Verticillium Wilt": 0.96,
        "Tomato Septoria": 0.02,
        "Tomato Healthy": 0.01,
        "Tomato Late Blight": 0.01,
    })
    high_confidence_nonreleased_target_spot = classify_synthetic_probabilities({
        "Tomato Target Spot": 0.96,
        "Tomato Early Blight": 0.02,
        "Tomato Healthy": 0.01,
        "Tomato Late Blight": 0.01,
    })
    low_confidence_released_septoria = classify_synthetic_probabilities({
        "Tomato Septoria": 0.89,
        "Tomato Early Blight": 0.05,
        "Tomato Healthy": 0.03,
        "Tomato Late Blight": 0.03,
    })
    if low_confidence_non_group.status != "uncertain":
        raise AssertionError("Tomato prediction below the 0.90 threshold bypassed confirmation")
    if high_confidence_non_group.status != "direct_match":
        raise AssertionError("Tomato prediction above the 0.90 threshold did not become direct")
    if CROP_THRESHOLDS["Tomato"] != 0.90:
        raise AssertionError("Tomato threshold was not restored to 0.90")
    if GROUP_RELEASED_CLASSES != {"Tomato Septoria", "Tomato Spider Mites"}:
        raise AssertionError("Released grouped classes do not match the inner_val rule")
    if high_confidence_confusable.status != "needs_confirmation":
        raise AssertionError("Unreleased Tomato Early Blight bypassed confirmation")
    if high_confidence_released_septoria.status != "direct_match":
        raise AssertionError("Released Tomato Septoria did not become direct above threshold")
    if high_confidence_released_spider_mites.status != "direct_match":
        raise AssertionError("Released Tomato Spider Mites did not become direct above threshold")
    if high_confidence_nonreleased.status != "needs_confirmation":
        raise AssertionError("Unreleased Tomato Verticillium Wilt bypassed confirmation")
    if high_confidence_nonreleased_target_spot.status != "needs_confirmation":
        raise AssertionError("Unreleased Tomato Target Spot bypassed confirmation")
    if low_confidence_released_septoria.status != "uncertain":
        raise AssertionError("Released Tomato Septoria below threshold bypassed uncertainty")
    print(
        "Tomato policy tests: threshold is 0.90; Septoria and Spider Mites are released; "
        "other grouped classes still confirm."
    )


def choose_rows(rows: list[dict]) -> list[dict]:
    chosen: list[dict] = []
    chosen_paths: set[str] = set()
    for pattern in REQUIRED:
        matches = sorted(
            (row for row in rows if re.search(pattern, row["file"], flags=re.IGNORECASE)),
            key=lambda row: len(row["file"]),
        )
        if not matches:
            raise RuntimeError(f"Required inner_val image was not found: {pattern}")
        row = matches[0]
        chosen.append(row)
        chosen_paths.add(row["file"])

    # Three correct examples per requested class gives 15 correct images plus
    # the five named residual-error images = 20 total.
    for class_name in CORRECT_CLASSES:
        matches = [
            row for row in rows
            if row["true"] == class_name
            and row["top1"] == class_name
            and row["file"] not in chosen_paths
        ]
        if len(matches) < 3:
            raise RuntimeError(f"Fewer than three correct inner_val images for {class_name}")
        for row in matches[:3]:
            chosen.append(row)
            chosen_paths.add(row["file"])
    if len(chosen) != 20:
        raise RuntimeError(f"Expected 20 selected images, got {len(chosen)}")
    return chosen


def treatment_advice_present(text: str) -> bool:
    """Detect actionable treatment leakage, not a safety prohibition."""
    text = re.sub(r"do not apply[^.]*\.", "", text, flags=re.IGNORECASE)
    text = re.sub(r"treatment advice is withheld[^.]*\.", "", text, flags=re.IGNORECASE)
    return bool(re.search(
        r"(?:dosage\s*:|\b(?:kg|g|ml|l)/(?:ha|acre|l)|\b\d+\s*days?\s*(?:interval|apart)|"
        r"\b(?:apply|spray|use)\b[^.]{0,80}\b(?:fungicide|pesticide|product|chemical)\b|"
        r"\b(?:fungicide|pesticide)\b[^.]{0,80}\b(?:apply|spray|use)\b)",
        text,
        flags=re.IGNORECASE,
    ))


def main() -> None:
    test_rice_group_policy()
    test_tomato_threshold_policy()
    print("test_frozen_safety_policy.py: PASS (synthetic probabilities; no model inference)")


if __name__ == "__main__":
    main()
