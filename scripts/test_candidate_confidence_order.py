"""Offline six-image smoke test for classifier-confidence candidate ordering."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hyperbolic_embeddings import HierarchyBuilder, PoincareEmbedder, rank_diseases_by_hierarchy
from image_classifier import (
    CONFUSABLE_GROUPS,
    CROP_THRESHOLDS,
    ImageClassifier,
    load_image,
)
from rag_retrieval import HybridRetriever
from safety_policy import (
    build_unconfirmed_response,
    order_candidates_by_classifier_confidence,
)
from translation import translate_answer_to_tamil


CACHE = ROOT / "experiment_results_v4" / "policy_innerval" / "inner_val_predictions.csv"
DATA_ROOT = ROOT.parent / "New_Data_split_v3" / "inner_val"
REQUIRED_CLASSES = (
    "Tomato Septoria",
    "Tomato Early Blight",
    "Tomato Spider Mites",
    "Tomato Target Spot",
)
EXTRA_CLASSES = ("Tomato Septoria", "Tomato Target Spot")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def is_ambiguous_cached(row: dict[str, str]) -> bool:
    confusable_labels = {
        label
        for group in CONFUSABLE_GROUPS
        for label in group
    }
    if row["top1"] in confusable_labels:
        return True
    crop = row["top1"].split(" ", 1)[0]
    return float(row["top1_calibrated_conf"]) < CROP_THRESHOLDS.get(crop, 0.7)


def choose_six() -> list[dict[str, str]]:
    with CACHE.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["file"])
    chosen: list[dict[str, str]] = []
    used: set[str] = set()
    for class_name in REQUIRED_CLASSES + EXTRA_CLASSES:
        row = next(
            (
                item for item in rows
                if item["true"] == class_name
                and item["file"] not in used
                and is_ambiguous_cached(item)
            ),
            None,
        )
        if row is None:
            raise RuntimeError(
                f"No cached ambiguous inner_val example for {class_name}"
            )
        path = Path(row["file"]).resolve()
        if DATA_ROOT.resolve() not in path.parents or not path.is_file():
            raise RuntimeError(f"Test image is missing or outside inner_val: {path}")
        chosen.append(row)
        used.add(row["file"])
    return chosen


def contains_dose_or_product_advice(text: str) -> bool:
    text = re.sub(r"do not apply[^.]*\.", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"treatment advice is withheld[^.]*\.",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return bool(re.search(
        r"(?:dosage\s*:|\b(?:kg|g|ml|l)/(?:ha|acre|l)|"
        r"\b\d+\s*days?\s*(?:interval|apart)|"
        r"\b(?:apply|spray|use)\b[^.]{0,80}"
        r"\b(?:fungicide|pesticide|product|chemical)\b|"
        r"\b(?:fungicide|pesticide|product|chemical)\b"
        r"[^.]{0,80}\b(?:apply|spray)\b)",
        text,
        flags=re.IGNORECASE,
    ))


def main() -> None:
    selected = choose_six()
    classifier = ImageClassifier()
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))

    print(
        "file | true class | predicted class | candidates (calibrated probability) "
        "| dose/product advice"
    )
    print("--- | --- | --- | --- | ---")
    for cached in selected:
        result = classifier.classify_image(cached["file"])
        if result.status not in {"needs_confirmation", "uncertain"}:
            raise AssertionError(
                f"Selected image is not unconfirmed: {cached['file']} ({result.status})"
            )
        if result.candidate_probabilities != sorted(
            result.candidate_probabilities,
            key=lambda item: item[1],
            reverse=True,
        ):
            raise AssertionError(
                f"Classifier candidates are not probability ordered: {cached['file']}"
            )
        probability_map = dict(result.candidate_probabilities)
        disease_names = [name for name, _ in result.candidate_diseases]
        if set(disease_names) != set(probability_map):
            raise AssertionError("Candidate probability field does not cover each candidate")
        raw_probs = classifier.model.predict(
            load_image(cached["file"])[None, ...],
            verbose=0,
        )[0]
        raw_probs = raw_probs / raw_probs.sum()
        calibrated_probs = classifier._calibrate(raw_probs)
        class_indices = {
            label: index for index, label in enumerate(classifier.class_names)
        }
        for disease, probability in result.candidate_probabilities:
            label = f"{result.crop} {disease}"
            if abs(probability - float(calibrated_probs[class_indices[label]])) > 1e-7:
                raise AssertionError(
                    f"Candidate probability is not the calibrated class probability: {label}"
                )
        candidates = [
            (name, probability_map[name])
            for name in disease_names
        ]
        response, _ = build_unconfirmed_response(
            result.crop,
            candidates,
            retriever,
        )
        if contains_dose_or_product_advice(response):
            raise AssertionError(f"Unconfirmed response contains treatment advice: {cached['file']}")
        rendered_candidates = "; ".join(
            f"{result.crop} {name}={probability_map[name]:.6f}"
            for name in disease_names
        )
        print(
            f"{Path(cached['file']).name} | {cached['true']} | "
            f"{result.raw_label} | {rendered_candidates} | no"
        )

    tie_order = order_candidates_by_classifier_confidence(
        ["Septoria", "Verticillium Wilt"],
        {"Septoria": 0.5000, "Verticillium Wilt": 0.5005},
        ["Verticillium Wilt", "Septoria"],
    )
    if tie_order != ["Verticillium Wilt", "Septoria"]:
        raise AssertionError(f"Ranking tie-breaker was not applied: {tie_order}")
    separated_order = order_candidates_by_classifier_confidence(
        ["Septoria", "Verticillium Wilt"],
        {"Septoria": 0.5010, "Verticillium Wilt": 0.5000},
        ["Verticillium Wilt", "Septoria"],
    )
    if separated_order != ["Septoria", "Verticillium Wilt"]:
        raise AssertionError(f"Ranking overrode non-tied probabilities: {separated_order}")

    embedder = PoincareEmbedder(dim=5, seed=42)
    embedder.fit(HierarchyBuilder.build_edges(retriever.documents), epochs=200, lr=0.01)
    ranking = rank_diseases_by_hierarchy(
        embedder,
        "Tomato",
        ["Septoria", "Verticillium Wilt"],
    )
    ranking_order = [name for name, _ in sorted(ranking, key=lambda item: item[1], reverse=True)]
    ranked_near_tie = order_candidates_by_classifier_confidence(
        ["Septoria", "Verticillium Wilt"],
        {"Septoria": 0.5000, "Verticillium Wilt": 0.5005},
        ranking_order,
    )
    if ranked_near_tie != ranking_order:
        raise AssertionError("Existing hyperbolic rank did not break a near-tie")

    class TamilTranslation:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "நோய் உறுதியாகத் தெரியவில்லை. வேட்பாளர்கள் வகைப்படுத்தி நம்பிக்கையின்படி வரிசைப்படுத்தப்பட்டுள்ளனர். தயவுசெய்து ஒன்றை உறுதிப்படுத்தவும்."

    static_text = (
        "The diagnosis is not certain, so treatment advice is withheld until you "
        "confirm a candidate.\nCandidates are ordered by classifier confidence "
        "(highest first):\nChoose one candidate to request disease-specific advice."
    )
    translated, passed = translate_answer_to_tamil(
        static_text,
        static_text,
        TamilTranslation(),
    )
    if not passed or not translated.startswith("நோய்"):
        raise AssertionError("Tamil answer translation path failed for static text")
    print("Tie-breaker: near-tie passed; probability gap >= 0.001 preserved classifier order.")
    print("Tamil static-response translation: passed with offline translator stub.")


if __name__ == "__main__":
    main()
