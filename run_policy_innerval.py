"""Evaluation-only confusable-group policy analysis on inner_val.

This script imports the frozen ImageClassifier and calls its exact
preprocessing, model-loading, calibration, and classification path.  It does
not modify production code, model files, datasets, or split files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from image_classifier import (
    CLASSIFIER_CONFIDENCE_THRESHOLD,
    ImageClassifier,
    PAIR_AMBIGUITY_MARGIN,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent / "New_Data_split_v3"
MANIFEST_PATH = DATA_ROOT / "split_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiment_results_v4" / "policy_innerval"
PREDICTIONS_PATH = OUTPUT_DIR / "inner_val_predictions.csv"
POLICY_TABLE_PATH = OUTPUT_DIR / "policy_table.csv"
RESIDUAL_ERRORS_PATH = OUTPUT_DIR / "residual_errors.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"

EXPECTED_INNER_VAL_COUNT = 2649
EXPECTED_RAW_ACCURACY = 0.975085
RAW_ACCURACY_TOLERANCE = 0.002
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
POLICIES = ("P0", "P1", "P2")

GROUPS = {
    "G1": frozenset({"Tomato Septoria", "Tomato Verticillium Wilt"}),
    "G2": frozenset({"Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"}),
    "G3": frozenset({"Tomato Spider Mites", "Tomato Target Spot"}),
    "G4": frozenset({"Rice Bacterial Leaf Blight", "Rice Leaf Blast", "Rice Brown Spot"}),
}

GROUPS_BY_LABEL = defaultdict(list)
for group_name, labels in GROUPS.items():
    for label in labels:
        GROUPS_BY_LABEL[label].append(group_name)


def crop_of(label: str) -> str:
    return label.split(" ", 1)[0]


def is_healthy(label: str) -> bool:
    return label.endswith(" Healthy")


def resolve_actual_file(row: dict) -> Path:
    class_dir = DATA_ROOT / "inner_val" / row["class"]
    manifest_name = Path(row["relative_source_path"]).name
    candidates = sorted(class_dir.glob("*" + manifest_name))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one actual file for {row['relative_source_path']} "
            f"under {class_dir}; found {len(candidates)}"
        )
    actual = candidates[0]
    digest = hashlib.md5(actual.read_bytes()).hexdigest()
    if row.get("md5") and digest.lower() != row["md5"].lower():
        raise RuntimeError(f"MD5 mismatch for resolved file: {actual}")
    return actual.resolve()


def derive_variant(row: dict, actual_file: Path) -> str:
    manifest_variant = (row.get("variant_key") or "").split("|", 1)[0].strip().lower()
    if manifest_variant in {"aug", "phone", "other"}:
        return manifest_variant
    name = actual_file.name.lower()
    if re.search(r"(?:^|[_\- ])aug(?:[_\- ]|$)", name):
        return "aug"
    if "phone" in name:
        return "phone"
    return "other"


def run_inference(inner_rows: list[dict]) -> tuple[list[dict], ImageClassifier, float]:
    classifier = ImageClassifier()
    predictions = []
    errors = []
    for row_number, manifest_row in enumerate(inner_rows, start=1):
        try:
            actual_file = resolve_actual_file(manifest_row)
            result = classifier.classify_image(actual_file)
            top3 = list(result.top3)
            if len(top3) != 3:
                raise RuntimeError(f"Expected 3 calibrated predictions, got {len(top3)}")
            predictions.append({
                "file": str(actual_file),
                "true": manifest_row["class"],
                "top1": top3[0][0],
                "top1_calibrated_conf": float(top3[0][1]),
                "top2": top3[1][0],
                "top2_conf": float(top3[1][1]),
                "top3": top3[2][0],
                "top3_conf": float(top3[2][1]),
                "variant": derive_variant(manifest_row, actual_file),
            })
        except Exception as error:
            errors.append(f"row {row_number} ({manifest_row.get('relative_source_path')}): {error}")
            raise RuntimeError("Inference failed; no policy outputs were written.\n" + "\n".join(errors)) from error

    raw_correct = sum(row["top1"] == row["true"] for row in predictions)
    raw_accuracy = raw_correct / len(predictions)
    return predictions, classifier, raw_accuracy


def group_candidate_set(top1: str, top2: str, policy: str) -> tuple[str, list[str]]:
    group_names = GROUPS_BY_LABEL.get(top1, [])
    if policy == "P2":
        for group_name in group_names:
            if top2 in GROUPS[group_name]:
                return "top2_same_group", sorted({top1, top2})
    union = set()
    for group_name in group_names:
        union.update(GROUPS[group_name])
    return "group_union", sorted(union)


def classify_policy(row: dict, threshold: float, policy: str) -> dict:
    top1 = row["top1"]
    top2 = row["top2"]
    confidence = row["top1_calibrated_conf"]
    grouped = top1 in GROUPS_BY_LABEL

    # The prompt's P1/P2 rule is an explicit override: any grouped top-1 is
    # sent to confirmation, even when its confidence is below the threshold.
    if policy in {"P1", "P2"} and grouped:
        candidate_mode, candidates = group_candidate_set(top1, top2, policy)
        status = "needs confirmation"
    elif confidence >= threshold:
        candidate_mode, candidates = "none", []
        status = "direct"
    else:
        candidate_mode, candidates = "none", []
        status = "uncertain"

    true_in_candidates = status == "needs confirmation" and row["true"] in candidates
    return {
        "status": status,
        "candidate_mode": candidate_mode,
        "candidate_set": candidates,
        "true_in_candidates": true_in_candidates,
        "direct_correct": status == "direct" and row["top1"] == row["true"],
        "direct_wrong": status == "direct" and row["top1"] != row["true"],
        "diseased_to_healthy_direct": (
            status == "direct" and not is_healthy(row["true"]) and is_healthy(row["top1"])
        ),
    }


def safe_rate(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def policy_metrics(predictions: list[dict], threshold: float, policy: str, scope: str) -> dict:
    scoped = predictions if scope == "Overall" else [row for row in predictions if crop_of(row["true"]) == scope]
    classified = [classify_policy(row, threshold, policy) for row in scoped]
    total = len(scoped)
    direct = [item for item in classified if item["status"] == "direct"]
    confirmation = [item for item in classified if item["status"] == "needs confirmation"]
    uncertain = [item for item in classified if item["status"] == "uncertain"]
    return {
        "threshold": threshold,
        "policy": policy,
        "scope": scope,
        "images": total,
        "direct_answer_count": len(direct),
        "direct_answer_coverage": safe_rate(len(direct), total),
        "direct_answer_accuracy": safe_rate(sum(item["direct_correct"] for item in direct), len(direct)),
        "wrong_direct_answers": sum(item["direct_wrong"] for item in direct),
        "needs_confirmation_count": len(confirmation),
        "needs_confirmation_rate": safe_rate(len(confirmation), total),
        "confirmation_can_fix_count": sum(item["true_in_candidates"] for item in confirmation),
        "confirmation_can_fix_rate": safe_rate(sum(item["true_in_candidates"] for item in confirmation), len(confirmation)),
        "confirmation_cannot_fix_count": sum(not item["true_in_candidates"] for item in confirmation),
        "confirmation_cannot_fix_rate": safe_rate(sum(not item["true_in_candidates"] for item in confirmation), len(confirmation)),
        "uncertain_count": len(uncertain),
        "uncertain_rate": safe_rate(len(uncertain), total),
        "diseased_to_healthy_direct_count": sum(item["diseased_to_healthy_direct"] for item in direct),
    }


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10f}"
    return value


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fields})


def pct(value) -> str:
    return "NA" if value is None else f"{100.0 * value:.2f}%"


def num(value) -> str:
    return "NA" if value is None else f"{value:.4f}"


def format_policy_table(rows: list[dict], scope: str) -> list[str]:
    lines = [
        f"scope: {scope}",
        "threshold | policy | direct_coverage | direct_accuracy | wrong_direct | needs_confirmation | can_fix | cannot_fix | uncertain | diseased_to_healthy_direct",
    ]
    for row in rows:
        if row["scope"] != scope:
            continue
        lines.append(
            f"{row['threshold']:.1f} | {row['policy']} | {pct(row['direct_answer_coverage'])} | "
            f"{pct(row['direct_answer_accuracy'])} | {row['wrong_direct_answers']} | "
            f"{pct(row['needs_confirmation_rate'])} ({row['needs_confirmation_count']}) | "
            f"{pct(row['confirmation_can_fix_rate'])} ({row['confirmation_can_fix_count']}) | "
            f"{pct(row['confirmation_cannot_fix_rate'])} ({row['confirmation_cannot_fix_count']}) | "
            f"{pct(row['uncertain_rate'])} ({row['uncertain_count']}) | "
            f"{row['diseased_to_healthy_direct_count']}"
        )
    return lines


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    inner_rows = [row for row in manifest_rows if row.get("split") == "inner_val"]
    if len(inner_rows) != EXPECTED_INNER_VAL_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_INNER_VAL_COUNT} inner_val rows, found {len(inner_rows)}")

    predictions, classifier, raw_accuracy = run_inference(inner_rows)
    if abs(raw_accuracy - EXPECTED_RAW_ACCURACY) > RAW_ACCURACY_TOLERANCE:
        raise RuntimeError(
            f"Sanity gate failed: raw top-1 accuracy {raw_accuracy:.6f}; "
            f"expected about {EXPECTED_RAW_ACCURACY:.6f} +/- {RAW_ACCURACY_TOLERANCE:.3f}."
        )

    prediction_fields = [
        "file", "true", "top1", "top1_calibrated_conf", "top2", "top2_conf",
        "top3", "top3_conf", "variant",
    ]
    write_csv(PREDICTIONS_PATH, predictions, prediction_fields)

    policy_rows = []
    for threshold in THRESHOLDS:
        for policy in POLICIES:
            for scope in ("Overall", "Potato", "Tomato", "Rice"):
                policy_rows.append(policy_metrics(predictions, threshold, policy, scope))
    policy_fields = [
        "threshold", "policy", "scope", "images", "direct_answer_count", "direct_answer_coverage",
        "direct_answer_accuracy", "wrong_direct_answers", "needs_confirmation_count",
        "needs_confirmation_rate", "confirmation_can_fix_count", "confirmation_can_fix_rate",
        "confirmation_cannot_fix_count", "confirmation_cannot_fix_rate", "uncertain_count",
        "uncertain_rate", "diseased_to_healthy_direct_count",
    ]
    write_csv(POLICY_TABLE_PATH, policy_rows, policy_fields)

    reference_threshold = 0.7
    reference_policy = "P1"
    residual_candidates = []
    for row in predictions:
        decision = classify_policy(row, reference_threshold, reference_policy)
        if decision["direct_wrong"]:
            residual_candidates.append({
                "file": row["file"],
                "true": row["true"],
                "pred": row["top1"],
                "conf": row["top1_calibrated_conf"],
                "threshold": reference_threshold,
                "policy": reference_policy,
                "status": decision["status"],
            })
    residual_candidates.sort(key=lambda row: (-row["conf"], row["file"]))
    residual_fields = ["file", "true", "pred", "conf", "threshold", "policy", "status"]
    write_csv(RESIDUAL_ERRORS_PATH, residual_candidates[:40], residual_fields)

    total_errors = sum(row["true"] != row["top1"] for row in predictions)
    p1_07_decisions = [classify_policy(row, 0.7, "P1") for row in predictions]
    covered_errors = sum(
        row["true"] != row["top1"] and decision["status"] in {"needs confirmation", "uncertain"}
        for row, decision in zip(predictions, p1_07_decisions)
    )

    class_counts = Counter(row["true"] for row in predictions)
    lines = [
        "Confusable-group confirmation policy analysis on inner_val",
        "Run configuration",
        f"timestamp_local: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"script: {Path(__file__).resolve()}",
        f"manifest: {MANIFEST_PATH}",
        f"model: {classifier.model_path}",
        f"temperature_file: {classifier.temperature_path}",
        f"temperature_T: {classifier.temperature:.16f}",
        "calibration: calibrated = p**(1/T), then renormalised",
        "preprocessing: image_classifier.load_image (RGB decode, resize 224x224, raw float32 0-255)",
        f"classifier_threshold_in_module: {CLASSIFIER_CONFIDENCE_THRESHOLD}",
        f"PAIR_AMBIGUITY_MARGIN: {PAIR_AMBIGUITY_MARGIN}",
        f"inner_val_images: {len(predictions)}",
        f"raw_top1_accuracy: {raw_accuracy:.6f}",
        f"raw_top1_errors: {total_errors}",
        "external_calls: 0",
        "validation_split_touched: no",
        "",
        "Inner-val class counts",
        "class | count",
    ]
    for label, count in sorted(class_counts.items()):
        lines.append(f"{label} | {count}")
    lines.extend(["", "Policy semantics", "P0 answers directly at or above threshold; otherwise uncertain."])
    lines.append("P1 sends every top-1 label in any fixed group to confirmation, overriding the threshold for that grouped prediction; candidate set is the union of all groups containing top-1.")
    lines.append("P2 uses top-2 as the candidate set only when top-1 and top-2 share a fixed group; otherwise it uses P1's union candidate set.")
    lines.append("")
    lines.append("Policy tables")
    for scope in ("Overall", "Potato", "Tomato", "Rice"):
        lines.extend(format_policy_table(policy_rows, scope))
        lines.append("")
    lines.extend([
        "Known-error coverage at P1 threshold 0.7",
        f"known_inner_val_errors: {total_errors}",
        f"errors_covered_by_confirmation_or_uncertain: {covered_errors}",
        f"errors_remaining_as_wrong_direct: {total_errors - covered_errors}",
        f"coverage_of_known_errors: {100 * covered_errors / total_errors:.2f}%" if total_errors else "coverage_of_known_errors: NA",
        "",
        "Residual-error output",
        f"reference_setting_for_residual_errors: P1 @ {reference_threshold:.1f} (analysis reference only; not applied to the app)",
        f"wrong_direct_residual_count: {len(residual_candidates)}",
        f"residual_rows_written: {min(40, len(residual_candidates))}",
        "",
        "Honest notes",
        "- The fixed groups cover only selected Tomato and Rice confusions. Errors whose true class is outside the relevant candidate group cannot be fixed by confirmation.",
        "- Examples of uncovered error types include diseased images predicted Healthy, such as Spider Mites to Healthy or Target Spot to Healthy, and Mosaic Virus to Spider Mites when the top-1 class is not in a group that contains the true class.",
        "- P1/P2 reduce direct coverage whenever a grouped top-1 is sent to confirmation; the policy table reports that cost at every threshold.",
        "- The residual CSV uses P1 at 0.7 only as a requested reference for listing errors; no final threshold or policy was applied to the application.",
    ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {PREDICTIONS_PATH}")
    print(f"Wrote {POLICY_TABLE_PATH}")
    print(f"Wrote {RESIDUAL_ERRORS_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    print(f"raw_top1_accuracy={raw_accuracy:.6f}; raw_errors={total_errors}; P1@0.7_covered_errors={covered_errors}")


if __name__ == "__main__":
    main()
