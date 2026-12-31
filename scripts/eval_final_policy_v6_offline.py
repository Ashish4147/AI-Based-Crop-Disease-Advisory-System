"""Re-evaluate the saved validation probabilities without loading the model."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_classifier import (
    CROP_THRESHOLDS,
    CONFUSABLE_GROUPS,
    GROUP_RELEASED_CLASSES,
    LABEL_MAP,
    CLASSIFIER_CONFIDENCE_THRESHOLD,
    TOP_K_WHEN_UNCERTAIN,
)


INPUT_PATH = (
    ROOT / "experiment_results_v4" / "final_validation_v5" / "final_validation_predictions.csv"
)
OUTPUT_DIR = ROOT / "experiment_results_v4" / "final_validation_v6"
OUTPUT_PATHS = {
    "summary": OUTPUT_DIR / "summary.txt",
    "predictions": OUTPUT_DIR / "predictions_v6.csv",
    "wrong": OUTPUT_DIR / "wrong_direct_answers_v6.csv",
    "comparison": OUTPUT_DIR / "comparison_v5_v6.csv",
}
ANSWER_STATUSES = {"direct_match", "healthy"}


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return center - half_width, center + half_width


def group_ids(label: str) -> list[str]:
    return [
        f"CONFUSABLE_GROUP_{index}"
        for index, group in enumerate(CONFUSABLE_GROUPS, start=1)
        if label in group
    ]


def policy_status(
    top_label: str,
    confidence: float,
    saved_status: str,
    probabilities: dict[str, float],
) -> tuple[str, list[str]]:
    if saved_status == "not_a_target_leaf":
        return "not_a_target_leaf", []

    group_labels: list[str] = []
    for group in CONFUSABLE_GROUPS:
        if top_label in group:
            for label in group:
                if label not in group_labels:
                    group_labels.append(label)
    if group_labels and top_label not in GROUP_RELEASED_CLASSES:
        group_labels.sort(key=lambda label: probabilities[label], reverse=True)
        return "needs_confirmation", group_labels

    crop, disease = LABEL_MAP[top_label]
    if confidence < CROP_THRESHOLDS.get(crop, CLASSIFIER_CONFIDENCE_THRESHOLD):
        same_crop_diseases = [
            label for label, (label_crop, label_disease) in LABEL_MAP.items()
            if label_crop == crop and label_disease != "Healthy"
        ]
        candidates = sorted(
            same_crop_diseases,
            key=lambda label: probabilities[label],
            reverse=True,
        )[:TOP_K_WHEN_UNCERTAIN]
        return "uncertain", candidates
    if disease == "Healthy":
        return "healthy", []
    return "direct_match", []


def adjusted_status(status: str, predicted: str, true_label: str) -> str:
    if status != "not_a_target_leaf" and LABEL_MAP[predicted][0] != LABEL_MAP[true_label][0]:
        return "crop_mismatch"
    return status


def metrics(rows: list[dict[str, str]], status_key: str) -> dict[str, object]:
    answered = [row for row in rows if row[status_key] in ANSWER_STATUSES]
    correct = [row for row in answered if row["true"] == row["top_label"]]
    needs_confirmation = sum(row[status_key] == "needs_confirmation" for row in rows)
    interval = wilson_interval(len(correct), len(answered))
    return {
        "total": len(rows),
        "direct_answers": len(answered),
        "coverage": len(answered) / len(rows) if rows else 0.0,
        "correct": len(correct),
        "precision": len(correct) / len(answered) if answered else None,
        "precision_low": interval[0] if interval else None,
        "precision_high": interval[1] if interval else None,
        "wrong": len(answered) - len(correct),
        "needs_confirmation": needs_confirmation,
        "needs_confirmation_rate": needs_confirmation / len(rows) if rows else 0.0,
    }


def format_rate(value: object) -> str:
    return "NA" if value is None else f"{100 * float(value):.2f}%"


def format_ci(low: object, high: object) -> str:
    if low is None or high is None:
        return "NA"
    return f"{100 * float(low):.2f}%–{100 * float(high):.2f}%"


def main() -> None:
    existing = [path for path in OUTPUT_PATHS.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing v6 outputs: " + ", ".join(map(str, existing))
        )

    with INPUT_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Validation predictions CSV has no header")
        probability_columns = [
            field for field in reader.fieldnames if field.startswith("prob__")
        ]
        required = {"path", "true", "top-1", "status"}
        if not required.issubset(reader.fieldnames) or not probability_columns:
            raise ValueError(
                "Expected path/true/top-1/status and prob__ columns in saved predictions"
            )
        source_rows = list(reader)

    predictions: list[dict[str, str]] = []
    for source_row in source_rows:
        probabilities = {
            field[len("prob__"):]: float(source_row[field])
            for field in probability_columns
        }
        true_label = source_row["true"].strip()
        if true_label not in LABEL_MAP:
            raise ValueError(f"Unknown true class in saved predictions: {true_label}")
        if set(probabilities) != set(LABEL_MAP):
            raise ValueError("Saved probability columns do not match classifier class labels")
        top_label = max(probabilities, key=probabilities.__getitem__)
        if source_row["top-1"].strip() != top_label:
            raise ValueError(
                f"Saved top-1 does not match probability argmax for {source_row['path']}"
            )
        confidence = probabilities[top_label]
        v6_raw_status, candidates = policy_status(
            top_label, confidence, source_row["status"].strip(), probabilities
        )
        v6_status = adjusted_status(v6_raw_status, top_label, true_label)
        v5_status = adjusted_status(source_row["status"].strip(), top_label, true_label)
        predictions.append({
            **source_row,
            "true": true_label,
            "top_label": top_label,
            "confidence": f"{confidence:.12g}",
            "true_crop": LABEL_MAP[true_label][0],
            "v5_status_crop_consistency": v5_status,
            "v6_status": v6_status,
            "v6_candidates": json.dumps(candidates, ensure_ascii=False),
            "v6_answer": top_label if v6_status in ANSWER_STATUSES else "",
            "source_group_id": ";".join(group_ids(top_label)),
        })

    if len(predictions) != 7568:
        raise ValueError(f"Expected 7,568 saved validation rows, found {len(predictions)}")

    all_crops = ("Potato", "Rice", "Tomato")
    scopes = [("overall", predictions)] + [
        (crop, [row for row in predictions if row["true_crop"] == crop])
        for crop in all_crops
    ]
    report_rows: list[dict[str, object]] = []
    for scope, scope_rows in scopes:
        for version, status_key in (
            ("v5", "v5_status_crop_consistency"),
            ("v6", "v6_status"),
        ):
            report_rows.append({
                "scope": scope,
                "version": version,
                **metrics(scope_rows, status_key),
            })

    wrong_rows = [
        row for row in predictions
        if row["v6_status"] in ANSWER_STATUSES and row["true"] != row["top_label"]
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATHS["predictions"].open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = list(source_rows[0].keys()) + [
            "top_label", "confidence", "true_crop", "v5_status_crop_consistency",
            "v6_status", "v6_candidates", "v6_answer", "source_group_id",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)

    wrong_fields = [
        "path", "true", "top_label", "confidence", "source_group_id",
        "v5_status_crop_consistency", "v6_status", "v6_candidates",
    ]
    with OUTPUT_PATHS["wrong"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=wrong_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in wrong_fields} for row in wrong_rows)

    comparison_fields = [
        "scope", "version", "total", "direct_answers", "coverage", "correct",
        "precision", "precision_wilson_95_low", "precision_wilson_95_high",
        "wrong_direct_answers", "needs_confirmation", "needs_confirmation_rate",
    ]
    with OUTPUT_PATHS["comparison"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison_fields)
        writer.writeheader()
        for item in report_rows:
            writer.writerow({
                "scope": item["scope"],
                "version": item["version"],
                "total": item["total"],
                "direct_answers": item["direct_answers"],
                "coverage": f"{item['coverage']:.8f}",
                "correct": item["correct"],
                "precision": "" if item["precision"] is None else f"{item['precision']:.8f}",
                "precision_wilson_95_low": (
                    "" if item["precision_low"] is None else f"{item['precision_low']:.8f}"
                ),
                "precision_wilson_95_high": (
                    "" if item["precision_high"] is None else f"{item['precision_high']:.8f}"
                ),
                "wrong_direct_answers": item["wrong"],
                "needs_confirmation": item["needs_confirmation"],
                "needs_confirmation_rate": f"{item['needs_confirmation_rate']:.8f}",
            })

    lines = [
        "The release rule was chosen on inner_val; this validation run is the single evaluation of the changed policy; the validation set had already been used for earlier policy checks; policy must not be changed again after this.",
        "",
        "Offline evaluation of saved final_validation_v5 probabilities only. No model was run.",
        "No Rice group is currently in image_classifier.py or web_app.py; no Rice class was included in the release analysis.",
        "Grouped classes analysed: Tomato Early Blight, Tomato Septoria, Tomato Spider Mites, Tomato Target Spot, Tomato Verticillium Wilt.",
        "Released classes: " + ", ".join(sorted(GROUP_RELEASED_CLASSES)),
        "Crop consistency: declared crop = true-label crop; if predicted crop differs, status is crop_mismatch unless the saved OOD status is not_a_target_leaf.",
        "V5 statuses use the saved v5 status column with the same crop-consistency rule; V6 statuses are recomputed from saved probabilities, current thresholds, current groups, and released classes.",
        "Direct answers include direct_match and healthy. Coverage and needs_confirmation rate use all rows in the scope as denominator.",
        "",
        "version | scope | n | direct answers | coverage | precision among direct answers (Wilson 95% CI) | wrong direct | needs_confirmation | needs_confirmation rate",
        "--- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---:",
    ]
    for item in report_rows:
        lines.append(
            f"{item['version']} | {item['scope']} | {item['total']} | "
            f"{item['direct_answers']} | {format_rate(item['coverage'])} | "
            f"{format_rate(item['precision'])} ({format_ci(item['precision_low'], item['precision_high'])}) | "
            f"{item['wrong']} | {item['needs_confirmation']} | "
            f"{format_rate(item['needs_confirmation_rate'])}"
        )
    lines.extend([
        "",
        f"Wrong direct answers in V6: {len(wrong_rows)}",
        "path | true label | predicted label | confidence | source group id",
        "--- | --- | --- | ---: | ---",
    ])
    lines.extend(
        f"{row['path']} | {row['true']} | {row['top_label']} | {row['confidence']} | "
        f"{row['source_group_id'] or 'none'}"
        for row in wrong_rows
    )
    if not wrong_rows:
        lines.append("none")
    lines.extend([
        "",
        "The validation split is not an untouched test set. These metrics describe one post-hoc evaluation of the changed policy and do not establish external generalization.",
    ])
    OUTPUT_PATHS["summary"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nFiles written:")
    for path in OUTPUT_PATHS.values():
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
