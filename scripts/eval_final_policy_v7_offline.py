"""Evaluate the restored Rice-group policy using saved validation probabilities."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_classifier import (  # noqa: E402
    CLASSIFIER_CONFIDENCE_THRESHOLD,
    CONFUSABLE_GROUPS,
    CROP_THRESHOLDS,
    GROUP_RELEASED_CLASSES,
    LABEL_MAP,
    TOP_K_WHEN_UNCERTAIN,
)


V5_PATH = ROOT / "experiment_results_v4" / "final_validation_v5" / "final_validation_predictions.csv"
V6_PATH = ROOT / "experiment_results_v4" / "final_validation_v6" / "predictions_v6.csv"
OUTPUT_DIR = ROOT / "experiment_results_v4" / "final_validation_v7"
OUTPUTS = {
    "summary": OUTPUT_DIR / "summary.txt",
    "predictions": OUTPUT_DIR / "predictions_v7.csv",
    "wrong": OUTPUT_DIR / "wrong_direct_answers_v7.csv",
    "comparison": OUTPUT_DIR / "comparison_v5_v6_v7.csv",
}
ANSWER_STATUSES = {"direct_match", "healthy"}
CROPS = ("Potato", "Rice", "Tomato")


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - half, center + half


def crop_consistent(status: str, predicted: str, true_label: str) -> str:
    if status != "not_a_target_leaf" and LABEL_MAP[predicted][0] != LABEL_MAP[true_label][0]:
        return "crop_mismatch"
    return status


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


def measure(rows: list[dict[str, str]], status_key: str) -> dict[str, object]:
    answers = [row for row in rows if row[status_key] in ANSWER_STATUSES]
    correct = sum(row["true"] == row["top_label"] for row in answers)
    interval = wilson_interval(correct, len(answers))
    confirms = sum(row[status_key] == "needs_confirmation" for row in rows)
    return {
        "n": len(rows),
        "direct": len(answers),
        "coverage": len(answers) / len(rows) if rows else 0.0,
        "correct": correct,
        "precision": correct / len(answers) if answers else None,
        "ci_low": interval[0] if interval else None,
        "ci_high": interval[1] if interval else None,
        "wrong": len(answers) - correct,
        "needs_confirmation": confirms,
        "confirmation_rate": confirms / len(rows) if rows else 0.0,
    }


def percent(value: object) -> str:
    return "NA" if value is None else f"{float(value) * 100:.2f}%"


def percent_ci(low: object, high: object) -> str:
    if low is None or high is None:
        return "NA"
    return f"{float(low) * 100:.2f}%–{float(high) * 100:.2f}%"


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header: {path}")
        return list(reader), reader.fieldnames


def main() -> None:
    existing = [path for path in OUTPUTS.values() if path.exists()]
    if existing or OUTPUT_DIR.exists():
        raise FileExistsError(
            "Refusing to overwrite or reuse final_validation_v7: "
            + ", ".join(map(str, existing or [OUTPUT_DIR]))
        )

    v5_rows, v5_fields = read_csv(V5_PATH)
    v6_rows, _ = read_csv(V6_PATH)
    if len(v5_rows) != 7568 or len(v6_rows) != len(v5_rows):
        raise ValueError(f"Expected 7,568 aligned v5/v6 rows; got {len(v5_rows)}/{len(v6_rows)}")
    v6_by_path = {row["path"]: row for row in v6_rows}
    if len(v6_by_path) != len(v6_rows):
        raise ValueError("V6 predictions contain duplicate paths")

    v7_rows: list[dict[str, str]] = []
    for source in v5_rows:
        true_label = source["true"].strip()
        if true_label not in LABEL_MAP:
            raise ValueError(f"Unknown true label: {true_label}")
        probabilities = {
            field[len("prob__"):]: float(source[field])
            for field in v5_fields
            if field.startswith("prob__")
        }
        if set(probabilities) != set(LABEL_MAP):
            raise ValueError("Saved validation probability columns do not match label map")
        top_label = max(probabilities, key=probabilities.__getitem__)
        if top_label != source["top-1"].strip():
            raise ValueError(f"Saved top-1 differs from probability argmax: {source['path']}")
        if source["path"] not in v6_by_path:
            raise ValueError(f"V6 row is missing for path: {source['path']}")
        v6_source = v6_by_path[source["path"]]
        if v6_source["top_label"] != top_label:
            raise ValueError(f"V5/V6 top-label mismatch: {source['path']}")

        v7_raw, candidates = policy_status(
            top_label,
            probabilities[top_label],
            source["status"].strip(),
            probabilities,
        )
        v7_status = crop_consistent(v7_raw, top_label, true_label)
        v5_status = crop_consistent(source["status"].strip(), top_label, true_label)
        v6_status = v6_source["v6_status"]
        group_ids = [
            f"CONFUSABLE_GROUP_{index}"
            for index, group in enumerate(CONFUSABLE_GROUPS, start=1)
            if top_label in group
        ]
        v7_rows.append({
            **source,
            "top_label": top_label,
            "confidence": f"{probabilities[top_label]:.12g}",
            "true_crop": LABEL_MAP[true_label][0],
            "v5_status_crop_consistency": v5_status,
            "v6_status": v6_status,
            "v7_status": v7_status,
            "v7_candidates": json.dumps(candidates, ensure_ascii=False),
            "v7_answer": top_label if v7_status in ANSWER_STATUSES else "",
            "source_group_id": ";".join(group_ids),
        })

    scopes = [("overall", v7_rows)] + [
        (crop, [row for row in v7_rows if row["true_crop"] == crop])
        for crop in CROPS
    ]
    table: list[dict[str, object]] = []
    for scope, scope_rows in scopes:
        for version, status_key in (
            ("v5", "v5_status_crop_consistency"),
            ("v6", "v6_status"),
            ("v7", "v7_status"),
        ):
            table.append({
                "scope": scope,
                "version": version,
                **measure(scope_rows, status_key),
            })

    def compare(scope: str, version_a: str, version_b: str) -> list[str]:
        a = next(row for row in table if row["scope"] == scope and row["version"] == version_a)
        b = next(row for row in table if row["scope"] == scope and row["version"] == version_b)
        keys = ("direct", "correct", "wrong", "needs_confirmation")
        return [
            f"{key}: {a[key]} vs {b[key]}"
            for key in keys
            if a[key] != b[key]
        ]

    rice_diff = compare("Rice", "v5", "v7")
    tomato_diff = compare("Tomato", "v6", "v7")

    wrong_rows = [
        row for row in v7_rows
        if row["v7_status"] in ANSWER_STATUSES and row["true"] != row["top_label"]
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    with OUTPUTS["predictions"].open("w", encoding="utf-8-sig", newline="") as handle:
        fields = v5_fields + [
            "top_label", "confidence", "true_crop", "v5_status_crop_consistency",
            "v6_status", "v7_status", "v7_candidates", "v7_answer", "source_group_id",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(v7_rows)

    wrong_fields = [
        "path", "true", "top_label", "confidence", "source_group_id",
        "v5_status_crop_consistency", "v6_status", "v7_status", "v7_candidates",
    ]
    with OUTPUTS["wrong"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=wrong_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in wrong_fields} for row in wrong_rows)

    comparison_fields = [
        "scope", "version", "total", "direct_answers", "coverage", "correct",
        "precision", "precision_wilson_95_low", "precision_wilson_95_high",
        "wrong_direct_answers", "needs_confirmation", "needs_confirmation_rate",
    ]
    with OUTPUTS["comparison"].open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison_fields)
        writer.writeheader()
        for row in table:
            writer.writerow({
                "scope": row["scope"],
                "version": row["version"],
                "total": row["n"],
                "direct_answers": row["direct"],
                "coverage": f"{row['coverage']:.8f}",
                "correct": row["correct"],
                "precision": "" if row["precision"] is None else f"{row['precision']:.8f}",
                "precision_wilson_95_low": "" if row["ci_low"] is None else f"{row['ci_low']:.8f}",
                "precision_wilson_95_high": "" if row["ci_high"] is None else f"{row['ci_high']:.8f}",
                "wrong_direct_answers": row["wrong"],
                "needs_confirmation": row["needs_confirmation"],
                "needs_confirmation_rate": f"{row['confirmation_rate']:.8f}",
            })

    lines = [
        "v6 was computed while the Rice group was missing from the code (regression); v7 is the intended final policy; validation was reused for earlier checks; policy must not be changed again after this.",
        "",
        "Offline evaluation from saved final_validation_v5 probability columns; no model inference was run.",
        "Restored Rice-only group: {Rice Brown Spot, Rice Leaf Blast}; top-1 in either class requires confirmation before the confidence-threshold branch.",
        "Released classes remain Tomato Septoria and Tomato Spider Mites only. Thresholds remain Potato 0.70, Tomato 0.90, Rice 0.90.",
        "Crop consistency: declared crop = true-label crop; predicted crop mismatch becomes crop_mismatch except for not_a_target_leaf.",
        "V5 uses the saved v5 status plus crop consistency; V6 uses the saved v6 status plus the same treatment; V7 recomputes status from v5 saved probabilities under the restored policy.",
        "Direct answers include direct_match and healthy; coverage and confirmation rate use all rows in scope.",
        "",
        "version | scope | total | direct coverage | precision (Wilson 95% CI) | wrong direct | needs_confirmation | confirmation rate",
        "--- | --- | ---: | --- | --- | ---: | ---: | ---:",
    ]
    for row in table:
        lines.append(
            f"{row['version']} | {row['scope']} | {row['n']} | "
            f"{row['direct']}/{row['n']} ({percent(row['coverage'])}) | "
            f"{percent(row['precision'])} ({percent_ci(row['ci_low'], row['ci_high'])}) | "
            f"{row['wrong']} | {row['needs_confirmation']} | {percent(row['confirmation_rate'])}"
        )
    lines.extend([
        "",
        "SANITY CHECKS",
        "V7 Rice matches crop-consistent V5 Rice exactly: " + ("PASS" if not rice_diff else "FAIL"),
        "V7 Tomato matches V6 Tomato exactly: " + ("PASS" if not tomato_diff else "FAIL"),
        "Rice differences: " + ("none" if not rice_diff else "; ".join(rice_diff)),
        "Tomato differences: " + ("none" if not tomato_diff else "; ".join(tomato_diff)),
        "",
        f"Wrong direct answers in V7: {len(wrong_rows)}",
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
    lines.append(
        "The validation split was reused for earlier checks; this is a single offline policy evaluation, not an independent external-generalization test."
    )
    OUTPUTS["summary"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nFiles written:")
    for path in OUTPUTS.values():
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
