from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREDICTIONS = ROOT / "experiment_results_v4" / "final_validation_v5" / "final_validation_predictions.csv"
OUTPUT = ROOT / "experiment_results_v4" / "final_validation_v5" / "post_hoc_crop_consistency.txt"

from image_classifier import LABEL_MAP


DIRECT_STATUSES = {"direct_match", "healthy"}
STATUS_ORDER = (
    "direct_match",
    "healthy",
    "needs_confirmation",
    "uncertain",
    "crop_mismatch",
    "not_a_target_leaf",
)


def crop_for(label: str) -> str:
    return LABEL_MAP[label][0]


def pct(count: int, total: int) -> str:
    return f"{(100.0 * count / total):.2f}%" if total else "0.00%"


def analyze(rows: list[dict[str, str]]) -> tuple[str, dict[str, object]]:
    adjusted: list[dict[str, str]] = []
    for row in rows:
        true_label = row["true"]
        predicted_label = row["top-1"]
        true_crop = crop_for(true_label)
        predicted_crop = crop_for(predicted_label)
        original_status = row["status"]
        adjusted_status = original_status
        if original_status != "not_a_target_leaf" and predicted_crop != true_crop:
            adjusted_status = "crop_mismatch"
        adjusted.append({
            **row,
            "true_crop": true_crop,
            "predicted_crop": predicted_crop,
            "adjusted_status": adjusted_status,
        })

    total = len(adjusted)
    statuses = Counter(row["adjusted_status"] for row in adjusted)
    answered = [row for row in adjusted if row["adjusted_status"] in DIRECT_STATUSES]
    correct = [row for row in answered if row["true"] == row["top-1"]]
    wrong = [row for row in answered if row["true"] != row["top-1"]]
    lost_correct = [
        row for row in adjusted
        if row["status"] in DIRECT_STATUSES
        and row["true"] == row["top-1"]
        and row["predicted_crop"] != row["true_crop"]
    ]

    lines = [
        "POST-HOC ANALYSIS of the frozen validation result; the crop-consistency rule was added after observing cross-crop errors on validation. Not part of the frozen-policy evaluation.",
        "",
        "Assumption: the farmer selects the correct crop (declared crop = true crop).",
        "A wrong declared crop would show as crop_mismatch (safe); if it happens to match a wrong prediction, it would not help.",
        "Rule: if predicted crop != declared crop and original status != not_a_target_leaf, replace the status with crop_mismatch.",
        "",
        "STATUS TABLE AFTER CROP-CONSISTENCY RULE",
        "status | count | percentage",
        "--- | ---: | ---:",
    ]
    for status in STATUS_ORDER:
        lines.append(f"{status} | {statuses[status]} | {pct(statuses[status], total)}")

    lines.extend([
        "",
        "DIRECT-ANSWER SAFETY AFTER RULE",
        "metric | value",
        "--- | ---: ",
        f"direct answers (direct_match + healthy) | {len(answered)}",
        f"direct coverage | {len(answered)} / {total} ({pct(len(answered), total)})",
        f"correct direct answers | {len(correct)}",
        f"accuracy among direct answers | {pct(len(correct), len(answered))}",
        f"wrong direct answers | {len(wrong)}",
        f"correct direct answers lost to the rule | {len(lost_correct)}",
        "",
        "DIRECT ANSWERS BY TRUE CROP",
        "crop | total | direct | coverage | correct | accuracy | wrong direct",
        "--- | ---: | ---: | ---: | ---: | ---: | ---: ",
    ])
    for crop in ("Potato", "Rice", "Tomato"):
        crop_rows = [row for row in adjusted if row["true_crop"] == crop]
        crop_answered = [row for row in crop_rows if row["adjusted_status"] in DIRECT_STATUSES]
        crop_correct = [row for row in crop_answered if row["true"] == row["top-1"]]
        crop_wrong = len(crop_answered) - len(crop_correct)
        lines.append(
            f"{crop} | {len(crop_rows)} | {len(crop_answered)} | "
            f"{pct(len(crop_answered), len(crop_rows))} | {len(crop_correct)} | "
            f"{pct(len(crop_correct), len(crop_answered))} | {crop_wrong}"
        )

    lines.extend([
        "",
        "REMAINING WRONG DIRECT ANSWERS",
        "image path | true | predicted | calibrated confidence | crop",
        "--- | --- | --- | ---: | ---",
    ])
    for row in wrong:
        lines.append(
            f"{row['path']} | {row['true']} | {row['top-1']} | "
            f"{row.get('prob__' + row['top-1'], row.get('ood_score', ''))} | {row['true_crop']}"
        )
    if not wrong:
        lines.append("none")

    lines.extend([
        "",
        "CROSS-CROP EFFECT",
        f"original direct answers converted to crop_mismatch | {statuses['crop_mismatch']}",
        f"correct direct answers lost | {len(lost_correct)} (expected 0)",
        "",
        "This is a post-hoc analysis only. It did not tune or change the model, thresholds, groups, OOD gate, KB, or frozen validation result.",
    ])
    return "\n".join(lines) + "\n", {
        "total": total,
        "statuses": statuses,
        "answered": answered,
        "correct": correct,
        "wrong": wrong,
        "lost_correct": lost_correct,
    }


def main() -> None:
    with PREDICTIONS.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    report, _ = analyze(rows)
    OUTPUT.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
