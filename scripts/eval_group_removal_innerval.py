"""Evaluate the predeclared grouped-class release rule using inner_val CSV only."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INNER_VAL_PATH = ROOT / "experiment_results_v4" / "policy_innerval" / "inner_val_predictions.csv"
OUTPUT_PATH = ROOT / "experiment_results_v4" / "policy_innerval" / "group_removal_rule.txt"
CROP_THRESHOLDS = {"Potato": 0.70, "Tomato": 0.90, "Rice": 0.90}
GROUPS = (
    ("Tomato Septoria", "Tomato Verticillium Wilt"),
    ("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"),
    ("Tomato Spider Mites", "Tomato Target Spot"),
)
ANALYZED_CLASSES = tuple(sorted({label for group in GROUPS for label in group}))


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


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_PATH}")
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with INNER_VAL_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"true", "top1", "top1_calibrated_conf"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Expected inner_val columns: {sorted(required)}")
        rows = list(reader)

    for row in rows:
        label = row["top1"].strip()
        if label not in ANALYZED_CLASSES:
            continue
        crop = label.split(" ", 1)[0]
        confidence = float(row["top1_calibrated_conf"])
        if confidence < CROP_THRESHOLDS[crop]:
            continue
        counts[label][0] += 1
        counts[label][1] += row["true"].strip() == label

    lines = [
        "Predeclared grouped-class release rule (inner_val only)",
        "Data source: experiment_results_v4/policy_innerval/inner_val_predictions.csv",
        "No validation-set rows were used to select released classes.",
        "Analysis includes the distinct classes currently in image_classifier.CONFUSABLE_GROUPS.",
        "Read-only inspection found no Rice Brown Spot/Rice Leaf Blast group or Rice-specific "
        "forced-confirmation rule in image_classifier.py or web_app.py.",
        "Exact classes analysed: " + ", ".join(ANALYZED_CLASSES),
        "Eligibility population: inner_val top-1 predictions for the class with calibrated "
        "confidence >= its crop threshold (Tomato/Rice 0.90; Potato 0.70).",
        "Predeclared release criterion: n >= 30 and precision >= 0.98.",
        "The 0.98 cut-off was fixed before looking at the data; alternative cut-offs below "
        "are informational only and were not used to choose the rule.",
        "",
        "class | eligible_n | correct | precision | Wilson_95_low | Wilson_95_high | "
        "release_ge_0.99 | release_ge_0.98 | release_ge_0.97",
    ]
    eligible_releases = {0.99: [], 0.98: [], 0.97: []}
    for label in ANALYZED_CLASSES:
        n, correct = counts[label]
        precision = correct / n if n else 0.0
        interval = wilson_interval(correct, n)
        low, high = interval if interval else (float("nan"), float("nan"))
        flags = {
            cutoff: n >= 30 and precision >= cutoff
            for cutoff in eligible_releases
        }
        for cutoff, released in flags.items():
            if released:
                eligible_releases[cutoff].append(label)
        lines.append(
            f"{label} | {n} | {correct} | {precision:.6f} | {low:.6f} | {high:.6f} | "
            f"{'yes' if flags[0.99] else 'no'} | {'yes' if flags[0.98] else 'no'} | "
            f"{'yes' if flags[0.97] else 'no'}"
        )
    lines.extend(
        [
            "",
            "Informational candidate-cutoff counts (n >= 30):",
            *(
                f"precision >= {cutoff:.2f}: {len(labels)} "
                f"[{', '.join(labels) if labels else 'none'}]"
                for cutoff, labels in eligible_releases.items()
            ),
            "",
            "Released under the predeclared rule: "
            + (
                ", ".join(eligible_releases[0.98])
                if eligible_releases[0.98]
                else "none"
            ),
            f"Released class count: {len(eligible_releases[0.98])}",
        ]
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
