"""Compute confirmation-flow first-candidate accuracy from inner_val only."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INNER_VAL_CSV = ROOT / "experiment_results_v4" / "final_checks" / "inner_val_full_probs.csv"
INNER_VAL_ROOT = ROOT.parent / "New_Data_split_v3" / "inner_val"
OUTPUT = ROOT / "experiment_results_v4" / "policy_innerval" / "confirm_flow_stat.txt"

sys.path.insert(0, str(ROOT))

import image_classifier as image_classifier_module
from image_classifier import EXPECTED_CLASS_NAMES, ImageClassifier, load_image
from safety_policy import apply_crop_consistency


Z_95 = 1.959963984540054


def _inside_inner_val(path_text: str) -> Path:
    path = Path(path_text).resolve()
    root = INNER_VAL_ROOT.resolve()
    if root not in path.parents or not path.is_file():
        raise RuntimeError(f"CSV image is missing or outside inner_val: {path}")
    return path


def _wilson_interval(successes: int, count: int) -> tuple[float, float]:
    if count == 0:
        raise ValueError("Cannot compute a Wilson interval with zero observations")
    proportion = successes / count
    z_squared = Z_95**2
    denominator = 1 + z_squared / count
    centre = (proportion + z_squared / (2 * count)) / denominator
    margin = (
        Z_95
        * math.sqrt(
            proportion * (1 - proportion) / count
            + z_squared / (4 * count**2)
        )
        / denominator
    )
    return centre - margin, centre + margin


def _format_stat(status: str, successes: int, count: int) -> tuple[str, int]:
    lower, upper = _wilson_interval(successes, count)
    lower_percent = lower * 100
    displayed_percent = math.floor(lower_percent)
    line = (
        f"{status}: {successes}/{count} first-listed candidates matched the true class "
        f"({successes / count * 100:.2f}%); 95% Wilson interval "
        f"{lower_percent:.2f}%–{upper * 100:.2f}%. "
        f"Conservative displayed value: {displayed_percent}% "
        f"(lower endpoint rounded down)."
    )
    return line, displayed_percent


def main() -> None:
    if not INNER_VAL_CSV.is_file():
        raise FileNotFoundError(f"Inner-validation probability file not found: {INNER_VAL_CSV}")
    if not INNER_VAL_ROOT.is_dir():
        raise FileNotFoundError(f"Inner-validation image folder not found: {INNER_VAL_ROOT}")

    with INNER_VAL_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"class", "actual_file"}
        probability_columns = [
            f"p_{index:02d}_{class_name.replace(' ', '_')}"
            for index, class_name in enumerate(EXPECTED_CLASS_NAMES)
        ]
        required.update(probability_columns)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "inner_val_full_probs.csv is missing required true-label, path, or "
                "ordered class-probability columns"
            )
        rows = list(reader)
    if not rows:
        raise ValueError("inner_val_full_probs.csv contains no data rows")

    classifier = ImageClassifier()
    counts = {
        "needs_confirmation": {"successes": 0, "cases": 0},
        "uncertain": {"successes": 0, "cases": 0},
    }
    status_counts: dict[str, int] = {}

    for index, row in enumerate(rows, start=1):
        true_class = row["class"].strip()
        if " " not in true_class:
            raise ValueError(f"Unrecognized true class in CSV row {index}: {true_class!r}")
        true_crop = true_class.split(" ", 1)[0]
        image_path = _inside_inner_val(row["actual_file"])
        probabilities = np.asarray(
            [float(row[column]) for column in probability_columns],
            dtype=np.float64,
        )
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0.0)
            or float(probabilities.sum()) <= 0.0
        ):
            raise ValueError(f"Invalid saved probability vector on CSV row {index}")
        probabilities /= float(probabilities.sum())

        original_loader = image_classifier_module.load_image
        original_predict = classifier.model.predict
        original_calibrate = classifier._calibrate
        try:
            image_classifier_module.load_image = lambda _path: load_image(str(image_path))
            classifier.model.predict = (
                lambda _batch, verbose=0: probabilities.reshape(1, -1)
            )
            classifier._calibrate = lambda _raw: probabilities
            result = classifier.classify_image(image_path)
        finally:
            image_classifier_module.load_image = original_loader
            classifier.model.predict = original_predict
            classifier._calibrate = original_calibrate
        status = apply_crop_consistency(result.status, result.crop, true_crop)
        status_counts[status] = status_counts.get(status, 0) + 1
        if status not in counts:
            continue
        if not result.candidate_diseases:
            raise RuntimeError(
                f"Production classifier returned {status} without candidates for row {index}"
            )
        first_disease = str(result.candidate_diseases[0][0]).strip()
        first_class = f"{result.crop} {first_disease}"
        counts[status]["cases"] += 1
        if first_class.casefold() == true_class.casefold():
            counts[status]["successes"] += 1
        if index % 100 == 0 or index == len(rows):
            print(f"Classified {index}/{len(rows)} inner_val images")

    result_lines = [
        "Confirmation-flow first-listed candidate accuracy",
        "Source: experiment_results_v4/final_checks/inner_val_full_probs.csv",
        "This statistic comes from inner_val only, not from the validation split.",
        "Statuses and candidates were assigned by the production ImageClassifier; "
        "the production crop-consistency rule was applied with declared crop = true crop.",
        "Saved calibrated probabilities from the input CSV were supplied to the production "
        "classifier policy; the production OOD gate was evaluated from each inner_val image.",
        "",
    ]
    for status in ("needs_confirmation", "uncertain"):
        metric_line, displayed_percent = _format_stat(
            status,
            counts[status]["successes"],
            counts[status]["cases"],
        )
        result_lines.append(metric_line)
        if status == "needs_confirmation":
            result_lines.append(
                f"Displayed needs_confirmation value X: {displayed_percent}%."
            )
    result_lines.extend(
        [
            "",
            "Post-crop-consistency status counts:",
            *(f"{status}: {count}" for status, count in sorted(status_counts.items())),
        ]
    )
    OUTPUT.write_text("\n".join(result_lines) + "\n", encoding="utf-8")
    print(OUTPUT.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
