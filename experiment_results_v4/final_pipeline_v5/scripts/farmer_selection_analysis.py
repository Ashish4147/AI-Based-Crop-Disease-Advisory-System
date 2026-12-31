"""CSV-only simulation of candidate selection on frozen validation predictions."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = (
    ROOT
    / "experiment_results_v4"
    / "final_validation_v5"
    / "final_validation_predictions.csv"
)
EXPECTED_IMAGES = 7568
BASELINES = {
    "argmax_no_policy": 208,
    "single_threshold_0.7_no_groups": 122,
}
SCOPES = ("Overall", "Potato", "Rice", "Tomato")
CONFIRM_STATUSES = {"needs_confirmation", "uncertain"}
DIRECT_STATUSES = {"direct_match", "healthy"}
OOD_STATUS = "not_a_target_leaf"
CONFUSABLE_GROUPS = (
    ("Tomato Septoria", "Tomato Verticillium Wilt"),
    ("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"),
    ("Tomato Spider Mites", "Tomato Target Spot"),
    ("Rice Brown Spot", "Rice Leaf Blast"),
)
SCENARIOS = ("S1 informed", "S2 naive", "S3 random", "S4 worst case", "S5 cautious-random")


def parse_candidates(value: str, valid_classes: set[str], row_number: int) -> list[tuple[str, float]]:
    if not value:
        raise ValueError(f"Empty candidates value on CSV row {row_number}.")
    candidates: list[tuple[str, float]] = []
    for item in value.split("; "):
        if ":" not in item:
            raise ValueError(
                f"Unparseable candidates value on CSV row {row_number}: {value!r}"
            )
        label, raw_probability = item.rsplit(":", 1)
        try:
            probability = float(raw_probability)
        except ValueError as exc:
            raise ValueError(
                f"Unparseable candidate probability on CSV row {row_number}: {item!r}"
            ) from exc
        if label not in valid_classes or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(
                f"Invalid candidate label/probability on CSV row {row_number}: {item!r}"
            )
        candidates.append((label, probability))
    labels = [label for label, _ in candidates]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Duplicate candidates on CSV row {row_number}: {value!r}")
    if len(candidates) < 2:
        raise ValueError(f"Expected at least two candidates on CSV row {row_number}: {value!r}")
    return candidates


def crop_of(class_name: str) -> str:
    crop, separator, _ = class_name.partition(" ")
    if not separator or crop not in {"Potato", "Tomato", "Rice"}:
        raise ValueError(f"Unrecognized class name: {class_name!r}")
    return crop


def grouped_pair(predicted: str, true: str) -> str:
    for group in CONFUSABLE_GROUPS:
        if predicted in group and true in group and predicted != true:
            return "inside"
    return "outside"


def parse_inputs() -> tuple[list[dict], set[str]]:
    with PREDICTIONS_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if len(rows) != EXPECTED_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_IMAGES} predictions, found {len(rows)}.")
    required = {"true", "top-1", "status", "candidates"}
    missing = required.difference(rows[0] if rows else {})
    if missing:
        raise RuntimeError(f"Prediction CSV is missing required columns: {sorted(missing)}")
    valid_classes = {
        column[len("prob__"):]
        for column in rows[0]
        if column.startswith("prob__")
    }
    if len(valid_classes) != 17:
        raise RuntimeError(f"Expected 17 probability classes, found {len(valid_classes)}.")

    for row_number, row in enumerate(rows, start=2):
        true_class = row["true"]
        predicted = row["top-1"]
        status = row["status"]
        if true_class not in valid_classes:
            raise ValueError(f"Unknown true class on CSV row {row_number}: {true_class!r}")
        if predicted not in valid_classes:
            raise ValueError(f"Unknown top-1 class on CSV row {row_number}: {predicted!r}")
        if status in CONFIRM_STATUSES:
            row["_parsed_candidates"] = parse_candidates(
                row["candidates"], valid_classes, row_number
            )
        elif status not in DIRECT_STATUSES | {OOD_STATUS}:
            raise ValueError(f"Unknown frozen-policy status on CSV row {row_number}: {status!r}")
    return rows, valid_classes


def initialize_metrics() -> dict:
    return {
        "confirm_cases": 0,
        "direct_cases": 0,
        "confirm_advice": Fraction(0),
        "confirm_wrong": Fraction(0),
        "advice_given": Fraction(0),
        "wrong_advice": Fraction(0),
        "direct_wrong": 0,
        "valid_images": 0,
        "candidate_count": 0,
        "true_absent": 0,
        "inside_wrong": Fraction(0),
        "outside_wrong": Fraction(0),
    }


def group_keys(scope: str) -> tuple[str, ...]:
    return SCOPES if scope == "Overall" else ("Overall", scope)


def add_direct_error(metrics: dict, prediction: str, true: str) -> None:
    metrics["direct_wrong"] += 1
    metrics["wrong_advice"] += 1
    if grouped_pair(prediction, true) == "inside":
        metrics["inside_wrong"] += 1
    else:
        metrics["outside_wrong"] += 1


def confirmation_outcome(
    scenario: str,
    candidates: list[tuple[str, float]],
    true_class: str,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    labels = [label for label, _ in candidates]
    count = len(labels)
    wrong_labels = [label for label in labels if label != true_class]
    if scenario == "S1 informed":
        advice = Fraction(true_class in labels)
        wrong = Fraction(0)
        inside = outside = Fraction(0)
    elif scenario == "S2 naive":
        selected = labels[0]
        advice = Fraction(1)
        wrong = Fraction(selected != true_class)
        inside = Fraction(grouped_pair(selected, true_class) == "inside") if wrong else Fraction(0)
        outside = wrong - inside
    elif scenario == "S3 random":
        advice = Fraction(1)
        wrong = Fraction(len(wrong_labels), count)
        inside_count = sum(
            grouped_pair(label, true_class) == "inside"
            for label in wrong_labels
        )
        inside = Fraction(inside_count, count)
        outside = wrong - inside
    elif scenario == "S4 worst case":
        advice = Fraction(1)
        selected = next((label for label in labels if label != true_class), None)
        wrong = Fraction(selected is not None)
        inside = (
            Fraction(grouped_pair(selected, true_class) == "inside")
            if selected is not None else Fraction(0)
        )
        outside = wrong - inside
    elif scenario == "S5 cautious-random":
        advice = Fraction(count, count + 1)
        wrong = Fraction(len(wrong_labels), count + 1)
        inside_count = sum(
            grouped_pair(label, true_class) == "inside"
            for label in wrong_labels
        )
        inside = Fraction(inside_count, count + 1)
        outside = wrong - inside
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return advice, wrong, inside, outside


def build_results(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    scenario_rows: list[dict] = []
    candidate_rows: list[dict] = []
    for with_crop_rule in (False, True):
        rule_name = "WITH crop-consistency" if with_crop_rule else "WITHOUT crop-consistency"
        for scenario in SCENARIOS:
            metrics = {scope: initialize_metrics() for scope in SCOPES}
            for row in rows:
                true_class = row["true"]
                predicted = row["top-1"]
                status = row["status"]
                crop = crop_of(true_class)
                mismatched = crop_of(predicted) != crop
                if status != OOD_STATUS and with_crop_rule and mismatched:
                    status = "crop_mismatch"
                valid = status not in {OOD_STATUS, "crop_mismatch"}
                if not valid:
                    continue

                for scope in group_keys(crop):
                    item = metrics[scope]
                    item["valid_images"] += 1
                    if status in DIRECT_STATUSES:
                        item["direct_cases"] += 1
                        item["advice_given"] += 1
                        if predicted != true_class:
                            add_direct_error(item, predicted, true_class)
                    elif status in CONFIRM_STATUSES:
                        candidates = row["_parsed_candidates"]
                        item["confirm_cases"] += 1
                        item["candidate_count"] += len(candidates)
                        true_in = any(label == true_class for label, _ in candidates)
                        item["true_absent"] += int(not true_in)
                        advice, wrong, inside, outside = confirmation_outcome(
                            scenario, candidates, true_class
                        )
                        item["confirm_advice"] += advice
                        item["confirm_wrong"] += wrong
                        item["advice_given"] += advice
                        item["wrong_advice"] += wrong
                        item["inside_wrong"] += inside
                        item["outside_wrong"] += outside

            for scope in SCOPES:
                item = metrics[scope]
                confirm_advice = item["confirm_advice"]
                confirm_wrong = item["confirm_wrong"]
                advice_given = item["advice_given"]
                wrong_advice = item["wrong_advice"]
                valid_images = item["valid_images"]
                scenario_rows.append({
                    "crop_rule": rule_name,
                    "scenario": scenario,
                    "scope": scope,
                    "confirm_flow_cases": item["confirm_cases"],
                    "direct_advice_cases": item["direct_cases"],
                    "confirm_advice_given": float(confirm_advice),
                    "confirm_wrong_advice": float(confirm_wrong),
                    "confirm_wrong_rate": (
                        float(confirm_wrong / confirm_advice)
                        if confirm_advice else ""
                    ),
                    "advice_given_total": float(advice_given),
                    "wrong_advice_total": float(wrong_advice),
                    "wrong_advice_rate_among_advice": (
                        float(wrong_advice / advice_given)
                        if advice_given else ""
                    ),
                    "direct_wrong_advice": item["direct_wrong"],
                    "end_to_end_wrong_per_1000_valid": (
                        float(wrong_advice * 1000 / valid_images)
                        if valid_images else ""
                    ),
                    "valid_leaf_images_denominator": valid_images,
                    "wrong_inside_confusable_pairs": float(item["inside_wrong"]),
                    "wrong_outside_confusable_pairs": float(item["outside_wrong"]),
                    "argmax_208_per_1000": BASELINES["argmax_no_policy"] * 1000 / valid_images,
                    "threshold_122_per_1000": BASELINES["single_threshold_0.7_no_groups"] * 1000 / valid_images,
                })

            if scenario == SCENARIOS[0]:
                for scope in SCOPES:
                    item = metrics[scope]
                    cases = item["confirm_cases"]
                    candidate_rows.append({
                        "crop_rule": rule_name,
                        "scope": scope,
                        "confirm_flow_cases": cases,
                        "mean_candidates_shown": (
                            item["candidate_count"] / cases if cases else ""
                        ),
                        "true_class_not_in_candidates": item["true_absent"],
                        "true_class_absent_share": (
                            item["true_absent"] / cases if cases else ""
                        ),
                    })
    return scenario_rows, candidate_rows


def fmt_fraction(value: float) -> str:
    return f"{value:.3f}"


def fmt_percent(value: float | str) -> str:
    return "NA" if value == "" else f"{100 * float(value):.2f}%"


def scenario_table(rows: list[dict], rule_name: str) -> str:
    headers = [
        "Scenario",
        "Crop",
        "Confirm cases",
        "Advice given (total)",
        "Wrong advice",
        "Wrong rate among advice",
        "Confirm wrong rate",
        "Direct wrong",
        "E2E wrong / 1,000 valid",
    ]
    output = [" | ".join(headers), " | ".join("---" for _ in headers)]
    for row in rows:
        if row["crop_rule"] != rule_name:
            continue
        output.append(" | ".join([
            row["scenario"],
            row["scope"],
            str(row["confirm_flow_cases"]),
            fmt_fraction(row["advice_given_total"]),
            fmt_fraction(row["wrong_advice_total"]),
            fmt_percent(row["wrong_advice_rate_among_advice"]),
            fmt_percent(row["confirm_wrong_rate"]),
            str(row["direct_wrong_advice"]),
            fmt_fraction(row["end_to_end_wrong_per_1000_valid"]),
        ]))
    return "\n".join(output)


def candidate_table(rows: list[dict], rule_name: str) -> str:
    headers = [
        "Crop",
        "Confirm cases",
        "Mean candidates",
        "True class absent",
        "Absent share",
    ]
    output = [" | ".join(headers), " | ".join("---" for _ in headers)]
    for row in rows:
        if row["crop_rule"] == rule_name:
            output.append(" | ".join([
                row["scope"],
                str(row["confirm_flow_cases"]),
                fmt_fraction(row["mean_candidates_shown"])
                if row["mean_candidates_shown"] != "" else "NA",
                str(row["true_class_not_in_candidates"]),
                fmt_percent(row["true_class_absent_share"])
                if row["true_class_absent_share"] != "" else "NA",
            ]))
    return "\n".join(output)


def group_table(rows: list[dict], rule_name: str) -> str:
    headers = ["Scenario", "Crop", "Inside-group wrong advice", "Outside-group wrong advice"]
    output = [" | ".join(headers), " | ".join("---" for _ in headers)]
    for row in rows:
        if row["crop_rule"] == rule_name:
            output.append(" | ".join([
                row["scenario"],
                row["scope"],
                fmt_fraction(row["wrong_inside_confusable_pairs"]),
                fmt_fraction(row["wrong_outside_confusable_pairs"]),
            ]))
    return "\n".join(output)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_hashes() -> None:
    model_path = ROOT / "training_v4" / "unified_crop_model_v4_large_infer.keras"
    temperature_path = ROOT / "training_v4" / "temperature.json"
    assets = [
        ("Full_KB_Dataset.csv", ROOT / "Full_KB_Dataset.csv"),
        ("image_classifier.py", ROOT / "image_classifier.py"),
        ("safety_policy.py", ROOT / "safety_policy.py"),
        ("web_app.py", ROOT / "web_app.py"),
        ("dose_gate.py", ROOT / "dose_gate.py"),
        ("frozen_inference_model", model_path),
        ("temperature.json", temperature_path),
    ]
    ood_dir = ROOT / "ood_gate"
    assets.extend(
        (f"ood_gate/{path.name}", path)
        for path in sorted(ood_dir.iterdir())
        if path.is_file()
    )
    lines = [
        f"datetime_local={datetime.now().astimezone().isoformat(timespec='seconds')}",
        "SHA-256 inputs (read-only):",
    ]
    for label, path in assets:
        if not path.is_file():
            raise FileNotFoundError(f"Required hash input is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        lines.append(f"{label}={digest.hexdigest()}")
    (OUTPUT_DIR / "hashes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summary_path = OUTPUT_DIR / "farmer_selection_summary.txt"
    table_path = OUTPUT_DIR / "farmer_selection_table.csv"
    hashes_path = OUTPUT_DIR / "hashes.txt"
    for path in (summary_path, table_path, hashes_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    rows, _ = parse_inputs()
    scenario_rows, candidate_rows = build_results(rows)
    write_csv(table_path, scenario_rows)
    write_hashes()

    lines = [
        "POST-HOC ANALYSIS on the frozen validation predictions; simulated farmer behaviour, not a user study. The validation split was already used earlier.",
        "",
        f"prediction_file={PREDICTIONS_PATH}",
        f"validation_images={len(rows)}",
        "inputs=CSV predictions only; no model, LLM, or web calls",
        "S3 and S5 figures are exact expected values, not random samples.",
        "End-to-end wrong advice = wrong direct advice + wrong confirmation-flow advice.",
        "Rate among advice includes direct advice plus simulated confirmation advice; confirm wrong rate is also shown separately.",
        "S4 group categorization: when multiple wrong candidates are listed, assign its wrong answer to the first-listed wrong candidate.",
        "A wrong pair is inside CONFUSABLE_GROUPS only when both true and advised class occur together in at least one configured group.",
        "",
        f"argmax_no_policy_wrong={BASELINES['argmax_no_policy']} / {EXPECTED_IMAGES} "
        f"({BASELINES['argmax_no_policy'] * 1000 / EXPECTED_IMAGES:.3f} per 1,000)",
        f"single_threshold_0.7_no_groups_wrong={BASELINES['single_threshold_0.7_no_groups']} / {EXPECTED_IMAGES} "
        f"({BASELINES['single_threshold_0.7_no_groups'] * 1000 / EXPECTED_IMAGES:.3f} per 1,000)",
        "",
    ]
    for rule_name in ("WITHOUT crop-consistency", "WITH crop-consistency"):
        lines.extend([
            f"TABLE: {rule_name} — scenario outcomes (Overall and by true crop)",
            scenario_table(scenario_rows, rule_name),
            "",
            f"TABLE: {rule_name} — candidate exposure",
            candidate_table(candidate_rows, rule_name),
            "",
            f"TABLE: {rule_name} — wrong advice by confusable-pair membership",
            group_table(scenario_rows, rule_name),
            "",
        ])
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"Wrote {summary_path}")
    print(f"Wrote {table_path}")
    print(f"Wrote {hashes_path}")


if __name__ == "__main__":
    main()
