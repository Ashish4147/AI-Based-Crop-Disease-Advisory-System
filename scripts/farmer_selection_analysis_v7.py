"""Offline farmer-choice simulation using final-v7 statuses and candidates."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction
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

OLD_SCRIPT = (
    ROOT / "experiment_results_v4" / "final_pipeline_v5" / "scripts"
    / "farmer_selection_analysis.py"
)
V5_PREDICTIONS = (
    ROOT / "experiment_results_v4" / "final_validation_v5"
    / "final_validation_predictions.csv"
)
V7_PREDICTIONS = (
    ROOT / "experiment_results_v4" / "final_validation_v7" / "predictions_v7.csv"
)
V7_WRONG_ANSWERS = (
    ROOT / "experiment_results_v4" / "final_validation_v7" / "wrong_direct_answers_v7.csv"
)
V5_TABLE = ROOT / "experiment_results_v4" / "final_pipeline_v5" / "farmer_selection_table.csv"
OUTPUT_DIR = ROOT / "experiment_results_v4" / "final_pipeline_v7"
SUMMARY_PATH = OUTPUT_DIR / "farmer_selection_summary_v7.txt"
TABLE_PATH = OUTPUT_DIR / "farmer_selection_table_v7.csv"
COMPARISON_PATH = OUTPUT_DIR / "comparison_v5_v7.csv"
EXPECTED_IMAGES = 7568


def load_old_logic():
    spec = importlib.util.spec_from_file_location("farmer_selection_analysis_v5", OLD_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load existing simulation: {OLD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.CONFUSABLE_GROUPS) != tuple(CONFUSABLE_GROUPS):
        raise RuntimeError("Legacy simulation group definitions differ from current v7 policy.")
    return module


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        return list(reader), list(reader.fieldnames)


def raw_policy_status(
    top_label: str,
    probabilities: dict[str, float],
    saved_status: str,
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
    if probabilities[top_label] < CROP_THRESHOLDS.get(
        crop, CLASSIFIER_CONFIDENCE_THRESHOLD
    ):
        same_crop_diseases = [
            label for label, (label_crop, label_disease) in LABEL_MAP.items()
            if label_crop == crop and label_disease != "Healthy"
        ]
        same_crop_diseases.sort(key=lambda label: probabilities[label], reverse=True)
        return "uncertain", same_crop_diseases[:TOP_K_WHEN_UNCERTAIN]
    if disease == "Healthy":
        return "healthy", []
    return "direct_match", []


def adjusted_status(status: str, predicted: str, true_label: str) -> str:
    if status != "not_a_target_leaf" and LABEL_MAP[predicted][0] != LABEL_MAP[true_label][0]:
        return "crop_mismatch"
    return status


def prepare_rows(old_logic) -> tuple[list[dict], list[dict[str, str]]]:
    v5_rows, v5_fields = read_rows(V5_PREDICTIONS)
    v7_rows, _ = read_rows(V7_PREDICTIONS)
    wrong_rows, _ = read_rows(V7_WRONG_ANSWERS)
    if len(v5_rows) != EXPECTED_IMAGES or len(v7_rows) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} aligned rows; found v5={len(v5_rows)}, v7={len(v7_rows)}"
        )
    required = {"true", "top-1", "status", "candidates"}
    if not required.issubset(v5_fields):
        raise RuntimeError(f"V5 predictions missing required fields: {sorted(required - set(v5_fields))}")
    valid_classes = {
        field[len("prob__"):] for field in v5_fields if field.startswith("prob__")
    }
    if len(valid_classes) != 17:
        raise RuntimeError(f"Expected 17 probability classes, found {len(valid_classes)}")
    v7_by_path = {row["path"]: row for row in v7_rows}
    if len(v7_by_path) != len(v7_rows):
        raise ValueError("V7 predictions contain duplicate paths")
    wrong_by_path = {row["path"]: row for row in wrong_rows}
    if len(wrong_by_path) != len(wrong_rows):
        raise ValueError("V7 wrong-answer file contains duplicate paths")

    prepared: list[dict] = []
    for row_number, v5 in enumerate(v5_rows, start=2):
        if v5["path"] not in v7_by_path:
            raise ValueError(f"V7 row missing for v5 path: {v5['path']}")
        v7 = v7_by_path[v5["path"]]
        true_label = v5["true"]
        if true_label not in valid_classes or true_label not in LABEL_MAP:
            raise ValueError(f"Unknown true label on row {row_number}: {true_label!r}")
        probabilities = {
            field[len("prob__"):]: float(v5[field])
            for field in v5_fields
            if field.startswith("prob__")
        }
        if set(probabilities) != valid_classes:
            raise ValueError(f"Incomplete probability row on CSV row {row_number}")
        predicted = max(probabilities, key=probabilities.__getitem__)
        if predicted != v5["top-1"] or predicted != v7["top_label"]:
            raise ValueError(f"Probability argmax mismatch on row {row_number}")
        if v7["true"] != true_label:
            raise ValueError(f"True-label mismatch between v5 and v7 on row {row_number}")
        declared_crop = LABEL_MAP[true_label][0]
        if v7["true_crop"] != declared_crop:
            raise ValueError(f"Declared crop mismatch on row {row_number}")

        status, candidate_labels = raw_policy_status(predicted, probabilities, v5["status"])
        expected_adjusted = adjusted_status(status, predicted, true_label)
        if expected_adjusted != v7["v7_status"]:
            raise ValueError(
                f"Recomputed v7 status differs on row {row_number}: "
                f"{expected_adjusted} != {v7['v7_status']}"
            )
        saved_candidate_labels = json.loads(v7["v7_candidates"])
        if saved_candidate_labels != candidate_labels:
            raise ValueError(
                f"Recomputed ordered candidate list differs on row {row_number}: "
                f"{candidate_labels!r} != {saved_candidate_labels!r}"
            )
        if status in old_logic.CONFIRM_STATUSES:
            parsed_v7 = [(label, probabilities[label]) for label in candidate_labels]
            if len(parsed_v7) < 2:
                raise ValueError(f"Expected at least two v7 candidates on row {row_number}")
        else:
            parsed_v7 = []

        v5_status = v5["status"]
        if v5_status in old_logic.CONFIRM_STATUSES:
            parsed_v5 = old_logic.parse_candidates(v5["candidates"], valid_classes, row_number)
        else:
            parsed_v5 = []
        prepared.append({
            **v5,
            "status": status,
            "_parsed_candidates": parsed_v7,
            "_v5_status": v5_status,
            "_v5_candidates": parsed_v5,
            "_v7_candidates": parsed_v7,
            "_v7_status": status,
            "_top_label": predicted,
        })

    v7_wrong_set = set(wrong_by_path)
    recomputed_wrong_set = {
        row["path"] for row in prepared
        if adjusted_status(row["_v7_status"], row["_top_label"], row["true"])
        in old_logic.DIRECT_STATUSES
        and row["true"] != row["_top_label"]
    }
    if v7_wrong_set != recomputed_wrong_set:
        raise ValueError("V7 wrong_direct_answers_v7.csv does not match recomputed direct errors")
    return prepared, valid_classes


def candidate_delta(old_logic, rows: list[dict], scenario: str, with_crop_rule: bool) -> dict[str, Fraction]:
    deltas: dict[str, Fraction] = defaultdict(Fraction)
    for row in rows:
        true_label = row["true"]
        predicted = row["_top_label"]
        true_crop = old_logic.crop_of(true_label)
        old_status = row["_v5_status"]
        new_status = row["_v7_status"]
        if with_crop_rule:
            if old_status != old_logic.OOD_STATUS and old_logic.crop_of(predicted) != true_crop:
                old_status = "crop_mismatch"
            if new_status != old_logic.OOD_STATUS and old_logic.crop_of(predicted) != true_crop:
                new_status = "crop_mismatch"
        if old_status in {old_logic.OOD_STATUS, "crop_mismatch"} and new_status in {
            old_logic.OOD_STATUS, "crop_mismatch"
        }:
            continue

        old_wrong = Fraction(0)
        new_wrong = Fraction(0)
        if old_status in old_logic.DIRECT_STATUSES and predicted != true_label:
            old_wrong = Fraction(1)
        elif old_status in old_logic.CONFIRM_STATUSES:
            old_wrong = old_logic.confirmation_outcome(
                scenario, row["_v5_candidates"], true_label
            )[1]
        if new_status in old_logic.DIRECT_STATUSES and predicted != true_label:
            new_wrong = Fraction(1)
        elif new_status in old_logic.CONFIRM_STATUSES:
            new_wrong = old_logic.confirmation_outcome(
                scenario, row["_v7_candidates"], true_label
            )[1]
        deltas[true_label] += new_wrong - old_wrong
    return deltas


def read_v5_table(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    rows, _ = read_rows(path)
    indexed = {
        (row["crop_rule"], row["scenario"], row["scope"]): row
        for row in rows
    }
    if len(indexed) != len(rows):
        raise ValueError("V5 farmer table has duplicate scenario/scope keys")
    return indexed


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUTPUT_DIR.exists() or any(path.exists() for path in (
        SUMMARY_PATH, TABLE_PATH, COMPARISON_PATH
    )):
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")

    old_logic = load_old_logic()
    rows, _valid_classes = prepare_rows(old_logic)
    scenario_rows, candidate_rows = old_logic.build_results(rows)
    v5_table = read_v5_table(V5_TABLE)
    v7_table = {
        (row["crop_rule"], row["scenario"], row["scope"]): row
        for row in scenario_rows
    }
    if set(v5_table) != set(v7_table):
        raise ValueError("V5 and V7 scenario tables have different row keys")

    comparison: list[dict] = []
    for key in sorted(v5_table):
        old = v5_table[key]
        new = v7_table[key]
        old_rate = float(old["end_to_end_wrong_per_1000_valid"])
        new_rate = float(new["end_to_end_wrong_per_1000_valid"])
        comparison.append({
            "crop_rule": key[0],
            "scenario": key[1],
            "scope": key[2],
            "metric": "end_to_end_wrong_per_1000_valid",
            "v5_value": f"{old_rate:.12g}",
            "v7_value": f"{new_rate:.12g}",
            "difference_v7_minus_v5": f"{new_rate - old_rate:.12g}",
            "v5_denominator": old["valid_leaf_images_denominator"],
            "v7_denominator": new["valid_leaf_images_denominator"],
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    old_logic.write_csv(TABLE_PATH, scenario_rows)
    write_csv(COMPARISON_PATH, comparison)

    lines = [
        "Policy v7 (final). Offline simulation on saved validation predictions; validation was reused for earlier checks; no human study; results depend on assumed farmer behaviour.",
        "",
        f"prediction_inputs={V7_PREDICTIONS} and {V5_PREDICTIONS}",
        f"validation_images={len(rows)}",
        "inputs=CSV predictions/probabilities only; no model inference, LLM, or network calls",
        "Declared-crop assumption: declared crop = true crop for the main crop-consistent table.",
        "The existing simulation has no separate wrong-declared-crop scenario; its original WITH and WITHOUT crop-consistency scenarios are retained.",
        "S3 and S5 figures are exact expected values, not random samples.",
        "End-to-end wrong advice = wrong direct advice + wrong confirmation-flow advice.",
        "Rate among advice includes direct advice plus simulated confirmation advice; confirm wrong rate is also shown separately.",
        "S4 group categorization: when multiple wrong candidates are listed, assign its wrong answer to the first-listed wrong candidate.",
        "A wrong pair is inside CONFUSABLE_GROUPS only when both true and advised class occur together in at least one configured group.",
        "The v7 confirmation status and ordered candidate labels were exactly reproduced from v5 probability columns and the current policy, and matched predictions_v7.csv.",
        "",
        f"TABLE: WITHOUT crop-consistency — scenario outcomes (Overall and by true crop; denominators exclude OOD only)",
        old_logic.scenario_table(scenario_rows, "WITHOUT crop-consistency"),
        "",
        "TABLE: WITHOUT crop-consistency — candidate exposure",
        old_logic.candidate_table(candidate_rows, "WITHOUT crop-consistency"),
        "",
        "TABLE: WITHOUT crop-consistency — wrong advice by confusable-pair membership",
        old_logic.group_table(scenario_rows, "WITHOUT crop-consistency"),
        "",
        "TABLE: WITH crop-consistency — scenario outcomes (declared crop = true crop; denominators exclude OOD and crop_mismatch)",
        old_logic.scenario_table(scenario_rows, "WITH crop-consistency"),
        "",
        "TABLE: WITH crop-consistency — candidate exposure",
        old_logic.candidate_table(candidate_rows, "WITH crop-consistency"),
        "",
        "TABLE: WITH crop-consistency — wrong advice by confusable-pair membership",
        old_logic.group_table(scenario_rows, "WITH crop-consistency"),
        "",
        "V5 vs V7 — end-to-end wrong advice per 1,000 valid images; see comparison_v5_v7.csv for every behaviour and crop.",
        "",
        "Behavioural changes by true class (WITH crop-consistency; positive = more expected wrong advice under v7):",
    ]
    worsened: list[str] = []
    for scenario in old_logic.SCENARIOS:
        entries: list[str] = []
        for scope in old_logic.SCOPES:
            key = ("WITH crop-consistency", scenario, scope)
            delta = float(v7_table[key]["wrong_advice_total"]) - float(
                v5_table[key]["wrong_advice_total"]
            )
            if delta > 1e-12:
                class_changes = candidate_delta(old_logic, rows, scenario, True)
                if scope != "Overall":
                    class_changes = {
                        label: value for label, value in class_changes.items()
                        if old_logic.crop_of(label) == scope
                    }
                causes = [
                    f"{label} (+{float(value):.3f})"
                    for label, value in sorted(class_changes.items())
                    if value > 0
                ]
                entry = f"{scope}: +{delta:.3f} wrong advice; positive class contributions: "
                entry += ", ".join(causes) if causes else "none identified"
                entries.append(entry)
                if scope == "Overall":
                    worsened.append(f"{scenario}: " + (", ".join(causes) if causes else "unresolved"))
        lines.append(f"{scenario}: " + ("; ".join(entries) if entries else "not worse in any scope"))
    overall_verdict = (
        [f"Worse under v7: {item}" for item in worsened]
        if worsened
        else ["No behaviour has a higher overall expected wrong-advice rate under v7."]
    )
    lines.extend([
        "",
        "Overall behaviour verdict (WITH crop-consistency):",
        *overall_verdict,
        "",
        "All results are simulations under assumed farmer behaviours, not observed farmer choices or a user study.",
    ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nV5 vs V7 comparison (WITH crop-consistency):")
    print("scenario | crop | v5 wrong/1k (n) | v7 wrong/1k (n) | difference")
    for row in comparison:
        if row["crop_rule"] == "WITH crop-consistency":
            print(
                f"{row['scenario']} | {row['scope']} | {float(row['v5_value']):.3f} "
                f"({row['v5_denominator']}) | {float(row['v7_value']):.3f} "
                f"({row['v7_denominator']}) | {float(row['difference_v7_minus_v5']):+.3f}"
            )
    print("\nFiles written:")
    print(SUMMARY_PATH.relative_to(ROOT))
    print(TABLE_PATH.relative_to(ROOT))
    print(COMPARISON_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
