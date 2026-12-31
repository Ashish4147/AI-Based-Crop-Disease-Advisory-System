"""Evaluation-only comparison using saved inner_val predictions.

This script intentionally does not import the model or touch any dataset split.
It reads only policy_innerval/inner_val_predictions.csv.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
POLICY_DIR = PROJECT_ROOT / "experiment_results_v4" / "policy_innerval"
PREDICTIONS_PATH = POLICY_DIR / "inner_val_predictions.csv"
TABLE_PATH = POLICY_DIR / "policy_percrop_table.csv"
SUMMARY_PATH = POLICY_DIR / "policy_percrop_summary.txt"

GROUPS_P1 = {
    "G1": frozenset({"Tomato Septoria", "Tomato Verticillium Wilt"}),
    "G2": frozenset({"Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"}),
    "G3": frozenset({"Tomato Spider Mites", "Tomato Target Spot"}),
    "G4": frozenset({"Rice Bacterial Leaf Blight", "Rice Leaf Blast", "Rice Brown Spot"}),
}
GROUPS_CUSTOM_TOMATO = {name: labels for name, labels in GROUPS_P1.items() if name in {"G1", "G2", "G3"}}


def crop_of(label: str) -> str:
    return label.split(" ", 1)[0]


def healthy(label: str) -> bool:
    return label.endswith(" Healthy")


def group_names(top1: str, groups: dict) -> list[str]:
    return [name for name, labels in groups.items() if top1 in labels]


def evaluate_row(row: dict, thresholds: dict[str, float], groups: dict, grouped_crops: set[str]) -> dict:
    crop = crop_of(row["true"])
    top1 = row["top1"]
    confidence = float(row["top1_calibrated_conf"])
    active_groups = group_names(top1, groups) if crop in grouped_crops else []
    if active_groups:
        candidate_set = sorted(set().union(*(groups[name] for name in active_groups)))
        status = "needs confirmation"
    elif confidence >= thresholds[crop]:
        status = "healthy_with_caveat" if healthy(top1) else "direct"
        candidate_set = []
    else:
        status = "uncertain"
        candidate_set = []

    is_direct = status in {"direct", "healthy_with_caveat"}
    is_correct_direct = is_direct and top1 == row["true"]
    is_wrong_direct = is_direct and top1 != row["true"]
    return {
        "status": status,
        "candidate_set": candidate_set,
        "true_in_candidates": status == "needs confirmation" and row["true"] in candidate_set,
        "direct": is_direct,
        "direct_correct": is_correct_direct,
        "direct_wrong": is_wrong_direct,
        "diseased_to_healthy_direct": is_direct and not healthy(row["true"]) and healthy(top1),
        "healthy_with_caveat": status == "healthy_with_caveat",
    }


def metric_rows(predictions: list[dict], name: str, thresholds: dict[str, float], groups: dict, grouped_crops: set[str]) -> list[dict]:
    decisions = [evaluate_row(row, thresholds, groups, grouped_crops) for row in predictions]
    output = []
    for scope in ("Overall", "Potato", "Tomato", "Rice"):
        indices = range(len(predictions)) if scope == "Overall" else [
            i for i, row in enumerate(predictions) if crop_of(row["true"]) == scope
        ]
        scoped = [decisions[i] for i in indices]
        total = len(scoped)
        direct = [item for item in scoped if item["direct"]]
        confirmations = [item for item in scoped if item["status"] == "needs confirmation"]
        uncertain = [item for item in scoped if item["status"] == "uncertain"]

        def rate(n, d):
            return n / d if d else None

        output.append({
            "configuration": name,
            "scope": scope,
            "potato_threshold": thresholds["Potato"],
            "rice_threshold": thresholds["Rice"],
            "tomato_threshold": thresholds["Tomato"],
            "images": total,
            "direct_count": len(direct),
            "direct_coverage": rate(len(direct), total),
            "direct_accuracy": rate(sum(item["direct_correct"] for item in direct), len(direct)),
            "wrong_direct_count": sum(item["direct_wrong"] for item in direct),
            "confirmation_count": len(confirmations),
            "confirmation_rate": rate(len(confirmations), total),
            "confirmation_can_fix_rate": rate(sum(item["true_in_candidates"] for item in confirmations), len(confirmations)),
            "confirmation_cannot_fix_rate": rate(sum(not item["true_in_candidates"] for item in confirmations), len(confirmations)),
            "uncertain_count": len(uncertain),
            "uncertain_rate": rate(len(uncertain), total),
            "diseased_predicted_healthy_direct_count": sum(item["diseased_to_healthy_direct"] for item in direct),
            "healthy_with_caveat_direct_count": sum(item["healthy_with_caveat"] for item in direct),
        })
    return output


def pct(value):
    return "NA" if value is None else f"{100 * value:.2f}%"


def write_csv(rows: list[dict]) -> None:
    fields = [
        "configuration", "scope", "potato_threshold", "rice_threshold", "tomato_threshold", "images",
        "direct_count", "direct_coverage", "direct_accuracy", "wrong_direct_count", "confirmation_count",
        "confirmation_rate", "confirmation_can_fix_rate", "confirmation_cannot_fix_rate", "uncertain_count",
        "uncertain_rate", "diseased_predicted_healthy_direct_count", "healthy_with_caveat_direct_count",
    ]
    with TABLE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: list[dict], configuration: str) -> list[str]:
    lines = [
        f"configuration: {configuration}",
        "scope | direct coverage | direct accuracy | wrong direct | confirmation | can-fix / cannot-fix | uncertain | diseased->Healthy direct | Healthy caveat direct",
    ]
    for row in rows:
        if row["configuration"] != configuration:
            continue
        lines.append(
            f"{row['scope']} | {pct(row['direct_coverage'])} | {pct(row['direct_accuracy'])} | "
            f"{row['wrong_direct_count']} | {pct(row['confirmation_rate'])} ({row['confirmation_count']}) | "
            f"{pct(row['confirmation_can_fix_rate'])} / {pct(row['confirmation_cannot_fix_rate'])} | "
            f"{pct(row['uncertain_rate'])} ({row['uncertain_count']}) | "
            f"{row['diseased_predicted_healthy_direct_count']} | {row['healthy_with_caveat_direct_count']}"
        )
    return lines


def main() -> None:
    if TABLE_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError("Refusing to overwrite existing per-crop policy outputs")

    with PREDICTIONS_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    if len(predictions) != 2649:
        raise RuntimeError(f"Expected 2,649 saved predictions, found {len(predictions)}")
    required = {"file", "true", "top1", "top1_calibrated_conf", "top2", "top2_conf", "top3", "top3_conf", "variant"}
    missing = required - set(predictions[0])
    if missing:
        raise RuntimeError(f"Saved prediction file is missing columns: {sorted(missing)}")

    configurations = [
        ("per_crop_Tomato_0.9", {"Potato": 0.7, "Rice": 0.9, "Tomato": 0.9}, GROUPS_CUSTOM_TOMATO, {"Tomato"}),
        ("per_crop_Tomato_0.8", {"Potato": 0.7, "Rice": 0.9, "Tomato": 0.8}, GROUPS_CUSTOM_TOMATO, {"Tomato"}),
        ("per_crop_Tomato_0.7", {"Potato": 0.7, "Rice": 0.9, "Tomato": 0.7}, GROUPS_CUSTOM_TOMATO, {"Tomato"}),
        ("P0_0.7", {"Potato": 0.7, "Rice": 0.7, "Tomato": 0.7}, {}, set()),
        ("P1_0.7", {"Potato": 0.7, "Rice": 0.7, "Tomato": 0.7}, GROUPS_P1, {"Potato", "Tomato", "Rice"}),
    ]
    rows = []
    for row in predictions:
        row["top1_calibrated_conf"] = float(row["top1_calibrated_conf"])
    for name, thresholds, groups, grouped_crops in configurations:
        rows.extend(metric_rows(predictions, name, thresholds, groups, grouped_crops))
    write_csv(rows)

    primary_name = "per_crop_Tomato_0.9"
    primary_thresholds = {"Potato": 0.7, "Rice": 0.9, "Tomato": 0.9}
    primary_decisions = [
        evaluate_row(row, primary_thresholds, GROUPS_CUSTOM_TOMATO, {"Tomato"})
        for row in predictions
    ]
    residuals = [
        {
            "file": row["file"],
            "true": row["true"],
            "pred": row["top1"],
            "conf": row["top1_calibrated_conf"],
            "status": decision["status"],
        }
        for row, decision in zip(predictions, primary_decisions)
        if decision["direct_wrong"]
    ]
    residuals.sort(key=lambda row: (-row["conf"], row["file"]))

    lines = [
        "Per-crop policy evaluation from saved inner_val predictions",
        "Run configuration",
        f"timestamp_local: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"input: {PREDICTIONS_PATH}",
        f"prediction_rows: {len(predictions)}",
        "model_rerun: no",
        "external_calls: 0",
        "validation_split_touched: no",
        "healthy handling: direct Healthy is status healthy_with_caveat, still counted as direct",
        "group semantics: grouped top-1 overrides threshold and goes to needs confirmation",
        "",
        "Policy comparison tables",
    ]
    for name, _, _, _ in configurations:
        lines.extend(format_table(rows, name))
        lines.append("")

    lines.extend([
        "Primary residual wrong direct answers",
        f"configuration: {primary_name}",
        "file | true | pred | conf | status",
    ])
    for row in residuals:
        lines.append(f"{row['file']} | {row['true']} | {row['pred']} | {row['conf']:.10f} | {row['status']}")
    lines.extend([
        "",
        "Honest notes",
        "- The groups and per-crop thresholds were chosen after looking at inner_val; these numbers are in-sample and optimistic.",
        "- This script did not rerun the model and did not read or modify the validation split.",
        "- P0_0.7 and P1_0.7 use the earlier all-crop comparison definitions; the custom policy uses G1-G3 only for Tomato and no groups for Rice or Potato.",
        "- The primary residual list uses per_crop_Tomato_0.9 only as an analysis reference; no final policy was selected or applied.",
        f"- Primary residual wrong direct count: {len(residuals)}.",
    ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {TABLE_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Primary residual wrong direct count: {len(residuals)}")


if __name__ == "__main__":
    main()
