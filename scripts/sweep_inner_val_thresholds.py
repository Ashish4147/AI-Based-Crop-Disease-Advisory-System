"""Confidence-threshold sweep using cached frozen-v4 inner_val predictions."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = PROJECT_ROOT / "experiment_results_v4" / "policy_innerval" / "inner_val_predictions.csv"
TEMPERATURE_PATH = PROJECT_ROOT / "training_v4" / "temperature.json"
OUTPUT_DIR = PROJECT_ROOT / "results"
CSV_OUTPUT = OUTPUT_DIR / "inner_val_threshold_sweep.csv"
JSON_OUTPUT = OUTPUT_DIR / "inner_val_threshold_sweep.json"

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
EXPECTED_ROWS = 2649


def load_rows() -> list[dict[str, str]]:
    with PREDICTIONS_PATH.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} inner_val rows, found {len(rows)}")
    bad_paths = [
        row["file"] for row in rows
        if "\\validation\\" in row["file"].lower()
        or "/validation/" in row["file"].lower()
    ]
    if bad_paths:
        raise RuntimeError(f"Cached predictions include held-out validation paths: {bad_paths[:3]}")
    required = {"file", "true", "top1", "top1_calibrated_conf"}
    missing = required - set(rows[0])
    if missing:
        raise RuntimeError(f"Cached prediction file is missing columns: {sorted(missing)}")
    return rows


def evaluate(rows: list[dict[str, str]], threshold: float, labels: list[str]) -> dict:
    accepted = [row for row in rows if float(row["top1_calibrated_conf"]) >= threshold]
    correct = sum(row["true"] == row["top1"] for row in accepted)
    wrong = len(accepted) - correct
    coverage = 100.0 * len(accepted) / len(rows)
    accuracy = 100.0 * correct / len(accepted) if accepted else None
    macro_f1 = (
        100.0 * f1_score(
            [row["true"] for row in accepted],
            [row["top1"] for row in accepted],
            labels=labels,
            average="macro",
            zero_division=0,
        )
        if accepted else None
    )
    return {
        "threshold": threshold,
        "total_images": len(rows),
        "accepted_images": len(accepted),
        "correct_accepted_images": correct,
        "wrong_accepted_images": wrong,
        "coverage_percent": round(coverage, 6),
        "abstention_rate_percent": round(100.0 - coverage, 6),
        "selective_accuracy_percent": round(accuracy, 6) if accuracy is not None else None,
        "selective_macro_f1_percent": round(macro_f1, 6) if macro_f1 is not None else None,
        "remaining_confident_error_rate_percent": round(100.0 * wrong / len(rows), 6),
    }


def main() -> int:
    rows = load_rows()
    labels = sorted({row["true"] for row in rows} | {row["top1"] for row in rows})
    with TEMPERATURE_PATH.open(encoding="utf-8") as handle:
        temperature = float(json.load(handle)["temperature"])
    results = [evaluate(rows, threshold, labels) for threshold in THRESHOLDS]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(results[0].keys())
    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_predictions": str(PREDICTIONS_PATH),
        "input_rows": len(rows),
        "split_scope": "inner_val only",
        "held_out_validation_accessed": False,
        "inference_rerun": False,
        "model": "unified_crop_model_v4_large_infer.keras (cached predictions)",
        "temperature": temperature,
        "temperature_rounded": 0.666,
        "calibration": "calibrated = p**(1/T), then renormalised",
        "production_threshold_unchanged": 0.70,
        "labels": labels,
        "thresholds": THRESHOLDS,
        "macro_f1_definition": "macro-F1 over the fixed set of 17 inner_val class labels, using accepted images only",
        "results": results,
        "output_csv": str(CSV_OUTPUT),
    }
    with JSON_OUTPUT.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("| threshold | coverage | abstention | selective accuracy | selective macro-F1 | confident error rate | accepted | wrong accepted |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in results:
        print(
            f"| {result['threshold']:.2f} | {result['coverage_percent']:.4f}% | "
            f"{result['abstention_rate_percent']:.4f}% | "
            f"{result['selective_accuracy_percent']:.4f}% | "
            f"{result['selective_macro_f1_percent']:.4f}% | "
            f"{result['remaining_confident_error_rate_percent']:.4f}% | "
            f"{result['accepted_images']} | {result['wrong_accepted_images']} |"
        )
    print(f"saved_csv: {CSV_OUTPUT}")
    print(f"saved_json: {JSON_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
