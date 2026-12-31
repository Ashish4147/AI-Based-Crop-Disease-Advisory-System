"""One-time final validation of the frozen production pipeline.

The policy status is assigned by ImageClassifier.classify_image from the
production module.  This script only records the production result and adds
the requested aggregate metrics; it does not modify application code.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import tensorflow as tf

# When executed by path, make the repository root available for the frozen
# production imports below.  This changes no production code or settings.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_classifier import (
    CROP_THRESHOLDS,
    EXPECTED_CLASS_NAMES,
    ImageClassifier,
    LABEL_MAP,
    load_image,
)


OUTPUT_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = ROOT.parent / "New_Data_split_v3" / "validation"
EXPECTED_IMAGES = 7568
TEMPERATURE_EXPECTED = 0.666
TEMPERATURE_TOLERANCE = 0.001
STATUS_ORDER = (
    "direct_match",
    "healthy",
    "needs_confirmation",
    "uncertain",
    "not_a_target_leaf",
)
HEALTHY_BY_CLASS = {label: LABEL_MAP[label][1] == "Healthy" for label in EXPECTED_CLASS_NAMES}
PROB_COLUMNS = [f"prob__{label}" for label in EXPECTED_CLASS_NAMES]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_paths() -> list[tuple[Path, str]]:
    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    found: list[tuple[Path, str]] = []
    for path in sorted(VALIDATION_DIR.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in allowed:
            continue
        true_label = path.parent.name
        if true_label not in EXPECTED_CLASS_NAMES:
            raise RuntimeError(f"Unexpected validation class directory: {path.parent}")
        found.append((path, true_label))
    if len(found) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} validation images, found {len(found)}"
        )
    return found


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT.parent).as_posix()


def validation_file_list_hash(items: list[tuple[Path, str]]) -> str:
    text = "\n".join(relative_path(path) for path, _true in items) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PredictCapture:
    """Proxy used only to record the raw model output used by production."""

    def __init__(self, model, capture: dict[str, np.ndarray]):
        self._model = model
        self._capture = capture

    def predict(self, *args, **kwargs):
        output = self._model.predict(*args, **kwargs)
        self._capture["raw"] = np.asarray(output[0], dtype=np.float64)
        return output

    def __getattr__(self, name):
        return getattr(self._model, name)


def classify_and_record(
    classifier: ImageClassifier, path: Path, true_label: str
) -> dict[str, object]:
    """Call the production status path and retain its raw probabilities."""

    captured: dict[str, np.ndarray] = {}
    original_model = classifier.model
    classifier.model = PredictCapture(original_model, captured)
    try:
        result = classifier.classify_image(str(path))
    finally:
        classifier.model = original_model

    # The production OOD path returns before the classifier model call.  The
    # raw prediction is still required for the raw-model report and comparison
    # table, so obtain it only for those OOD-rejected images.
    if "raw" not in captured:
        image = load_image(str(path))
        captured["raw"] = np.asarray(
            original_model.predict(np.expand_dims(image, 0), verbose=0)[0],
            dtype=np.float64,
        )

    raw_probs = captured["raw"]
    raw_total = float(raw_probs.sum())
    if raw_probs.shape != (len(EXPECTED_CLASS_NAMES),) or raw_total <= 0.0:
        raise RuntimeError(f"Invalid raw model output for {path}: {raw_probs.shape}")
    raw_probs = raw_probs / raw_total
    calibrated = np.asarray(classifier._calibrate(raw_probs), dtype=np.float64)
    top_index = int(np.argmax(calibrated))
    top_label = EXPECTED_CLASS_NAMES[top_index]

    if result.status != "not_a_target_leaf" and result.raw_label != top_label:
        raise RuntimeError(
            f"Production top label mismatch for {path}: {result.raw_label!r} vs {top_label!r}"
        )

    candidates = [
        (f"{result.crop} {disease}", float(weight))
        for disease, weight in result.candidate_diseases
    ]
    true_crop, true_disease = LABEL_MAP[true_label]
    candidate_labels = [label for label, _weight in candidates]
    candidate_hit = (
        result.status in {"needs_confirmation", "uncertain"}
        and true_label in candidate_labels
    )
    candidate_first = (
        result.status in {"needs_confirmation", "uncertain"}
        and bool(candidate_labels)
        and candidate_labels[0] == true_label
    )

    return {
        "path": relative_path(path),
        "true": true_label,
        "top1": top_label,
        "raw_probs": raw_probs,
        "calibrated_probs": calibrated,
        "ood_score": result.ood_score,
        "status": result.status,
        "candidates": candidates,
        "candidate_hit": candidate_hit,
        "candidate_first": candidate_first,
        "confidence": float(calibrated[top_index]),
        "crop": true_crop,
        "predicted_crop": LABEL_MAP[top_label][0],
        "true_disease": true_disease,
    }


def wilson(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = successes / total
    denominator = 1.0 + (z * z / total)
    center = (p + z * z / (2.0 * total)) / denominator
    margin = z * np.sqrt((p * (1.0 - p) / total) + (z * z / (4.0 * total * total))) / denominator
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def raw_metrics(records: list[dict[str, object]]) -> tuple[dict[str, float], list[dict[str, object]]]:
    total = len(records)
    correct = sum(record["true"] == record["top1"] for record in records)
    per_class: list[dict[str, object]] = []
    f1_values: list[float] = []
    for label in EXPECTED_CLASS_NAMES:
        support = sum(record["true"] == label for record in records)
        predicted = sum(record["top1"] == label for record in records)
        tp = sum(record["true"] == label and record["top1"] == label for record in records)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
        f1_values.append(f1)
        per_class.append(
            {
                "class": label,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return {
        "accuracy": correct / total,
        "macro_f1": sum(f1_values) / len(f1_values),
    }, per_class


def policy_safety(records: list[dict[str, object]], subset_key: str | None = None, subset_value: str | None = None) -> dict[str, object]:
    subset = [
        record
        for record in records
        if subset_key is None or record[subset_key] == subset_value
    ]
    total = len(subset)
    answered = [record for record in subset if record["status"] in {"direct_match", "healthy"}]
    correct = [record for record in answered if record["true"] == record["top1"]]
    coverage_low, coverage_high = wilson(len(answered), total)
    accuracy_low, accuracy_high = wilson(len(correct), len(answered))
    return {
        "total": total,
        "answered": len(answered),
        "coverage": len(answered) / total if total else 0.0,
        "coverage_low": coverage_low,
        "coverage_high": coverage_high,
        "correct": len(correct),
        "accuracy": len(correct) / len(answered) if answered else 0.0,
        "accuracy_low": accuracy_low,
        "accuracy_high": accuracy_high,
        "wrong": len(answered) - len(correct),
    }


def status_counts(records: list[dict[str, object]]) -> OrderedDict[str, int]:
    counts = OrderedDict((status, 0) for status in STATUS_ORDER)
    for record in records:
        status = str(record["status"])
        if status not in counts:
            raise RuntimeError(f"Unexpected production status: {status}")
        counts[status] += 1
    return counts


def fmt_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def fmt_ci(low: float, high: float) -> str:
    return f"{fmt_pct(low)}-{fmt_pct(high)}"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [" | ".join(headers), " | ".join("---" for _ in headers)]
    lines.extend(" | ".join(str(value) for value in row) for row in rows)
    return "\n".join(lines)


def write_predictions(records: list[dict[str, object]]) -> None:
    fields = ["path", "true", "top-1", *PROB_COLUMNS, "ood_score", "status", "candidates"]
    with (OUTPUT_DIR / "final_validation_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {
                "path": record["path"],
                "true": record["true"],
                "top-1": record["top1"],
                "ood_score": "" if record["ood_score"] is None else f"{float(record['ood_score']):.12g}",
                "status": record["status"],
                "candidates": "; ".join(
                    f"{label}:{weight:.9f}" for label, weight in record["candidates"]
                ),
            }
            row.update(
                {
                    column: f"{float(value):.12g}"
                    for column, value in zip(PROB_COLUMNS, record["calibrated_probs"])
                }
            )
            writer.writerow(row)


def write_wrong_direct(records: list[dict[str, object]]) -> None:
    fields = ["image_path", "true", "predicted", "calibrated_confidence", "crop"]
    with (OUTPUT_DIR / "wrong_direct_answers.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            if record["status"] not in {"direct_match", "healthy"} or record["true"] == record["top1"]:
                continue
            writer.writerow(
                {
                    "image_path": record["path"],
                    "true": record["true"],
                    "predicted": record["top1"],
                    "calibrated_confidence": f"{float(record['confidence']):.12g}",
                    "crop": record["crop"],
                }
            )


def write_per_class_metrics(records: list[dict[str, object]], raw_rows: list[dict[str, object]]) -> None:
    fields = [
        "class", "support", "raw_precision", "raw_recall", "raw_f1",
        "direct_match_count", "healthy_count", "needs_confirmation_count",
        "uncertain_count", "not_a_target_leaf_count", "not_a_target_leaf_rate",
        "direct_answered", "direct_coverage", "coverage_wilson_95_low",
        "coverage_wilson_95_high", "direct_correct", "direct_accuracy",
        "accuracy_wilson_95_low", "accuracy_wilson_95_high", "wrong_direct",
    ]
    raw_by_class = {row["class"]: row for row in raw_rows}
    with (OUTPUT_DIR / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in EXPECTED_CLASS_NAMES:
            subset = [record for record in records if record["true"] == label]
            safety = policy_safety(records, "true", label)
            counts = Counter(record["status"] for record in subset)
            writer.writerow(
                {
                    "class": label,
                    "support": raw_by_class[label]["support"],
                    "raw_precision": f"{raw_by_class[label]['precision']:.8f}",
                    "raw_recall": f"{raw_by_class[label]['recall']:.8f}",
                    "raw_f1": f"{raw_by_class[label]['f1']:.8f}",
                    "direct_match_count": counts["direct_match"],
                    "healthy_count": counts["healthy"],
                    "needs_confirmation_count": counts["needs_confirmation"],
                    "uncertain_count": counts["uncertain"],
                    "not_a_target_leaf_count": counts["not_a_target_leaf"],
                    "not_a_target_leaf_rate": f"{counts['not_a_target_leaf'] / len(subset):.8f}",
                    "direct_answered": safety["answered"],
                    "direct_coverage": f"{safety['coverage']:.8f}",
                    "coverage_wilson_95_low": f"{safety['coverage_low']:.8f}",
                    "coverage_wilson_95_high": f"{safety['coverage_high']:.8f}",
                    "direct_correct": safety["correct"],
                    "direct_accuracy": f"{safety['accuracy']:.8f}",
                    "accuracy_wilson_95_low": f"{safety['accuracy_low']:.8f}",
                    "accuracy_wilson_95_high": f"{safety['accuracy_high']:.8f}",
                    "wrong_direct": safety["wrong"],
                }
            )


def write_confusion_matrix(records: list[dict[str, object]]) -> None:
    fields = ["true_class", *EXPECTED_CLASS_NAMES]
    with (OUTPUT_DIR / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for true_label in EXPECTED_CLASS_NAMES:
            counts = Counter(
                record["top1"] for record in records if record["true"] == true_label
            )
            writer.writerow({"true_class": true_label, **{label: counts[label] for label in EXPECTED_CLASS_NAMES}})


def comparison_rows(records: list[dict[str, object]]) -> list[dict[str, object]]:
    total = len(records)
    argmax_answered = records
    threshold_answered = [
        record for record in records if float(np.max(record["calibrated_probs"])) >= 0.7
    ]
    final_answered = [
        record for record in records if record["status"] in {"direct_match", "healthy"}
    ]
    methods = [
        ("argmax_no_policy", argmax_answered),
        ("single_threshold_0.7_no_groups", threshold_answered),
        ("final_frozen_policy", final_answered),
    ]
    rows = []
    for name, answered in methods:
        correct = sum(record["true"] == record["top1"] for record in answered)
        rows.append(
            {
                "method": name,
                "total_images": total,
                "answered": len(answered),
                "coverage": len(answered) / total,
                "accuracy_among_answered": correct / len(answered) if answered else 0.0,
                "wrong_answered": len(answered) - correct,
            }
        )
    return rows


def write_comparison(rows: list[dict[str, object]]) -> None:
    fields = [
        "method", "total_images", "answered", "coverage",
        "accuracy_among_answered", "wrong_answered",
    ]
    with (OUTPUT_DIR / "policy_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "coverage": f"{row['coverage']:.8f}", "accuracy_among_answered": f"{row['accuracy_among_answered']:.8f}"})


def build_summary(
    records: list[dict[str, object]],
    raw_summary: dict[str, float],
    raw_rows: list[dict[str, object]],
    comparison: list[dict[str, object]],
    hashes: OrderedDict[str, str],
    started_at: str,
    elapsed: float,
    classifier: ImageClassifier,
) -> str:
    lines: list[str] = []
    lines.append("FINAL VALIDATION V5 SUMMARY")
    lines.append(f"images={len(records)}")
    lines.append(f"temperature={classifier.temperature:.12g}")
    lines.append(f"elapsed_seconds={elapsed:.3f}")
    lines.append("")

    lines.append("RAW MODEL")
    lines.append(table(
        ["metric", "value"],
        [["accuracy", fmt_pct(raw_summary["accuracy"])], ["macro_f1", f"{raw_summary['macro_f1']:.6f}"]],
    ))
    lines.append("")
    lines.append("RAW PER-CLASS PRECISION/RECALL/F1")
    lines.append(table(
        ["class", "support", "precision", "recall", "f1"],
        [[row["class"], row["support"], f"{row['precision']:.6f}", f"{row['recall']:.6f}", f"{row['f1']:.6f}"] for row in raw_rows],
    ))
    lines.append("")

    counts = status_counts(records)
    lines.append("POLICY STATUS COUNTS")
    lines.append(table(
        ["status", "count", "percentage"],
        [[status, counts[status], fmt_pct(counts[status] / len(records))] for status in STATUS_ORDER],
    ))
    lines.append("")

    lines.append("NOT_A_TARGET_LEAF BY CROP")
    crops = sorted({LABEL_MAP[label][0] for label in EXPECTED_CLASS_NAMES})
    lines.append(table(
        ["crop", "total", "not_a_target_leaf", "rate"],
        [
            [crop, sum(record["crop"] == crop for record in records),
             sum(record["crop"] == crop and record["status"] == "not_a_target_leaf" for record in records),
             fmt_pct(sum(record["crop"] == crop and record["status"] == "not_a_target_leaf" for record in records) / sum(record["crop"] == crop for record in records))]
            for crop in crops
        ],
    ))
    lines.append("")

    lines.append("NOT_A_TARGET_LEAF BY TRUE CLASS")
    lines.append(table(
        ["class", "total", "not_a_target_leaf", "rate"],
        [
            [label, sum(record["true"] == label for record in records),
             sum(record["true"] == label and record["status"] == "not_a_target_leaf" for record in records),
             fmt_pct(sum(record["true"] == label and record["status"] == "not_a_target_leaf" for record in records) / sum(record["true"] == label for record in records))]
            for label in EXPECTED_CLASS_NAMES
        ],
    ))
    lines.append("")

    lines.append("DIRECT-ANSWER SAFETY BY CROP; 95% WILSON INTERVALS")
    crop_safety_rows = []
    for crop in crops:
        safety = policy_safety(records, "crop", crop)
        crop_safety_rows.append([
            crop, safety["total"], safety["answered"], fmt_pct(safety["coverage"]),
            fmt_ci(safety["coverage_low"], safety["coverage_high"]), safety["correct"],
            fmt_pct(safety["accuracy"]), fmt_ci(safety["accuracy_low"], safety["accuracy_high"]), safety["wrong"],
        ])
    lines.append(table(
        ["crop", "total", "answered", "coverage", "coverage CI95", "correct", "accuracy", "accuracy CI95", "wrong"],
        crop_safety_rows,
    ))
    lines.append("")

    lines.append("DIRECT-ANSWER SAFETY BY TRUE CLASS; 95% WILSON INTERVALS")
    class_safety_rows = []
    for label in EXPECTED_CLASS_NAMES:
        safety = policy_safety(records, "true", label)
        class_safety_rows.append([
            label, safety["total"], safety["answered"], fmt_pct(safety["coverage"]),
            fmt_ci(safety["coverage_low"], safety["coverage_high"]), safety["correct"],
            fmt_pct(safety["accuracy"]), fmt_ci(safety["accuracy_low"], safety["accuracy_high"]), safety["wrong"],
        ])
    lines.append(table(
        ["class", "total", "answered", "coverage", "coverage CI95", "correct", "accuracy", "accuracy CI95", "wrong"],
        class_safety_rows,
    ))
    lines.append("")

    diseased_as_healthy = [
        record for record in records
        if record["status"] in {"direct_match", "healthy"}
        and not HEALTHY_BY_CLASS[record["true"]]
        and HEALTHY_BY_CLASS[record["top1"]]
    ]
    healthy_as_disease = [
        record for record in records
        if record["status"] in {"direct_match", "healthy"}
        and HEALTHY_BY_CLASS[record["true"]]
        and not HEALTHY_BY_CLASS[record["top1"]]
    ]
    lines.append("DIRECT-ANSWER HEALTHY/DISEASE CONFUSIONS")
    lines.append(table(
        ["error type", "count"],
        [["diseased predicted as Healthy", len(diseased_as_healthy)], ["Healthy predicted as disease", len(healthy_as_disease)]],
    ))
    lines.append("")

    candidate_records = [record for record in records if record["status"] in {"needs_confirmation", "uncertain"}]
    lines.append("NEEDS_CONFIRMATION AND UNCERTAIN CANDIDATE METRICS")
    candidate_rows = []
    for status in ("needs_confirmation", "uncertain", "combined"):
        subset = candidate_records if status == "combined" else [record for record in candidate_records if record["status"] == status]
        hit = sum(bool(record["candidate_hit"]) for record in subset)
        first = sum(bool(record["candidate_first"]) for record in subset)
        candidate_rows.append([status, len(subset), fmt_pct(hit / len(subset) if subset else 0.0), fmt_pct(first / len(subset) if subset else 0.0)])
    lines.append(table(["status", "cases", "candidate-hit rate", "true-class-first rate"], candidate_rows))
    lines.append("")

    lines.append("POLICY COMPARISON ON THE SAME IMAGES")
    lines.append(table(
        ["method", "coverage", "accuracy among answered", "wrong answered"],
        [[row["method"], fmt_pct(row["coverage"]), fmt_pct(row["accuracy_among_answered"]), row["wrong_answered"]] for row in comparison],
    ))
    lines.append("Definitions: argmax_no_policy answers every image; single_threshold_0.7_no_groups answers when calibrated top-1 >= 0.7; final_frozen_policy uses production statuses including the OOD gate and confusable groups.")
    lines.append("")

    lines.append("REPRODUCIBILITY")
    lines.append(f"run_datetime={started_at}")
    lines.append(f"python={platform.python_version()}")
    lines.append(f"tensorflow={tf.__version__}")
    lines.append("")
    lines.append("RUN NOTES")
    lines.append("The first two launch attempts crashed before any validation image was processed: the first lacked the repository root on sys.path, and the second compared the precise temperature 0.6659619649746094 too strictly with the displayed value 0.666. Both fixes were made only in this new script; the successful run used unchanged production settings.")
    for name, digest in hashes.items():
        lines.append(f"{name}_sha256={digest}")
    lines.append(f"temperature_assertion={classifier.temperature:.12g} (expected {TEMPERATURE_EXPECTED})")
    lines.append("")
    lines.append("The validation split had already been used earlier for model evaluation and for one earlier policy check (before the OOD gate, Rice group and KB cleaning). The Rice group was motivated partly by that earlier observation. The thresholds, groups and OOD gate were designed on inner_val.")
    return "\n".join(lines) + "\n"


def main() -> int:
    run_started = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    started = time.perf_counter()
    items = validation_paths()

    model_path = ROOT / "training_v4" / "unified_crop_model_v4_large_infer.keras"
    temperature_path = ROOT / "training_v4" / "temperature.json"
    ood_dir = ROOT / "ood_gate"
    required_hash_paths = OrderedDict([
        ("model", model_path),
        ("temperature", temperature_path),
        ("Full_KB_Dataset", ROOT / "Full_KB_Dataset.csv"),
        ("image_classifier", ROOT / "image_classifier.py"),
        ("safety_policy", ROOT / "safety_policy.py"),
    ])
    for path in required_hash_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in sorted(ood_dir.iterdir()):
        if path.is_file():
            required_hash_paths[f"ood_gate__{path.name.replace('.', '_')}"] = path
    hashes = OrderedDict((name, sha256_file(path)) for name, path in required_hash_paths.items())
    hashes["validation_file_list"] = validation_file_list_hash(items)

    classifier = ImageClassifier(require_ood_gate=True)
    if abs(classifier.temperature - TEMPERATURE_EXPECTED) > TEMPERATURE_TOLERANCE:
        raise RuntimeError(
            f"Temperature mismatch: loaded {classifier.temperature}, expected {TEMPERATURE_EXPECTED}"
        )

    records: list[dict[str, object]] = []
    for index, (path, true_label) in enumerate(items, start=1):
        records.append(classify_and_record(classifier, path, true_label))
        if index % 250 == 0 or index == len(items):
            print(f"processed {index}/{len(items)}")

    raw_summary, raw_rows = raw_metrics(records)
    comparison = comparison_rows(records)
    write_predictions(records)
    write_wrong_direct(records)
    write_per_class_metrics(records, raw_rows)
    write_confusion_matrix(records)
    write_comparison(comparison)

    summary = build_summary(
        records,
        raw_summary,
        raw_rows,
        comparison,
        hashes,
        run_started,
        time.perf_counter() - started,
        classifier,
    )
    (OUTPUT_DIR / "final_validation_summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
