"""Choose a Rice confusable group using inner_val_full_probs.csv only."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INNER_VAL_PATH = ROOT / "experiment_results_v4" / "final_checks" / "inner_val_full_probs.csv"
SUMMARY_PATH = ROOT / "experiment_results_v4" / "policy_innerval" / "rice_group_summary.txt"

CROP_THRESHOLDS = {"Potato": 0.70, "Tomato": 0.90, "Rice": 0.90}
CURRENT_GROUPS = (
    ("Tomato Septoria", "Tomato Verticillium Wilt"),
    ("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"),
    ("Tomato Spider Mites", "Tomato Target Spot"),
)
CANDIDATE_GROUPS = {
    "current": CURRENT_GROUPS,
    "R-a": CURRENT_GROUPS + (("Rice Brown Spot", "Rice Leaf Blast"),),
    "R-b": CURRENT_GROUPS + (
        ("Rice Bacterial Leaf Blight", "Rice Brown Spot", "Rice Leaf Blast"),
    ),
}


def normalize(text: str) -> str:
    return " ".join((text or "").casefold().split())


def crop_of(label: str) -> str:
    return label.split(" ", 1)[0] if " " in label else ""


def load_rows() -> tuple[list[dict[str, str]], list[tuple[str, str]]]:
    with INNER_VAL_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "class" not in reader.fieldnames:
            raise RuntimeError("inner_val_full_probs.csv must contain class and probability columns")
        fields: list[tuple[int, str, str]] = []
        for field in reader.fieldnames:
            if not field.startswith("p_"):
                continue
            pieces = field.split("_", 2)
            if len(pieces) != 3 or not pieces[1].isdigit():
                raise RuntimeError(f"Unrecognized probability field: {field}")
            fields.append((int(pieces[1]), field, pieces[2].replace("_", " ")))
        fields.sort()
        rows = list(reader)
    if not fields:
        raise RuntimeError("No calibrated probability columns found")
    return rows, [(field, label) for _index, field, label in fields]


def group_candidates(top_label: str, groups: tuple[tuple[str, ...], ...]) -> list[str]:
    labels: list[str] = []
    for group in groups:
        if top_label in group:
            for label in group:
                if label not in labels:
                    labels.append(label)
    return labels


def evaluate(rows: list[dict[str, str]], probability_fields: list[tuple[str, str]], groups):
    result = defaultdict(int)
    by_crop = defaultdict(lambda: defaultdict(int))
    for row in rows:
        true_label = row["class"].strip()
        crop = crop_of(true_label)
        if crop not in CROP_THRESHOLDS:
            continue
        probabilities = np.asarray(
            [float(row[field]) for field, _label in probability_fields], dtype=np.float64
        )
        labels = [label for _field, label in probability_fields]
        top_index = int(np.argmax(probabilities))
        top_label = labels[top_index]
        top_confidence = float(probabilities[top_index])
        group_labels = group_candidates(top_label, groups)
        if group_labels:
            status = "needs_confirmation"
            candidates = sorted(
                group_labels,
                key=lambda label: float(probabilities[labels.index(label)]),
                reverse=True,
            )
        elif top_confidence < CROP_THRESHOLDS[crop]:
            status = "uncertain"
            same_crop_disease_indices = [
                index
                for index, label in enumerate(labels)
                if crop_of(label) == crop and normalize(label.split(" ", 1)[1]) != "healthy"
            ]
            candidates = [
                labels[index]
                for index in sorted(
                    same_crop_disease_indices,
                    key=lambda index: float(probabilities[index]),
                    reverse=True,
                )[:3]
            ]
        elif normalize(top_label.split(" ", 1)[1]) == "healthy":
            status = "healthy"
            candidates = []
        else:
            status = "direct_match"
            candidates = []

        result["total"] += 1
        crop_result = by_crop[crop]
        crop_result["total"] += 1
        if status == "direct_match":
            result["direct"] += 1
            crop_result["direct"] += 1
            if normalize(top_label) != normalize(true_label):
                result["wrong_direct"] += 1
                crop_result["wrong_direct"] += 1
            else:
                result["correct_direct"] += 1
                crop_result["correct_direct"] += 1
        if status == "needs_confirmation":
            result["needs_confirmation"] += 1
            crop_result["needs_confirmation"] += 1
        if candidates:
            result["candidate_cases"] += 1
            crop_result["candidate_cases"] += 1
            if normalize(true_label) in {normalize(label) for label in candidates}:
                result["candidate_hits"] += 1
                crop_result["candidate_hits"] += 1

    for item in (result, *by_crop.values()):
        for key in (
            "total", "direct", "wrong_direct", "correct_direct", "needs_confirmation",
            "candidate_cases", "candidate_hits",
        ):
            item.setdefault(key, 0)
        item["direct_coverage"] = item["direct"] / item["total"] if item["total"] else 0.0
        item["direct_accuracy"] = (
            item["correct_direct"] / item["direct"] if item["direct"] else None
        )
        item["needs_confirmation_rate"] = (
            item["needs_confirmation"] / item["total"] if item["total"] else 0.0
        )
        item["candidate_hit_rate"] = (
            item["candidate_hits"] / item["candidate_cases"]
            if item["candidate_cases"]
            else None
        )
    return dict(result), {crop: dict(values) for crop, values in sorted(by_crop.items())}


def metric_line(metrics: dict[str, object]) -> str:
    accuracy = "NA" if metrics["direct_accuracy"] is None else f"{metrics['direct_accuracy']:.6f}"
    candidate_hit = (
        "NA" if metrics["candidate_hit_rate"] is None else f"{metrics['candidate_hit_rate']:.6f}"
    )
    return (
        f"total={metrics['total']} direct={metrics['direct']} "
        f"direct_coverage={metrics['direct_coverage']:.6f} "
        f"wrong_direct={metrics['wrong_direct']} direct_accuracy={accuracy} "
        f"needs_confirmation={metrics['needs_confirmation']} "
        f"needs_confirmation_rate={metrics['needs_confirmation_rate']:.6f} "
        f"candidate_cases={metrics['candidate_cases']} candidate_hits={metrics['candidate_hits']} "
        f"candidate_hit_rate={candidate_hit}"
    )


def main() -> None:
    rows, probability_fields = load_rows()
    evaluations = {
        option: evaluate(rows, probability_fields, groups)
        for option, groups in CANDIDATE_GROUPS.items()
    }
    rice_metrics = {option: values[1]["Rice"] for option, values in evaluations.items()}
    both_high_confirmation = all(
        rice_metrics[option]["needs_confirmation_rate"] > 0.40 for option in ("R-a", "R-b")
    )
    if both_high_confirmation:
        chosen = min(("R-a", "R-b"), key=lambda option: (len(CANDIDATE_GROUPS[option][-1]), option))
        selection_reason = "Both candidates leave Rice needs_confirmation above 40%; smaller group selected."
    else:
        chosen = min(
            ("R-a", "R-b"),
            key=lambda option: (
                rice_metrics[option]["wrong_direct"],
                len(CANDIDATE_GROUPS[option][-1]),
                option,
            ),
        )
        selection_reason = "Fewest Rice wrong-direct selected; group size used only as the tie-break."

    lines = [
        "RICE CONFUSABLE GROUP SELECTION - INNER_VAL ONLY",
        "",
        f"input={INNER_VAL_PATH}",
        f"rows={len(rows)}",
        "No validation split, images, model, KB, temperature file, or saved result was read.",
        "Policy simulation: a top-1 in a fixed group always needs confirmation; otherwise the unchanged crop threshold is applied.",
        "Direct coverage is direct_match rows / all rows in that crop. Direct accuracy is correct direct_match rows / direct_match rows.",
        "Candidate-hit rate is true-label membership / rows showing at least one candidate.",
        "",
        "DECLARED CANDIDATES",
        "R-a = {Rice Brown Spot, Rice Leaf Blast}",
        "R-b = {Rice Bacterial Leaf Blight, Rice Brown Spot, Rice Leaf Blast}",
        "",
        "RICE COMPARISON",
        "option | total | direct coverage | wrong direct | direct accuracy | needs_confirmation rate | candidate cases | candidate hits | candidate-hit rate",
    ]
    for option in ("current", "R-a", "R-b"):
        metrics = rice_metrics[option]
        accuracy = "NA" if metrics["direct_accuracy"] is None else f"{metrics['direct_accuracy']:.6f}"
        hit_rate = "NA" if metrics["candidate_hit_rate"] is None else f"{metrics['candidate_hit_rate']:.6f}"
        lines.append(
            f"{option} | {metrics['total']} | {metrics['direct_coverage']:.6f} | "
            f"{metrics['wrong_direct']} | {accuracy} | {metrics['needs_confirmation_rate']:.6f} | "
            f"{metrics['candidate_cases']} | {metrics['candidate_hits']} | {hit_rate}"
        )

    lines.extend([
        "",
        "ALL-CROP EFFECTS",
        "The Rice-only group must leave Potato and Tomato unchanged; values below are reported for audit.",
        "option | crop | total | direct coverage | wrong direct | direct accuracy | needs_confirmation rate | candidate-hit rate",
    ])
    baseline_by_crop = evaluations["current"][1]
    for option in ("current", "R-a", "R-b"):
        for crop in ("Potato", "Tomato"):
            metrics = evaluations[option][1][crop]
            accuracy = "NA" if metrics["direct_accuracy"] is None else f"{metrics['direct_accuracy']:.6f}"
            hit_rate = "NA" if metrics["candidate_hit_rate"] is None else f"{metrics['candidate_hit_rate']:.6f}"
            lines.append(
                f"{option} | {crop} | {metrics['total']} | {metrics['direct_coverage']:.6f} | "
                f"{metrics['wrong_direct']} | {accuracy} | {metrics['needs_confirmation_rate']:.6f} | {hit_rate}"
            )
            if option != "current" and metrics != baseline_by_crop[crop]:
                raise AssertionError(f"Rice-only group changed {crop} metrics")

    lines.extend([
        "",
        "PER-CROP DETAILS",
        "option | crop | " + " | ".join([
            "total", "direct", "direct_coverage", "wrong_direct", "direct_accuracy",
            "needs_confirmation", "needs_confirmation_rate", "candidate_cases", "candidate_hits",
            "candidate_hit_rate",
        ]),
    ])
    for option in ("current", "R-a", "R-b"):
        for crop, metrics in evaluations[option][1].items():
            lines.append(f"{option} | {crop} | {metric_line(metrics)}")

    lines.extend([
        "",
        "SELECTION",
        f"R-a wrong_direct={rice_metrics['R-a']['wrong_direct']}; R-b wrong_direct={rice_metrics['R-b']['wrong_direct']}.",
        f"R-a group_size={len(CANDIDATE_GROUPS['R-a'][-1])}; R-b group_size={len(CANDIDATE_GROUPS['R-b'][-1])}.",
        f"both_options_needs_confirmation_above_40_percent={both_high_confirmation}",
        selection_reason,
        f"chosen={chosen} = {{{', '.join(CANDIDATE_GROUPS[chosen][-1])}}}",
        "The selected group is added to image_classifier.py with the comment: chosen on inner_val only.",
    ])
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
