"""Inner-validation-only M2b: nearest-type Poincare back-off.

The application and all existing experiment files remain untouched. This
script reads only the supplied pathogen map and calibrated inner_val
probabilities, and imports the existing PoincareEmbedder implementation.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hyperbolic_embeddings import PoincareEmbedder


OUTPUT_DIR = ROOT / "experiment_results_v4" / "hyperbolic_backoff"
MAP_PATH = OUTPUT_DIR / "pathogen_type_map.csv"
INNER_PROBS_PATH = ROOT / "experiment_results_v4" / "final_checks" / "inner_val_full_probs.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary_m2b.txt"
RESULTS_PATH = OUTPUT_DIR / "results_m2b.csv"

EXPECTED_CLASSES = (
    "Potato Early Blight",
    "Potato Healthy",
    "Potato Late Blight",
    "Rice Bacterial Leaf Blight",
    "Rice Brown Spot",
    "Rice Healthy",
    "Rice Leaf Blast",
    "Tomato Early Blight",
    "Tomato Healthy",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Tomato Mosaic Virus",
    "Tomato Septoria",
    "Tomato Spider Mites",
    "Tomato Target Spot",
    "Tomato Verticillium Wilt",
    "Tomato Yellow Leaf Curl Virus",
)
PATHOGEN_TYPES = ("fungal", "oomycete", "bacterial", "viral", "pest", "healthy")
CROP_THRESHOLDS = {"Potato": 0.70, "Tomato": 0.90, "Rice": 0.90}
CONFUSABLE_GROUPS = (
    frozenset(("Tomato Septoria", "Tomato Verticillium Wilt")),
    frozenset(("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria")),
    frozenset(("Tomato Spider Mites", "Tomato Target Spot")),
)
TAUS = (0.7, 0.8, 0.9)
POINCARE_SEED = 42
BOOTSTRAP_SEED = 2026
BOOTSTRAP_RESAMPLES = 1000


def _read_mapping() -> dict[str, dict[str, str]]:
    with MAP_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"class_name", "crop", "pathogen_type", "source_note"}
    if not rows or set(rows[0]) != required:
        raise RuntimeError(f"Unexpected pathogen-map columns: {list(rows[0]) if rows else []}")
    mapping = {row["class_name"].strip(): {key: row[key].strip() for key in required} for row in rows}
    if tuple(mapping) != EXPECTED_CLASSES:
        raise RuntimeError(f"Pathogen map does not match classifier classes: {list(mapping)}")
    if any(row["pathogen_type"] not in PATHOGEN_TYPES for row in mapping.values()):
        raise RuntimeError("Pathogen map contains an unsupported type")
    return mapping


def _read_cases() -> tuple[list[str], list[dict[str, Any]]]:
    with INNER_PROBS_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        probability_columns = [
            name for name in (reader.fieldnames or []) if re.fullmatch(r"p_\d{2}_.+", name)
        ]
        probability_columns.sort(key=lambda name: int(name.split("_", 2)[1]))
        class_names = [name.split("_", 2)[2].replace("_", " ") for name in probability_columns]
        if tuple(class_names) != EXPECTED_CLASSES:
            raise RuntimeError(f"Inner probability columns differ from classifier order: {class_names}")
        cases = []
        for row_index, row in enumerate(reader):
            probabilities = np.asarray([float(row[column]) for column in probability_columns], dtype=np.float64)
            true_label = row["class"].strip()
            if not np.isfinite(probabilities).all() or true_label not in EXPECTED_CLASSES:
                raise RuntimeError(f"Invalid inner_val row {row_index}")
            cases.append({"row_index": row_index, "true_label": true_label, "probabilities": probabilities})
    if not cases:
        raise RuntimeError("inner_val probability file is empty")
    return class_names, cases


def _node(crop: str, pathogen_type: str, disease: str | None = None) -> str:
    base = f"Crop:{crop}|Type:{pathogen_type}"
    return base if disease is None else f"{base}|Disease:{disease}"


def _fit_custom_tree(mapping: dict[str, dict[str, str]]) -> PoincareEmbedder:
    edges: list[tuple[str, str]] = []
    for crop in sorted({row["crop"] for row in mapping.values()}):
        crop_node = f"Crop:{crop}"
        edges.append(("ROOT", crop_node))
        crop_classes = [label for label, row in mapping.items() if row["crop"] == crop]
        for pathogen_type in sorted({mapping[label]["pathogen_type"] for label in crop_classes}):
            type_node = _node(crop, pathogen_type)
            edges.append((crop_node, type_node))
            for label in sorted(crop_classes):
                if mapping[label]["pathogen_type"] == pathogen_type:
                    edges.append((type_node, _node(crop, pathogen_type, label)))
    embedder = PoincareEmbedder(dim=5, seed=POINCARE_SEED)
    embedder.fit(edges, epochs=200, lr=0.01)
    return embedder


def _nearest_type_assignment(
    embedder: PoincareEmbedder,
    mapping: dict[str, dict[str, str]],
) -> dict[str, str]:
    assignments = {}
    for label, row in mapping.items():
        crop = row["crop"]
        types = sorted({other["pathogen_type"] for other in mapping.values() if other["crop"] == crop})
        disease_node = _node(crop, row["pathogen_type"], label)
        distances = [
            (embedder.distance(_node(crop, pathogen_type), disease_node), pathogen_type)
            for pathogen_type in types
        ]
        assignments[label] = min(distances, key=lambda item: (item[0], item[1]))[1]
    return assignments


def _base_decision(probabilities: np.ndarray, class_names: list[str], mapping: dict[str, dict[str, str]]) -> dict[str, Any]:
    top_index = int(np.argmax(probabilities))
    top_label = class_names[top_index]
    top_probability = float(probabilities[top_index])
    crop = mapping[top_label]["crop"]
    if any(top_label in group for group in CONFUSABLE_GROUPS):
        reason = "confusable_group"
    elif top_probability < CROP_THRESHOLDS[crop]:
        reason = "below_crop_threshold"
    else:
        return {
            "answered": True,
            "answer_level": "disease",
            "predicted_class": top_label,
            "predicted_type": mapping[top_label]["pathogen_type"],
            "predicted_crop": crop,
            "decision_score": top_probability,
            "top_class": top_label,
            "top_probability": top_probability,
            "unresolved_reason": "",
        }
    return {
        "answered": False,
        "answer_level": "abstain",
        "predicted_class": "",
        "predicted_type": "",
        "predicted_crop": crop,
        "decision_score": top_probability,
        "top_class": top_label,
        "top_probability": top_probability,
        "unresolved_reason": reason,
    }


def _type_masses(
    probabilities: np.ndarray,
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    crop: str,
    assignments: dict[str, str],
) -> dict[str, float]:
    masses = {pathogen_type: 0.0 for pathogen_type in PATHOGEN_TYPES}
    for index, label in enumerate(class_names):
        if mapping[label]["crop"] == crop:
            masses[assignments[label]] += float(probabilities[index])
    return masses


def _decide(
    base: dict[str, Any],
    probabilities: np.ndarray,
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    tau: float,
    assignments: dict[str, str],
) -> dict[str, Any]:
    if base["answered"]:
        return dict(base)
    masses = _type_masses(probabilities, class_names, mapping, base["predicted_crop"], assignments)
    predicted_type, type_mass = max(masses.items(), key=lambda item: (item[1], -PATHOGEN_TYPES.index(item[0])))
    result = dict(base)
    result["decision_score"] = type_mass
    if type_mass >= tau:
        result.update(
            {
                "answered": True,
                "answer_level": "type",
                "predicted_class": "",
                "predicted_type": predicted_type,
                "unresolved_reason": "",
            }
        )
    else:
        result["unresolved_reason"] = "type_mass_below_tau"
    return result


def _evaluate(
    cases: list[dict[str, Any]],
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    tau: float | None,
    assignments: dict[str, str],
) -> list[dict[str, Any]]:
    records = []
    for case in cases:
        base = _base_decision(case["probabilities"], class_names, mapping)
        decision = base if tau is None else _decide(
            base, case["probabilities"], class_names, mapping, tau, assignments
        )
        true_type = mapping[case["true_label"]]["pathogen_type"]
        if not decision["answered"]:
            wrong = False
        elif decision["answer_level"] == "disease":
            wrong = decision["predicted_class"] != case["true_label"]
        else:
            wrong = decision["predicted_type"] != true_type
        record = dict(decision)
        record.update({"true_type": true_type, "wrong": bool(wrong)})
        records.append(record)
    return records


def _metric(records: list[dict[str, Any]], cases: list[dict[str, Any]], crop: str | None = None) -> dict[str, Any]:
    indices = [
        index for index, case in enumerate(cases)
        if crop is None or mapping_for_metrics[case["true_label"]]["crop"] == crop
    ]
    answered = [index for index in indices if records[index]["answered"]]
    disease_wrong = sum(records[index]["wrong"] and records[index]["answer_level"] == "disease" for index in answered)
    type_wrong = sum(records[index]["wrong"] and records[index]["answer_level"] == "type" for index in answered)
    total = len(answered)
    denominator = len(indices)
    return {
        "coverage": total / denominator if denominator else 0.0,
        "answered": total,
        "disease_wrong": int(disease_wrong),
        "type_wrong": int(type_wrong),
        "total_wrong": int(disease_wrong + type_wrong),
        "exposure": (disease_wrong + type_wrong) / total if total else 0.0,
    }


def _bootstrap_difference(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> tuple[float, float, float]:
    first_answered = np.asarray([row["answered"] for row in first], dtype=bool)
    second_answered = np.asarray([row["answered"] for row in second], dtype=bool)
    first_wrong = np.asarray([row["wrong"] for row in first], dtype=np.float64)
    second_wrong = np.asarray([row["wrong"] for row in second], dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = []
    n = len(first)
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = rng.integers(0, n, size=n)
        first_mask = first_answered[sample]
        second_mask = second_answered[sample]
        if not first_mask.any() or not second_mask.any():
            continue
        first_exposure = float(first_wrong[sample][first_mask].sum()) / float(first_mask.sum())
        second_exposure = float(second_wrong[sample][second_mask].sum()) / float(second_mask.sum())
        differences.append((first_exposure - second_exposure) * 100.0)
    observed = (
        first_wrong[first_answered].sum() / first_answered.sum()
        - second_wrong[second_answered].sum() / second_answered.sum()
    ) * 100.0
    low, high = np.percentile(np.asarray(differences), [2.5, 97.5])
    return float(observed), float(low), float(high)


def _metric_text(metric: dict[str, Any]) -> str:
    return (
        f"{metric['coverage']:.10f} | {metric['answered']} | {metric['disease_wrong']} | "
        f"{metric['type_wrong']} | {metric['total_wrong']} | {metric['exposure'] * 100.0:.10f}%"
    )


def _write_results(rows: list[dict[str, Any]]) -> None:
    fields = [
        "method", "tau", "row_index", "true_class", "true_type", "top_class", "top_probability",
        "predicted_crop", "answer_level", "answered", "predicted_class", "predicted_type",
        "decision_score", "wrong", "unresolved_reason", "m2b_assignment_for_top_class",
        "m2b_assignment_correct_for_top_class",
    ]
    with RESULTS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global mapping_for_metrics
    mapping_for_metrics = _read_mapping()
    class_names, cases = _read_cases()
    embedder = _fit_custom_tree(mapping_for_metrics)
    assignments = _nearest_type_assignment(embedder, mapping_for_metrics)
    assignment_correct = sum(assignments[label] == mapping_for_metrics[label]["pathogen_type"] for label in class_names)
    assignment_accuracy = assignment_correct / len(class_names)

    m0 = _evaluate(cases, class_names, mapping_for_metrics, None, assignments)
    m1 = {tau: _evaluate(cases, class_names, mapping_for_metrics, tau, {
        label: mapping_for_metrics[label]["pathogen_type"] for label in class_names
    }) for tau in TAUS}
    m2b = {tau: _evaluate(cases, class_names, mapping_for_metrics, tau, assignments) for tau in TAUS}

    output_rows = []
    configurations = [("M0", "", m0), *[("M1", f"{tau:.1f}", m1[tau]) for tau in TAUS], *[("M2b", f"{tau:.1f}", m2b[tau]) for tau in TAUS]]
    for method, tau_text, records in configurations:
        for case, record in zip(cases, records):
            top_assignment = assignments[record["top_class"]]
            output_rows.append(
                {
                    "method": method,
                    "tau": tau_text,
                    "row_index": case["row_index"],
                    "true_class": case["true_label"],
                    "true_type": record["true_type"],
                    "top_class": record["top_class"],
                    "top_probability": f"{record['top_probability']:.12f}",
                    "predicted_crop": record["predicted_crop"],
                    "answer_level": record["answer_level"],
                    "answered": record["answered"],
                    "predicted_class": record["predicted_class"],
                    "predicted_type": record["predicted_type"],
                    "decision_score": f"{record['decision_score']:.12f}",
                    "wrong": record["wrong"],
                    "unresolved_reason": record["unresolved_reason"],
                    "m2b_assignment_for_top_class": top_assignment,
                    "m2b_assignment_correct_for_top_class": top_assignment == mapping_for_metrics[record["top_class"]]["pathogen_type"],
                }
            )
    _write_results(output_rows)

    lines = [
        "M2b hyperbolic nearest-type back-off experiment",
        "Input: experiment_results_v4/final_checks/inner_val_full_probs.csv and pathogen_type_map.csv only",
        "Validation split used: no",
        f"Inner_val cases: {len(cases)}",
        "Custom tree: ROOT > Crop > PathogenType > Disease/Class",
        f"PoincareEmbedder: dim=5, seed={POINCARE_SEED}, epochs=200, lr=0.01",
        f"Bootstrap: resamples={BOOTSTRAP_RESAMPLES}, seed={BOOTSTRAP_SEED}",
        "M0 thresholds: Potato=0.7, Tomato=0.9, Rice=0.9; frozen G1/G2/G3 confusable groups.",
        "",
        "M2b type assignment",
        "Assignment rule: nearest pathogen-type node within the same crop; no distance threshold.",
        f"Correct assignments: {assignment_correct}/{len(class_names)}",
        f"Assignment accuracy: {assignment_accuracy:.10f}",
        "class | supplied_type | nearest_type | correct | nearest_distance",
    ]
    for label in class_names:
        row = mapping_for_metrics[label]
        crop = row["crop"]
        disease_node = _node(crop, row["pathogen_type"], label)
        types = sorted({other["pathogen_type"] for other in mapping_for_metrics.values() if other["crop"] == crop})
        nearest = min(
            ((embedder.distance(_node(crop, pathogen_type), disease_node), pathogen_type) for pathogen_type in types),
            key=lambda item: (item[0], item[1]),
        )
        lines.append(f"{label} | {row['pathogen_type']} | {nearest[1]} | {nearest[1] == row['pathogen_type']} | {nearest[0]:.12f}")

    lines.extend(
        [
            "",
            "Same-tau raw comparison",
            "method | tau | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure",
        ]
    )
    for tau in TAUS:
        for method, records in (("M0", m0), ("M1", m1[tau]), ("M2b", m2b[tau])):
            lines.append(f"{method} | {tau:.1f} | {_metric_text(_metric(records, cases))}")

    lines.extend(
        [
            "",
            "Per-crop raw metrics",
            "method | tau | crop | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure",
        ]
    )
    for tau in TAUS:
        for method, records in (("M0", m0), ("M1", m1[tau]), ("M2b", m2b[tau])):
            for crop in ("Potato", "Tomato", "Rice"):
                lines.append(f"{method} | {tau:.1f} | {crop} | {_metric_text(_metric(records, cases, crop))}")

    lines.extend(
        [
            "",
            "M1 versus M2b bootstrap comparison at the same tau",
            "Positive difference means M2b has lower wrong-advice exposure.",
            "tau | M1_minus_M2b_observed_pp | CI95_pp",
        ]
    )
    bootstrap_rows = []
    for tau in TAUS:
        result = _bootstrap_difference(m1[tau], m2b[tau])
        bootstrap_rows.append(result)
        lines.append(f"{tau:.1f} | {result[0]:.10f} | [{result[1]:.10f}, {result[2]:.10f}]")

    equal_to_flat = all(
        all(
            _metric(m1[tau], cases)[key] == _metric(m2b[tau], cases)[key]
            for key in ("answered", "disease_wrong", "type_wrong", "total_wrong", "exposure")
        )
        for tau in TAUS
    )
    hyperbolic_benefit = any(result[1] > 0.0 for result in bootstrap_rows)
    verdict = "equivalent to flat" if equal_to_flat else ("M2b shows a hyperbolic benefit" if hyperbolic_benefit else "no hyperbolic benefit")
    lines.extend(["", "Verdict", verdict])

    summary = "\n".join(lines) + "\n"
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
