"""Inner-validation-only flat versus hyperbolic pathogen-type back-off.

This file is deliberately self-contained and does not call the application,
load the classifier, read the validation split, or modify any existing data.
It consumes only the supplied pathogen map and the calibrated inner_val
probability table, plus the existing PoincareEmbedder implementation.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hyperbolic_embeddings import PoincareEmbedder


OUTPUT_DIR = ROOT / "experiment_results_v4" / "hyperbolic_backoff"
MAP_PATH = OUTPUT_DIR / "pathogen_type_map.csv"
INNER_PROBS_PATH = ROOT / "experiment_results_v4" / "final_checks" / "inner_val_full_probs.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.txt"
RESULTS_PATH = OUTPUT_DIR / "results.csv"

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


def _normalise(value: str) -> str:
    return re.sub(r"[_\s]+", " ", str(value).strip().casefold())


def _read_mapping() -> dict[str, dict[str, str]]:
    with MAP_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"class_name", "crop", "pathogen_type", "source_note"}
    if not rows or set(rows[0]) != required:
        raise RuntimeError(f"Unexpected mapping columns: {list(rows[0]) if rows else []}")
    mapping: dict[str, dict[str, str]] = {}
    for row in rows:
        class_name = row["class_name"].strip()
        if class_name in mapping:
            raise RuntimeError(f"Duplicate pathogen mapping: {class_name}")
        if row["pathogen_type"].strip() not in PATHOGEN_TYPES:
            raise RuntimeError(f"Unsupported pathogen type for {class_name}: {row['pathogen_type']!r}")
        mapping[class_name] = {key: row[key].strip() for key in required}
    if tuple(mapping) != EXPECTED_CLASSES:
        raise RuntimeError(
            "Pathogen map class order or names differ from the frozen classifier order: "
            f"{list(mapping)}"
        )
    expected_note = "standard plant-pathology classification, supplied by user, not from KB"
    if any(row["source_note"] != expected_note for row in mapping.values()):
        raise RuntimeError("A pathogen map source_note differs from the supplied exact text")
    return mapping


def _read_inner_cases() -> tuple[list[str], list[dict[str, Any]]]:
    with INNER_PROBS_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        probability_columns = [
            name for name in fieldnames if re.fullmatch(r"p_\d{2}_.+", name)
        ]
        probability_columns.sort(key=lambda name: int(name.split("_", 2)[1]))
        class_names = [name.split("_", 2)[2].replace("_", " ") for name in probability_columns]
        if tuple(class_names) != EXPECTED_CLASSES:
            raise RuntimeError(
                "Inner probability columns differ from the frozen 17-class order: "
                f"{class_names}"
            )
        cases = []
        for row_index, row in enumerate(reader):
            probabilities = np.asarray(
                [float(row[column]) for column in probability_columns], dtype=np.float64
            )
            if not np.isfinite(probabilities).all():
                raise RuntimeError(f"Non-finite calibrated probability at row {row_index}")
            true_label = row["class"].strip()
            if true_label not in EXPECTED_CLASSES:
                raise RuntimeError(f"Unknown true class at row {row_index}: {true_label}")
            cases.append({"row_index": row_index, "true_label": true_label, "probabilities": probabilities})
    if not cases:
        raise RuntimeError("The inner validation probability file is empty")
    return class_names, cases


def _class_info(mapping: dict[str, dict[str, str]], label: str) -> tuple[str, str]:
    row = mapping[label]
    return row["crop"], row["pathogen_type"]


def _base_decision(
    probabilities: np.ndarray,
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
) -> dict[str, Any]:
    top_index = int(np.argmax(probabilities))
    top_label = class_names[top_index]
    top_probability = float(probabilities[top_index])
    crop, pathogen_type = _class_info(mapping, top_label)
    unresolved_reason = ""
    if any(top_label in group for group in CONFUSABLE_GROUPS):
        unresolved_reason = "confusable_group"
    elif top_probability < CROP_THRESHOLDS[crop]:
        unresolved_reason = "below_crop_threshold"
    else:
        return {
            "answered": True,
            "answer_level": "disease",
            "predicted_label": top_label,
            "predicted_type": pathogen_type,
            "predicted_crop": crop,
            "decision_score": top_probability,
            "top_label": top_label,
            "top_probability": top_probability,
            "unresolved_reason": "",
        }
    return {
        "answered": False,
        "answer_level": "abstain",
        "predicted_label": "",
        "predicted_type": "",
        "predicted_crop": crop,
        "decision_score": top_probability,
        "top_label": top_label,
        "top_probability": top_probability,
        "unresolved_reason": unresolved_reason,
    }


def _type_masses(
    probabilities: np.ndarray,
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    crop: str,
    assignment: dict[str, str] | None = None,
) -> dict[str, float]:
    masses = {pathogen_type: 0.0 for pathogen_type in PATHOGEN_TYPES}
    for index, label in enumerate(class_names):
        if mapping[label]["crop"] != crop:
            continue
        pathogen_type = assignment.get(label) if assignment is not None else mapping[label]["pathogen_type"]
        if pathogen_type in masses:
            masses[pathogen_type] += float(probabilities[index])
    return masses


def _backoff_decision(
    base: dict[str, Any],
    probabilities: np.ndarray,
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    tau: float,
    assignment: dict[str, str] | None = None,
) -> dict[str, Any]:
    if base["answered"]:
        return dict(base)
    masses = _type_masses(probabilities, class_names, mapping, base["predicted_crop"], assignment)
    predicted_type, type_mass = max(masses.items(), key=lambda item: (item[1], -PATHOGEN_TYPES.index(item[0])))
    if type_mass >= tau:
        result = dict(base)
        result.update(
            {
                "answered": True,
                "answer_level": "type",
                "predicted_label": "",
                "predicted_type": predicted_type,
                "decision_score": type_mass,
                "unresolved_reason": "",
            }
        )
        return result
    result = dict(base)
    result["decision_score"] = type_mass
    result["unresolved_reason"] = "type_mass_below_tau"
    return result


def _node_names(crop: str, pathogen_type: str, disease: str | None = None) -> str:
    base = f"Crop:{crop}|Type:{pathogen_type}"
    return base if disease is None else f"{base}|Disease:{disease}"


def _fit_embedder(mapping: dict[str, dict[str, str]]) -> PoincareEmbedder:
    edges: list[tuple[str, str]] = []
    crops = sorted({row["crop"] for row in mapping.values()})
    for crop in crops:
        crop_node = f"Crop:{crop}"
        edges.append(("ROOT", crop_node))
        crop_rows = [label for label, row in mapping.items() if row["crop"] == crop]
        types = sorted({mapping[label]["pathogen_type"] for label in crop_rows})
        for pathogen_type in types:
            type_node = _node_names(crop, pathogen_type)
            edges.append((crop_node, type_node))
            for label in sorted(crop_rows):
                if mapping[label]["pathogen_type"] == pathogen_type:
                    edges.append((type_node, _node_names(crop, pathogen_type, mapping[label]["class_name"])))
    embedder = PoincareEmbedder(dim=5, seed=POINCARE_SEED)
    embedder.fit(edges, epochs=200, lr=0.01)
    return embedder


def _distance_assignments(
    embedder: PoincareEmbedder,
    mapping: dict[str, dict[str, str]],
    threshold: float,
) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for label, row in mapping.items():
        crop = row["crop"]
        types = sorted({other["pathogen_type"] for other in mapping.values() if other["crop"] == crop})
        eligible = []
        disease_node = _node_names(crop, row["pathogen_type"], label)
        for pathogen_type in types:
            type_node = _node_names(crop, pathogen_type)
            distance = embedder.distance(type_node, disease_node)
            if distance <= threshold:
                eligible.append((distance, pathogen_type))
        if eligible:
            assignments[label] = min(eligible, key=lambda item: (item[0], item[1]))[1]
    return assignments


def _weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    order = np.argsort(np.asarray(values, dtype=np.float64))
    sorted_values = np.asarray(values, dtype=np.float64)[order]
    sorted_weights = np.asarray(weights, dtype=np.float64)[order]
    cumulative = np.cumsum(sorted_weights)
    target = quantile * float(cumulative[-1])
    return float(sorted_values[int(np.searchsorted(cumulative, target, side="left"))])


def _choose_distance_thresholds(
    embedder: PoincareEmbedder,
    mapping: dict[str, dict[str, str]],
    class_names: list[str],
    cases: list[dict[str, Any]],
) -> list[tuple[str, float]]:
    # The two settings are selected only from inner_val probability mass:
    # weighted median and weighted 90th percentile of distances to each class's
    # supplied type node. No validation data or additional threshold settings are used.
    class_weights = defaultdict(float)
    for case in cases:
        top_index = int(np.argmax(case["probabilities"]))
        predicted_crop = mapping[class_names[top_index]]["crop"]
        for index, label in enumerate(class_names):
            if mapping[label]["crop"] == predicted_crop:
                class_weights[label] += float(case["probabilities"][index])
    distances: list[float] = []
    weights: list[float] = []
    for label in class_names:
        row = mapping[label]
        distances.append(
            embedder.distance(
                _node_names(row["crop"], row["pathogen_type"]),
                _node_names(row["crop"], row["pathogen_type"], label),
            )
        )
        weights.append(class_weights[label])
    thresholds = [
        ("T50_inner_weighted", _weighted_quantile(distances, weights, 0.50)),
        ("T90_inner_weighted", _weighted_quantile(distances, weights, 0.90)),
    ]
    unique: list[tuple[str, float]] = []
    for name, threshold in thresholds:
        if not any(np.isclose(threshold, previous, rtol=0.0, atol=1e-12) for _, previous in unique):
            unique.append((name, threshold))
    return unique


def _annotate(
    decision: dict[str, Any],
    true_label: str,
    mapping: dict[str, dict[str, str]],
) -> dict[str, Any]:
    result = dict(decision)
    true_type = mapping[true_label]["pathogen_type"]
    if not result["answered"]:
        result["wrong"] = False
    elif result["answer_level"] == "disease":
        result["wrong"] = result["predicted_label"] != true_label
    else:
        result["wrong"] = result["predicted_type"] != true_type
    result["true_type"] = true_type
    return result


def _evaluate(
    cases: list[dict[str, Any]],
    class_names: list[str],
    mapping: dict[str, dict[str, str]],
    method: str,
    tau: float | None = None,
    assignment: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    records = []
    for case in cases:
        base = _base_decision(case["probabilities"], class_names, mapping)
        decision = base if method == "M0" else _backoff_decision(
            base, case["probabilities"], class_names, mapping, float(tau), assignment
        )
        records.append(_annotate(decision, case["true_label"], mapping))
    return records


def _metric(
    records: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    selected: np.ndarray | None = None,
    crop: str | None = None,
) -> dict[str, Any]:
    indices = [
        index
        for index, (record, case) in enumerate(zip(records, cases))
        if (selected is None or bool(selected[index]))
        and (crop is None or mapping_for_metrics[case["true_label"]]["crop"] == crop)
    ]
    denominator = sum(
        1
        for case in cases
        if crop is None or mapping_for_metrics[case["true_label"]]["crop"] == crop
    )
    answered = [index for index in indices if records[index]["answered"]]
    disease_wrong = sum(records[index]["wrong"] and records[index]["answer_level"] == "disease" for index in answered)
    type_wrong = sum(records[index]["wrong"] and records[index]["answer_level"] == "type" for index in answered)
    wrong = disease_wrong + type_wrong
    return {
        "denominator": denominator,
        "answered": len(answered),
        "coverage": len(answered) / denominator if denominator else 0.0,
        "disease_wrong": int(disease_wrong),
        "type_wrong": int(type_wrong),
        "wrong": int(wrong),
        "exposure": wrong / len(answered) if answered else 0.0,
    }


def _select_at_common_coverage(records: list[dict[str, Any]], target_count: int) -> np.ndarray:
    selected = np.zeros(len(records), dtype=bool)
    eligible = [index for index, record in enumerate(records) if record["answered"]]
    eligible.sort(key=lambda index: (-float(records[index]["decision_score"]), index))
    for index in eligible[:target_count]:
        selected[index] = True
    return selected


def _bootstrap_difference(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    first_selected: np.ndarray,
    second_selected: np.ndarray,
) -> tuple[float, float, float]:
    first_wrong = np.asarray([bool(row["wrong"]) for row in first], dtype=np.float64)
    second_wrong = np.asarray([bool(row["wrong"]) for row in second], dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = []
    n = len(first)
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = rng.integers(0, n, size=n)
        first_mask = first_selected[sample]
        second_mask = second_selected[sample]
        first_denominator = float(first_mask.sum())
        second_denominator = float(second_mask.sum())
        if not first_denominator or not second_denominator:
            continue
        first_exposure = float(first_wrong[sample][first_mask].sum()) / first_denominator
        second_exposure = float(second_wrong[sample][second_mask].sum()) / second_denominator
        differences.append((first_exposure - second_exposure) * 100.0)
    if not differences:
        raise RuntimeError("Bootstrap produced no valid resamples")
    observed = (
        first_wrong[first_selected].sum() / first_selected.sum()
        - second_wrong[second_selected].sum() / second_selected.sum()
    ) * 100.0
    low, high = np.percentile(np.asarray(differences), [2.5, 97.5])
    return float(observed), float(low), float(high)


def _format_metric(metric: dict[str, Any]) -> str:
    return (
        f"{metric['coverage']:.10f} | {metric['answered']} | "
        f"{metric['disease_wrong']} | {metric['type_wrong']} | "
        f"{metric['wrong']} | {metric['exposure'] * 100.0:.10f}%"
    )


def _write_results(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    fieldnames = [
        "method",
        "setting",
        "tau",
        "distance_threshold",
        "row_index",
        "true_class",
        "true_type",
        "top_class",
        "top_probability",
        "predicted_crop",
        "answer_level",
        "answered",
        "predicted_class",
        "predicted_type",
        "decision_score",
        "wrong",
        "unresolved_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global mapping_for_metrics
    mapping_for_metrics = _read_mapping()
    class_names, cases = _read_inner_cases()
    embedder = _fit_embedder(mapping_for_metrics)
    thresholds = _choose_distance_thresholds(embedder, mapping_for_metrics, class_names, cases)
    if not thresholds or len(thresholds) > 2:
        raise RuntimeError(f"Invalid number of M2 distance settings: {thresholds}")

    m0_records = _evaluate(cases, class_names, mapping_for_metrics, "M0")
    m1_records = {tau: _evaluate(cases, class_names, mapping_for_metrics, "M1", tau=tau) for tau in TAUS}
    m2_assignments = {
        name: _distance_assignments(embedder, mapping_for_metrics, threshold)
        for name, threshold in thresholds
    }
    m2_records = {
        (name, tau): _evaluate(
            cases,
            class_names,
            mapping_for_metrics,
            "M2",
            tau=tau,
            assignment=m2_assignments[name],
        )
        for name, _ in thresholds
        for tau in TAUS
    }

    output_rows = []
    configurations = [("M0", "frozen", None, None, m0_records)]
    configurations.extend(("M1", "flat", tau, None, m1_records[tau]) for tau in TAUS)
    for name, threshold in thresholds:
        configurations.extend(
            ("M2", name, tau, threshold, m2_records[(name, tau)]) for tau in TAUS
        )
    for method, setting, tau, threshold, records in configurations:
        for case, record in zip(cases, records):
            output_rows.append(
                {
                    "method": method,
                    "setting": setting,
                    "tau": "" if tau is None else f"{tau:.10f}",
                    "distance_threshold": "" if threshold is None else f"{threshold:.12f}",
                    "row_index": case["row_index"],
                    "true_class": case["true_label"],
                    "true_type": record["true_type"],
                    "top_class": record["top_label"],
                    "top_probability": f"{record['top_probability']:.12f}",
                    "predicted_crop": record["predicted_crop"],
                    "answer_level": record["answer_level"],
                    "answered": record["answered"],
                    "predicted_class": record["predicted_label"],
                    "predicted_type": record["predicted_type"],
                    "decision_score": f"{record['decision_score']:.12f}",
                    "wrong": record["wrong"],
                    "unresolved_reason": record["unresolved_reason"],
                }
            )
    _write_results(output_rows, RESULTS_PATH)

    lines = [
        "Hyperbolic versus flat pathogen-type back-off experiment",
        "Input: experiment_results_v4/final_checks/inner_val_full_probs.csv only",
        "Validation split used: no",
        f"Inner_val cases: {len(cases)}",
        f"PoincareEmbedder: dim=5, seed={POINCARE_SEED}, epochs=200, lr=0.01",
        f"Bootstrap: resamples={BOOTSTRAP_RESAMPLES}, seed={BOOTSTRAP_SEED}",
        "M0 thresholds: Potato=0.7, Tomato=0.9, Rice=0.9; confusable groups are the frozen G1/G2/G3 groups.",
        "M2 threshold selection: exactly the inner_val-weighted median and weighted 90th percentile of distances from each class to its supplied type node; no other distance settings were evaluated.",
        "",
        "Raw policy metrics",
        "method | setting | tau | distance_threshold | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure",
    ]
    raw_metric_rows = []
    for method, setting, tau, threshold, records in configurations:
        metric = _metric(records, cases)
        row = (
            f"{method} | {setting} | {'' if tau is None else f'{tau:.1f}'} | "
            f"{'' if threshold is None else f'{threshold:.12f}'} | {_format_metric(metric)}"
        )
        lines.append(row)
        raw_metric_rows.append((method, setting, tau, threshold, records, metric))

    lines.extend(["", "Raw per-crop metrics", "method | setting | tau | crop | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure"])
    for method, setting, tau, threshold, records in configurations:
        for crop in ("Potato", "Tomato", "Rice"):
            metric = _metric(records, cases, crop=crop)
            lines.append(
                f"{method} | {setting} | {'' if tau is None else f'{tau:.1f}'} | {crop} | {_format_metric(metric)}"
            )

    lines.extend(
        [
            "",
            "Matched-coverage comparison",
            "Each row below uses the same target answered count for M0, M1, and M2. Within each method, answered cases are retained by descending decision score until that common count.",
            "tau | M2_setting | M2_distance_threshold | target_coverage | method | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure",
        ]
    )
    matched_comparisons = []
    for tau in TAUS:
        for name, threshold in thresholds:
            records_by_method = {
                "M0": m0_records,
                "M1": m1_records[tau],
                "M2": m2_records[(name, tau)],
            }
            target_count = min(sum(row["answered"] for row in records) for records in records_by_method.values())
            selections = {
                method: _select_at_common_coverage(records, target_count)
                for method, records in records_by_method.items()
            }
            for method in ("M0", "M1", "M2"):
                metric = _metric(records_by_method[method], cases, selected=selections[method])
                lines.append(
                    f"{tau:.1f} | {name} | {threshold:.12f} | {target_count / len(cases):.10f} | "
                    f"{method} | {_format_metric(metric)}"
                )
            m0_m1 = _bootstrap_difference(
                records_by_method["M0"], records_by_method["M1"], selections["M0"], selections["M1"]
            )
            m1_m2 = _bootstrap_difference(
                records_by_method["M1"], records_by_method["M2"], selections["M1"], selections["M2"]
            )
            matched_comparisons.append(
                {
                    "tau": tau,
                    "setting": name,
                    "threshold": threshold,
                    "target_count": target_count,
                    "m0_m1": m0_m1,
                    "m1_m2": m1_m2,
                }
            )

    lines.extend(
        [
            "",
            "Matched per-crop metrics",
            "tau | M2_setting | method | crop | coverage | answered | disease_wrong | type_wrong | total_wrong | wrong_exposure",
        ]
    )
    for comparison in matched_comparisons:
        tau = comparison["tau"]
        name = comparison["setting"]
        threshold = comparison["threshold"]
        target_count = comparison["target_count"]
        records_by_method = {"M0": m0_records, "M1": m1_records[tau], "M2": m2_records[(name, tau)]}
        selections = {
            method: _select_at_common_coverage(records, target_count)
            for method, records in records_by_method.items()
        }
        for method in ("M0", "M1", "M2"):
            for crop in ("Potato", "Tomato", "Rice"):
                metric = _metric(records_by_method[method], cases, selected=selections[method], crop=crop)
                lines.append(f"{tau:.1f} | {name} | {method} | {crop} | {_format_metric(metric)}")

    lines.extend(
        [
            "",
            "Bootstrap comparisons at matched coverage (positive difference means the second method has lower wrong-advice exposure)",
            "tau | M2_setting | M0_minus_M1_observed_pp | M0_minus_M1_CI95_pp | M1_minus_M2_observed_pp | M1_minus_M2_CI95_pp",
        ]
    )
    for comparison in matched_comparisons:
        m0_m1 = comparison["m0_m1"]
        m1_m2 = comparison["m1_m2"]
        lines.append(
            f"{comparison['tau']:.1f} | {comparison['setting']} | {m0_m1[0]:.10f} | "
            f"[{m0_m1[1]:.10f}, {m0_m1[2]:.10f}] | {m1_m2[0]:.10f} | "
            f"[{m1_m2[1]:.10f}, {m1_m2[2]:.10f}]"
        )

    m1_beats_m0 = any(item["m0_m1"][1] > 0.0 for item in matched_comparisons)
    m2_beats_m1 = any(item["m1_m2"][1] > 0.0 for item in matched_comparisons)
    lines.extend(
        [
            "",
            "Notes",
            "Type-level answers contain no disease name in the experiment definition.",
            "Potato has only 2 diseases + healthy, so type back-off is nearly trivial there.",
            "",
            "Verdict",
            "no back-off benefit" if not m1_beats_m0 else "M1 shows a back-off benefit beyond the reported matched-coverage bootstrap interval.",
            "no hyperbolic benefit" if not m2_beats_m1 else "M2 shows a hyperbolic benefit beyond the reported matched-coverage bootstrap interval.",
        ]
    )
    summary = "\n".join(lines) + "\n"
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
