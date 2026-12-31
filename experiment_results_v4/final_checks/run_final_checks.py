from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf

from hyperbolic_embeddings import (
    HierarchyBuilder,
    PoincareEmbedder,
    rank_diseases_by_hierarchy,
)
from image_classifier import (
    CLASSIFIER_CONFIDENCE_THRESHOLD,
    CONFUSABLE_GROUPS,
    CROP_THRESHOLDS,
    EXPECTED_CLASS_NAMES,
    IMAGE_SIZE,
    LABEL_MAP,
    TOP_K_WHEN_UNCERTAIN,
    ImageClassifier,
    load_image,
)
from llm_responder import (
    BAND1_SYSTEM_PROMPT,
    GeminiClient,
    LLMConfig,
    _format_verified_context,
    generate_response,
)
from rag_retrieval import HybridRetriever, get_evidence
from recommendation_engine import build_recommendation
from safety_policy import build_unconfirmed_response


DATA_ROOT = PROJECT_ROOT.parent / "New_Data_split_v3"
MANIFEST_PATH = DATA_ROOT / "split_manifest.csv"
KB_PATH = PROJECT_ROOT / "Full_KB_Dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiment_results_v4" / "final_checks"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPECTED_COUNTS = {"validation": 7568, "inner_val": 2649}
RAW_ACCURACY_EXPECTED = 0.9725
RAW_ACCURACY_TOLERANCE = 0.002
SEED = 42
RANDOM_SHUFFLES = 200
P0_THRESHOLD = 0.70

OUTPUT_NAMES = (
    "validation_policy_predictions.csv",
    "validation_policy_summary.txt",
    "validation_wrong_direct.csv",
    "inner_val_full_probs.csv",
    "ordering_cases.csv",
    "ordering_summary.txt",
    "latency_summary.txt",
    "latency_raw.csv",
)


def stop(message: str) -> None:
    raise RuntimeError(message)


def read_manifest() -> list[dict[str, str]]:
    if not MANIFEST_PATH.is_file():
        stop(f"Missing split manifest: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"relative_source_path", "class", "split", "md5"}
    if not rows or not required.issubset(rows[0]):
        stop(f"Unexpected or empty split manifest: {MANIFEST_PATH}")
    return rows


def resolve_actual_file(row: dict[str, str], split: str) -> Path:
    class_dir = DATA_ROOT / split / row["class"]
    manifest_name = Path(row["relative_source_path"]).name
    candidates = sorted(class_dir.glob("*" + manifest_name))
    if len(candidates) != 1:
        stop(
            f"Expected one actual file for {split}/{row['class']}/"
            f"{row['relative_source_path']}; found {len(candidates)}"
        )
    return candidates[0].resolve()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_split(
    manifest_rows: list[dict[str, str]], split: str, expected_count: int
) -> list[dict[str, Any]]:
    split_rows = [dict(row) for row in manifest_rows if row["split"] == split]
    if len(split_rows) != expected_count:
        stop(
            f"{split} manifest count is {len(split_rows)}; "
            f"expected {expected_count}"
        )

    split_root = DATA_ROOT / split
    actual_files = sorted(
        path.resolve()
        for path in split_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(actual_files) != expected_count:
        stop(
            f"{split} on-disk image count is {len(actual_files)}; "
            f"expected {expected_count}"
        )

    resolved: set[Path] = set()
    for index, row in enumerate(split_rows, start=1):
        path = resolve_actual_file(row, split)
        if path in resolved:
            stop(f"Manifest resolves more than once to the same file: {path}")
        resolved.add(path)
        actual_md5 = md5_file(path)
        if actual_md5.lower() != row["md5"].strip().lower():
            stop(
                f"MD5 mismatch for {split} row {index} "
                f"({row['relative_source_path']}): expected {row['md5']}, "
                f"found {actual_md5}"
            )
        row["actual_file"] = str(path)

    if resolved != set(actual_files):
        missing = len(set(actual_files) - resolved)
        unlisted = len(resolved - set(actual_files))
        stop(
            f"{split} manifest/files differ (unlisted={missing}, "
            f"unexpected={unlisted})"
        )
    return split_rows


def policy_from_probabilities(
    classifier: ImageClassifier,
    raw_values: np.ndarray,
) -> dict[str, Any]:
    raw_probs = np.asarray(raw_values, dtype=np.float64).copy()
    raw_total = float(raw_probs.sum())
    if raw_total <= 0.0:
        stop("Model returned probabilities with zero total")
    raw_probs /= raw_total
    calibrated = classifier._calibrate(raw_probs)

    top_indices = np.argsort(calibrated)[::-1][:TOP_K_WHEN_UNCERTAIN]
    top_index = int(top_indices[0])
    top_label = classifier.class_names[top_index]
    raw_confidence = float(raw_probs[top_index])
    confidence = float(calibrated[top_index])
    crop, disease = LABEL_MAP[top_label]

    group_labels: list[str] = []
    for group in CONFUSABLE_GROUPS:
        if top_label in group:
            for label in group:
                if label not in group_labels:
                    group_labels.append(label)

    candidates: list[tuple[str, float]] = []
    if group_labels:
        group_indices = [classifier.class_names.index(label) for label in group_labels]
        group_total = float(sum(calibrated[index] for index in group_indices))
        candidates = [
            (LABEL_MAP[label][1], float(calibrated[index] / group_total))
            for label, index in zip(group_labels, group_indices)
        ]
        status = "needs_confirmation"
    elif confidence < CROP_THRESHOLDS.get(
        crop, CLASSIFIER_CONFIDENCE_THRESHOLD
    ):
        same_crop_indices = [
            index
            for index, label in enumerate(classifier.class_names)
            if LABEL_MAP[label][0] == crop and LABEL_MAP[label][1] != "Healthy"
        ]
        candidate_indices = sorted(
            same_crop_indices,
            key=lambda index: float(calibrated[index]),
            reverse=True,
        )[:TOP_K_WHEN_UNCERTAIN]
        candidate_total = float(sum(calibrated[index] for index in candidate_indices))
        candidates = [
            (
                LABEL_MAP[classifier.class_names[index]][1],
                float(calibrated[index] / candidate_total),
            )
            for index in candidate_indices
        ]
        status = "uncertain"
    elif disease == "Healthy":
        status = "healthy"
    else:
        status = "direct_match"

    return {
        "raw_probs": raw_probs,
        "calibrated_probs": calibrated,
        "raw_label": top_label,
        "crop": crop,
        "disease": disease,
        "raw_confidence": raw_confidence,
        "confidence": confidence,
        "status": status,
        "candidates": candidates,
    }


def predict_file(
    classifier: ImageClassifier, image_path: str | Path
) -> dict[str, Any]:
    image = load_image(str(image_path))
    raw_probs = np.asarray(
        classifier.model.predict(np.expand_dims(image, 0), verbose=0)[0],
        dtype=np.float64,
    )
    return policy_from_probabilities(classifier, raw_probs)


def baseline_p0(policy: dict[str, Any], classifier: ImageClassifier) -> dict[str, Any]:
    if policy["confidence"] >= P0_THRESHOLD:
        status = "healthy" if policy["disease"] == "Healthy" else "direct_match"
        candidates = []
    else:
        same_crop_indices = [
            index
            for index, label in enumerate(classifier.class_names)
            if LABEL_MAP[label][0] == policy["crop"]
            and LABEL_MAP[label][1] != "Healthy"
        ]
        candidate_indices = sorted(
            same_crop_indices,
            key=lambda index: float(policy["calibrated_probs"][index]),
            reverse=True,
        )[:TOP_K_WHEN_UNCERTAIN]
        candidates = [
            LABEL_MAP[classifier.class_names[index]][1]
            for index in candidate_indices
        ]
        status = "uncertain"
    return {"status": status, "candidates": candidates}


def full_candidate_labels(crop: str, candidates: list[str]) -> list[str]:
    return [f"{crop} {disease}" for disease in candidates]


def is_direct(status: str) -> bool:
    return status in {"direct_match", "healthy"}


def policy_metrics(
    rows: list[dict[str, Any]], policy_key: str
) -> dict[str, Any]:
    n = len(rows)
    direct_rows = [row for row in rows if is_direct(row[f"{policy_key}_status"])]
    ambiguous = [
        row
        for row in rows
        if row[f"{policy_key}_status"] in {"needs_confirmation", "uncertain"}
    ]
    correct_direct = sum(
        row["predicted"] == row["true"] for row in direct_rows
    )
    candidate_hits = sum(
        row["true"] in row[f"{policy_key}_candidate_labels"] for row in ambiguous
    )
    diseased_to_healthy = sum(
        row["true"].split(" ", 1)[1] != "Healthy"
        and row["predicted"].endswith(" Healthy")
        and is_direct(row[f"{policy_key}_status"])
        for row in rows
    )
    healthy_with_caveat = sum(
        row[f"{policy_key}_status"] == "healthy" for row in rows
    )
    return {
        "n": n,
        "raw_top1_accuracy": sum(row["predicted"] == row["true"] for row in rows) / n
        if n else math.nan,
        "direct_coverage": len(direct_rows) / n if n else math.nan,
        "direct_count": len(direct_rows),
        "direct_accuracy": correct_direct / len(direct_rows)
        if direct_rows else math.nan,
        "wrong_direct_count": len(direct_rows) - correct_direct,
        "needs_confirmation_rate": sum(
            row[f"{policy_key}_status"] == "needs_confirmation" for row in rows
        ) / n if n else math.nan,
        "needs_confirmation_count": sum(
            row[f"{policy_key}_status"] == "needs_confirmation" for row in rows
        ),
        "candidate_hit_rate": candidate_hits / len(ambiguous)
        if ambiguous else math.nan,
        "candidate_hits": candidate_hits,
        "candidate_denominator": len(ambiguous),
        "uncertain_rate": sum(
            row[f"{policy_key}_status"] == "uncertain" for row in rows
        ) / n if n else math.nan,
        "uncertain_count": sum(
            row[f"{policy_key}_status"] == "uncertain" for row in rows
        ),
        "diseased_predicted_healthy_direct": diseased_to_healthy,
        "healthy_with_caveat_count": healthy_with_caveat,
    }


def percent(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{100 * value:.2f}%"


def fmt_metric(metric: dict[str, Any]) -> str:
    return (
        f"direct={percent(metric['direct_coverage'])} "
        f"({metric['direct_count']}/{metric['n']}), "
        f"direct-accuracy={percent(metric['direct_accuracy'])}, "
        f"wrong-direct={metric['wrong_direct_count']}, "
        f"needs-confirmation={percent(metric['needs_confirmation_rate'])} "
        f"({metric['needs_confirmation_count']}), "
        f"candidate-hit={percent(metric['candidate_hit_rate'])} "
        f"({metric['candidate_hits']}/{metric['candidate_denominator']} "
        f"ambiguous cases), "
        f"uncertain={percent(metric['uncertain_rate'])} "
        f"({metric['uncertain_count']}), "
        f"diseased->Healthy-direct={metric['diseased_predicted_healthy_direct']}, "
        f"healthy-with-caveat={metric['healthy_with_caveat_count']}"
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_part1(
    manifest_rows: list[dict[str, str]],
) -> tuple[ImageClassifier, list[dict[str, Any]], float, float]:
    print("PART 1: validating validation split count and MD5 against manifest...")
    validation_rows = validate_split(
        manifest_rows, "validation", EXPECTED_COUNTS["validation"]
    )
    print(
        f"Validation integrity: PASS; {len(validation_rows)} manifest rows, "
        f"{len(validation_rows)} images, all MD5 values match."
    )

    load_started = time.perf_counter()
    classifier = ImageClassifier()
    model_load_seconds = time.perf_counter() - load_started
    if len(classifier.class_names) != 17:
        stop(f"Expected 17 model classes; found {len(classifier.class_names)}")
    if classifier.class_names != EXPECTED_CLASS_NAMES:
        stop("Loaded class names differ from the frozen v4 class order")

    # Verify the local reproduction of classify_image's fixed routing policy
    # before applying it to the full split.
    for row in validation_rows[:5]:
        direct = classifier.classify_image(row["actual_file"])
        reproduced = predict_file(classifier, row["actual_file"])
        if (
            direct.status != reproduced["status"]
            or direct.raw_label != reproduced["raw_label"]
            or direct.candidate_diseases
            != reproduced["candidates"]
        ):
            stop(
                "Local policy reproduction disagrees with "
                f"ImageClassifier.classify_image for {row['actual_file']}"
            )

    print("Running frozen classifier and P0@0.7 on validation...")
    evaluated: list[dict[str, Any]] = []
    for index, row in enumerate(validation_rows, start=1):
        result = predict_file(classifier, row["actual_file"])
        baseline = baseline_p0(result, classifier)
        true_label = row["class"]
        predicted = result["raw_label"]
        frozen_candidates = [
            f"{result['crop']} {disease}"
            for disease, _ in result["candidates"]
        ]
        p0_candidates = full_candidate_labels(
            result["crop"], baseline["candidates"]
        )
        evaluated.append({
            "file": row["actual_file"],
            "relative_source_path": row["relative_source_path"],
            "crop": true_label.split(" ", 1)[0],
            "true": true_label,
            "predicted": predicted,
            "raw_confidence": result["raw_confidence"],
            "confidence": result["confidence"],
            "frozen_status": result["status"],
            "frozen_candidate_labels": frozen_candidates,
            "frozen_candidate_labels_text": ";".join(frozen_candidates),
            "p0_status": baseline["status"],
            "p0_candidate_labels": p0_candidates,
            "p0_candidate_labels_text": ";".join(p0_candidates),
        })
        if index % 1000 == 0:
            print(f"  classified {index}/{len(validation_rows)}")

    raw_accuracy = sum(
        row["predicted"] == row["true"] for row in evaluated
    ) / len(evaluated)
    frozen_metrics = policy_metrics(evaluated, "frozen")
    p0_metrics = policy_metrics(evaluated, "p0")

    prediction_rows = []
    wrong_rows = []
    for row in evaluated:
        prediction_rows.append({
            "file": row["file"],
            "relative_source_path": row["relative_source_path"],
            "crop": row["crop"],
            "true": row["true"],
            "predicted": row["predicted"],
            "raw_confidence": f"{row['raw_confidence']:.10f}",
            "calibrated_confidence": f"{row['confidence']:.10f}",
            "frozen_policy_status": row["frozen_status"],
            "frozen_candidate_set": row["frozen_candidate_labels_text"],
            "p0_0_7_status": row["p0_status"],
            "p0_candidate_set": row["p0_candidate_labels_text"],
        })
        for policy_key, policy_name in (("frozen", "frozen"), ("p0", "P0@0.7")):
            if (
                is_direct(row[f"{policy_key}_status"])
                and row["predicted"] != row["true"]
            ):
                wrong_rows.append({
                    "policy": policy_name,
                    "file": row["file"],
                    "true": row["true"],
                    "predicted": row["predicted"],
                    "confidence": f"{row['confidence']:.10f}",
                })

    write_csv(
        OUTPUT_DIR / "validation_policy_predictions.csv",
        [
            "file", "relative_source_path", "crop", "true", "predicted",
            "raw_confidence", "calibrated_confidence", "frozen_policy_status",
            "frozen_candidate_set", "p0_0_7_status", "p0_candidate_set",
        ],
        prediction_rows,
    )
    write_csv(
        OUTPUT_DIR / "validation_wrong_direct.csv",
        ["policy", "file", "true", "predicted", "confidence"],
        wrong_rows,
    )

    lines = [
        "PART 1 — Frozen policy check on validation",
        f"Manifest rows and actual images: {len(validation_rows)}",
        "Manifest integrity: every validation image resolved uniquely and every MD5 matched.",
        (
            f"Raw top-1 accuracy: {raw_accuracy:.6f} "
            f"(expected about {RAW_ACCURACY_EXPECTED:.4f}; tolerance "
            f"±{RAW_ACCURACY_TOLERANCE:.3f})"
        ),
        f"Sanity gate: {'PASS' if abs(raw_accuracy - RAW_ACCURACY_EXPECTED) <= RAW_ACCURACY_TOLERANCE else 'FAIL'}",
        "",
        "Overall",
        f"  Frozen policy: {fmt_metric(frozen_metrics)}",
        f"  P0@0.7:        {fmt_metric(p0_metrics)}",
        "",
        "Per crop",
    ]
    for crop in ("Potato", "Tomato", "Rice"):
        crop_rows = [row for row in evaluated if row["crop"] == crop]
        lines.append(
            f"  {crop} (n={len(crop_rows)}): "
            f"Frozen: {fmt_metric(policy_metrics(crop_rows, 'frozen'))}"
        )
        lines.append(
            f"    P0@0.7: {fmt_metric(policy_metrics(crop_rows, 'p0'))}"
        )

    lines.extend([
        "",
        "Wrong direct answers (including direct Healthy outputs):",
    ])
    if wrong_rows:
        lines.extend(
            f"  [{row['policy']}] {row['file']} | true={row['true']} | "
            f"predicted={row['predicted']} | confidence={row['confidence']}"
            for row in wrong_rows
        )
    else:
        lines.append("  None.")
    lines.extend([
        "",
        "Honest note: the groups and thresholds were chosen using inner_val; "
        "validation was not used to choose them. This is a one-time check; "
        "no tuning follows.",
        "healthy_with_caveat counts outputs routed to the healthy response, "
        "which appends the fixed healthy caveat.",
        "Candidate-hit rate is over needs_confirmation and uncertain cases only.",
        "P0@0.7 uses one calibrated-confidence threshold and no confusable groups.",
    ])

    summary = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "validation_policy_summary.txt").write_text(
        summary, encoding="utf-8"
    )
    print(summary)
    return classifier, evaluated, model_load_seconds, raw_accuracy


def softmax_scores_for_labels(
    probabilities: np.ndarray, classifier: ImageClassifier, labels: list[str]
) -> dict[str, float]:
    label_to_index = {
        label: index for index, label in enumerate(classifier.class_names)
    }
    values = [float(probabilities[label_to_index[label]]) for label in labels]
    total = sum(values)
    if total <= 0:
        return {label: 0.0 for label in labels}
    return {label: value / total for label, value in zip(labels, values)}


def rank_by_scores(labels: list[str], scores: dict[str, float]) -> list[str]:
    original_index = {label: index for index, label in enumerate(labels)}
    return sorted(
        labels,
        key=lambda label: (-scores[label], original_index[label]),
    )


def mean_metrics(entries: list[dict[str, Any]]) -> dict[str, float]:
    if not entries:
        return {"top1": math.nan, "mrr": math.nan, "mean_rank": math.nan}
    return {
        "top1": float(np.mean([float(row["top1"]) for row in entries])),
        "mrr": float(np.mean([float(row["reciprocal_rank"]) for row in entries])),
        "mean_rank": float(np.mean([float(row["mean_rank"]) for row in entries])),
    }


def ordering_metric_line(metric: dict[str, float], cases: int) -> str:
    return (
        f"top1={percent(metric['top1'])}, "
        f"MRR={metric['mrr']:.4f}" if cases else
        "top1=n/a, MRR=n/a"
    ) + (f", mean-rank={metric['mean_rank']:.4f}, cases={cases}" if cases else ", mean-rank=n/a, cases=0")


def compare_orderings(
    left: dict[str, float], right: dict[str, float]
) -> str:
    left_key = (
        left["top1"],
        left["mrr"],
        -left["mean_rank"],
    )
    right_key = (
        right["top1"],
        right["mrr"],
        -right["mean_rank"],
    )
    if all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
        for a, b in zip(left_key, right_key)
    ):
        return "equal"
    return "better" if left_key > right_key else "worse"


def run_inner_probabilities(
    classifier: ImageClassifier, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    batch_size = 32
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        images = np.stack([load_image(row["actual_file"]) for row in batch_rows])
        raw_batch = np.asarray(
            classifier.model.predict(images, batch_size=batch_size, verbose=0),
            dtype=np.float64,
        )
        if len(raw_batch) != len(batch_rows):
            stop("Batched inner_val inference returned an unexpected row count")
        for row, raw in zip(batch_rows, raw_batch):
            policy = policy_from_probabilities(classifier, raw)
            output.append({
                "manifest": row,
                "policy": policy,
            })
        completed = min(start + len(batch_rows), len(rows))
        if completed % 512 == 0 or completed == len(rows):
            print(f"  inferred inner_val probabilities {completed}/{len(rows)}")
    return output


def run_part2(
    classifier: ImageClassifier,
    manifest_rows: list[dict[str, str]],
) -> tuple[HybridRetriever, PoincareEmbedder, float, list[dict[str, Any]]]:
    print("PART 2: validating inner_val and computing full calibrated probabilities...")
    inner_rows = validate_split(
        manifest_rows, "inner_val", EXPECTED_COUNTS["inner_val"]
    )
    print(
        f"inner_val integrity: PASS; {len(inner_rows)} manifest rows, "
        f"{len(inner_rows)} images, all MD5 values match."
    )
    inference_rows = run_inner_probabilities(classifier, inner_rows)

    prob_fields = [
        "relative_source_path",
        "class",
        "actual_file",
    ] + [
        f"p_{index:02d}_{label.replace(' ', '_')}"
        for index, label in enumerate(classifier.class_names)
    ]
    prob_rows = []
    for item in inference_rows:
        row = {
            "relative_source_path": item["manifest"]["relative_source_path"],
            "class": item["manifest"]["class"],
            "actual_file": item["manifest"]["actual_file"],
        }
        row.update({
            f"p_{index:02d}_{label.replace(' ', '_')}":
            f"{item['policy']['calibrated_probs'][index]:.12g}"
            for index, label in enumerate(classifier.class_names)
        })
        prob_rows.append(row)
    write_csv(
        OUTPUT_DIR / "inner_val_full_probs.csv",
        prob_fields,
        prob_rows,
    )

    retriever = HybridRetriever(str(KB_PATH))
    embed_start = time.perf_counter()
    edges = HierarchyBuilder.build_edges(retriever.documents)
    embedder = PoincareEmbedder(dim=5, seed=SEED)
    embedder.fit(edges, epochs=200, lr=0.01)
    embedder_startup_seconds = time.perf_counter() - embed_start

    cases: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for item in inference_rows:
        manifest = item["manifest"]
        policy = item["policy"]
        if policy["status"] not in {"needs_confirmation", "uncertain"}:
            continue
        candidate_labels = full_candidate_labels(
            policy["crop"], [disease for disease, _ in policy["candidates"]]
        )
        case = {
            "manifest": manifest,
            "policy": policy,
            "candidate_labels": candidate_labels,
            "true": manifest["class"],
        }
        if case["true"] not in candidate_labels:
            dropped.append(case)
        else:
            cases.append(case)

    rng = random.Random(SEED)
    per_case_orderings: list[dict[str, Any]] = []
    ordering_names = (
        "fixed_app_candidate_order",
        "classifier_probability",
        "hyperbolic_only",
        "random_200_seed_42",
        "combined_75_classifier_25_hyperbolic",
    )
    for case_index, case in enumerate(cases, start=1):
        policy = case["policy"]
        crop = policy["crop"]
        fixed = list(case["candidate_labels"])
        diseases = [label.split(" ", 1)[1] for label in fixed]
        probabilities = softmax_scores_for_labels(
            policy["calibrated_probs"], classifier, fixed
        )
        classifier_order = rank_by_scores(fixed, probabilities)
        hierarchy = dict(rank_diseases_by_hierarchy(embedder, crop, diseases))
        hyper_scores = {
            f"{crop} {disease}": float(hierarchy.get(disease, 0.0))
            for disease in diseases
        }
        hyper_order = rank_by_scores(fixed, hyper_scores)
        combined_scores = {
            label: 0.75 * probabilities[label] + 0.25 * hyper_scores[label]
            for label in fixed
        }
        combined_order = rank_by_scores(fixed, combined_scores)

        ranked_orders = {
            "fixed_app_candidate_order": fixed,
            "classifier_probability": classifier_order,
            "hyperbolic_only": hyper_order,
            "combined_75_classifier_25_hyperbolic": combined_order,
        }
        true_label = case["true"]
        for name, order in ranked_orders.items():
            rank = order.index(true_label) + 1
            per_case_orderings.append({
                "case_id": case_index,
                "ordering": name,
                "relative_source_path": case["manifest"]["relative_source_path"],
                "file": case["manifest"]["actual_file"],
                "crop": crop,
                "true": true_label,
                "candidate_order": " > ".join(order),
                "true_rank": rank,
                "top1": int(rank == 1),
                "reciprocal_rank": 1.0 / rank,
                "mean_rank": float(rank),
                "shuffles": 1,
            })

        random_ranks: list[float] = []
        random_first: list[float] = []
        for _ in range(RANDOM_SHUFFLES):
            shuffled = fixed.copy()
            rng.shuffle(shuffled)
            rank = shuffled.index(true_label) + 1
            random_ranks.append(float(rank))
            random_first.append(float(rank == 1))
        per_case_orderings.append({
            "case_id": case_index,
            "ordering": "random_200_seed_42",
            "relative_source_path": case["manifest"]["relative_source_path"],
            "file": case["manifest"]["actual_file"],
            "crop": crop,
            "true": true_label,
            "candidate_order": "randomized independently for each of 200 replicates",
            "true_rank": float(np.mean(random_ranks)),
            "top1": float(np.mean(random_first)),
            "reciprocal_rank": float(np.mean([1.0 / rank for rank in random_ranks])),
            "mean_rank": float(np.mean(random_ranks)),
            "shuffles": RANDOM_SHUFFLES,
        })

    write_csv(
        OUTPUT_DIR / "ordering_cases.csv",
        [
            "case_id", "ordering", "relative_source_path", "file", "crop",
            "true", "candidate_order", "true_rank", "top1",
            "reciprocal_rank", "mean_rank", "shuffles",
        ],
        per_case_orderings,
    )

    ordering_summary: dict[str, dict[str, Any]] = {}
    lines = [
        "PART 2 — Candidate ordering on inner_val only",
        f"inner_val total: {len(inner_rows)}",
        f"Eligible cases (needs_confirmation/uncertain and true class in set): {len(cases)}",
        f"Dropped because true class was outside the candidate set: {len(dropped)}",
        "No weather values or weather ranking were used; inner_val has no case-specific weather.",
        "Fixed comparator: the candidate order emitted by image_classifier.py before app-side re-ranking.",
        "Hyperbolic-only scores use rank_diseases_by_hierarchy(), the same hierarchy score used by rank_candidates().",
        "Combined score is 0.75 * classifier probability normalized within candidate set + "
        "0.25 * hyperbolic score normalized within candidate set.",
        f"Random comparator: {RANDOM_SHUFFLES} seeded shuffles using seed {SEED}; "
        "each case is averaged across all shuffles.",
        "",
        "Overall",
    ]
    ordering_display = (
        ("fixed_app_candidate_order", "Fixed app candidate order"),
        ("classifier_probability", "Classifier probability"),
        ("hyperbolic_only", "Hyperbolic only"),
        ("random_200_seed_42", "Random (200 shuffles)"),
        ("combined_75_classifier_25_hyperbolic", "Combined 75/25"),
    )
    for key, label in ordering_display:
        entries = [row for row in per_case_orderings if row["ordering"] == key]
        metric = mean_metrics(entries)
        ordering_summary[key] = {"label": label, **metric, "cases": len(entries)}
        lines.append(f"  {label}: {ordering_metric_line(metric, len(entries))}")

    lines.append("")
    lines.append("Per crop")
    for crop in ("Potato", "Tomato", "Rice"):
        lines.append(f"  {crop}:")
        for key, label in ordering_display:
            entries = [
                row for row in per_case_orderings
                if row["ordering"] == key and row["crop"] == crop
            ]
            metric = mean_metrics(entries)
            lines.append(
                f"    {label}: {ordering_metric_line(metric, len(entries))}"
            )
    eligible_orderings = [
        key for key, _ in ordering_display if ordering_summary[key]["cases"]
    ]
    if eligible_orderings:
        best = max(
            eligible_orderings,
            key=lambda key: (
                ordering_summary[key]["top1"],
                ordering_summary[key]["mrr"],
                -ordering_summary[key]["mean_rank"],
            ),
        )
        lines.extend([
            "",
            "Best ordering (lexicographic: true-first rate, then MRR, then lower mean rank): "
            f"{ordering_summary[best]['label']}.",
            (
                "Hyperbolic-only ordering is "
                f"{compare_orderings(ordering_summary['hyperbolic_only'], ordering_summary['fixed_app_candidate_order'])} "
                "than fixed, and "
                f"{compare_orderings(ordering_summary['hyperbolic_only'], ordering_summary['random_200_seed_42'])} "
                "than random under that same metric priority."
            ),
        ])
    else:
        lines.extend([
            "",
            "No eligible cases; ordering effectiveness is not estimable.",
            "Hyperbolic comparison: not estimable.",
        ])
    summary = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "ordering_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return retriever, embedder, embedder_startup_seconds, inference_rows


def elapsed_row(
    metric: str,
    seconds: float,
    image_file: str = "",
    crop: str = "",
    kb_rows: int | str = "",
    context_chars: int | str = "",
    external_calls: int = 0,
    details: str = "",
) -> dict[str, Any]:
    return {
        "metric": metric,
        "seconds": f"{seconds:.9f}",
        "image_file": image_file,
        "crop": crop,
        "kb_rows": kb_rows,
        "context_chars": context_chars,
        "external_calls": external_calls,
        "details": details,
    }


def metric_stats(rows: list[dict[str, Any]], metric: str) -> str:
    values = [
        float(row["seconds"])
        for row in rows
        if row["metric"] == metric and row.get("seconds") not in (None, "")
    ]
    if not values:
        return "n=0; median=n/a; p95=n/a"
    result = f"n={len(values)}; median={statistics.median(values):.6f}s"
    if len(values) >= 20:
        result += f"; p95={float(np.percentile(values, 95)):.6f}s"
    else:
        result += "; p95=n/a (<20 samples)"
    return result


def classify_bytes(
    classifier: ImageClassifier, image_bytes: bytes
) -> dict[str, Any]:
    decoded = tf.io.decode_image(
        tf.convert_to_tensor(image_bytes),
        channels=3,
        expand_animations=False,
    )
    image = tf.image.resize(decoded, IMAGE_SIZE).numpy()
    raw_probs = np.asarray(
        classifier.model.predict(np.expand_dims(image, 0), verbose=0)[0],
        dtype=np.float64,
    )
    return policy_from_probabilities(classifier, raw_probs)


def run_part3(
    classifier: ImageClassifier,
    model_load_seconds: float,
    retriever: HybridRetriever,
    embedder: PoincareEmbedder,
    embedder_startup_seconds: float,
    manifest_rows: list[dict[str, str]],
) -> None:
    print("PART 3: selecting and timing exactly 2 inner_val images per class...")
    inner_rows = validate_split(
        manifest_rows, "inner_val", EXPECTED_COUNTS["inner_val"]
    )
    rows_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in inner_rows:
        rows_by_class[row["class"]].append(row)
    class_names = sorted(rows_by_class)
    if len(class_names) != 17 or any(len(rows_by_class[name]) < 2 for name in class_names):
        stop("Cannot sample exactly two inner_val images for each of 17 classes")
    sample_rng = random.Random(SEED)
    sample: list[dict[str, Any]] = []
    for class_name in class_names:
        ordered = sorted(
            rows_by_class[class_name],
            key=lambda row: row["relative_source_path"],
        )
        sample.extend(sample_rng.sample(ordered, 2))
    counts = Counter(row["class"] for row in sample)
    if len(sample) != 34 or any(counts[name] != 2 for name in class_names):
        stop("The seeded Part 3 sample did not produce exactly 34 images (2/class)")
    print(
        "Sample integrity: PASS; 34 inner_val images, 17 classes, exactly 2/class, "
        f"seed={SEED}."
    )

    raw: list[dict[str, Any]] = [
        elapsed_row("model_load_once", model_load_seconds, details="ImageClassifier()")
    ]
    raw.append(elapsed_row(
        "hyperbolic_embedder_startup_once",
        embedder_startup_seconds,
        details="HierarchyBuilder + PoincareEmbedder(dim=5, seed=42).fit(epochs=200, lr=0.01)",
    ))

    # Warm the exact prediction path before recording per-image inference.
    predict_file(classifier, sample[0]["actual_file"])
    sample_results: list[dict[str, Any]] = []
    for row in sample:
        started = time.perf_counter()
        result = predict_file(classifier, row["actual_file"])
        duration = time.perf_counter() - started
        sample_results.append({"manifest": row, "policy": result})
        raw.append(elapsed_row(
            "classifier_inference_after_warmup",
            duration,
            image_file=row["actual_file"],
            crop=row["class"].split(" ", 1)[0],
            details=f"status={result['status']}; calibrated probabilities and status only",
        ))

    helper = classifier._load_explanation_helper()
    helper.explain_image(
        classifier.model,
        classifier.class_names,
        sample[0]["actual_file"],
        T=classifier.temperature,
    )
    for row in sample:
        started = time.perf_counter()
        helper.explain_image(
            classifier.model,
            classifier.class_names,
            row["actual_file"],
            T=classifier.temperature,
        )
        duration = time.perf_counter() - started
        raw.append(elapsed_row(
            "gradcam_per_image",
            duration,
            image_file=row["actual_file"],
            crop=row["class"].split(" ", 1)[0],
            details="overlay not written",
        ))

    with KB_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        kb_rows = list(csv.DictReader(handle))

    direct_records: list[dict[str, Any]] = []
    for sample_result in sample_results:
        row = sample_result["manifest"]
        result = sample_result["policy"]
        if result["status"] != "direct_match":
            continue
        crop, disease = result["crop"], result["disease"]
        started = time.perf_counter()
        verdict = get_evidence(retriever, crop=crop, disease=disease)
        retrieval_seconds = time.perf_counter() - started
        if verdict.status != "verified" or verdict.result is None or verdict.result.document is None:
            stop(f"Direct classifier result did not resolve to exact KB evidence: {crop}/{disease}")
        matched_kb_rows = sum(
            item.get("Crop", "").strip() == crop
            and item.get("Disease", "").strip() == disease
            for item in kb_rows
        )

        started = time.perf_counter()
        recommendation = build_recommendation(verdict)
        recommendation_seconds = time.perf_counter() - started
        context = _format_verified_context(recommendation)
        raw.append(elapsed_row(
            "exact_kb_retrieval",
            retrieval_seconds,
            image_file=row["actual_file"],
            crop=crop,
            kb_rows=matched_kb_rows,
            context_chars=len(context),
            details=f"query={crop}/{disease}; exact document",
        ))
        raw.append(elapsed_row(
            "recommendation_build",
            recommendation_seconds,
            image_file=row["actual_file"],
            crop=crop,
            kb_rows=matched_kb_rows,
            context_chars=len(context),
            details=f"query={crop}/{disease}; weather omitted (no case weather supplied)",
        ))
        direct_records.append({
            "manifest": row,
            "policy": result,
            "verdict": verdict,
            "recommendation": recommendation,
            "kb_rows": matched_kb_rows,
            "context_chars": len(context),
        })

    uncertain_records: list[dict[str, Any]] = []
    for sample_result in sample_results:
        row = sample_result["manifest"]
        result = sample_result["policy"]
        if result["status"] not in {"needs_confirmation", "uncertain"}:
            continue
        diseases = [disease for disease, _ in result["candidates"]]
        started = time.perf_counter()
        ranked = rank_diseases_by_hierarchy(embedder, result["crop"], diseases)
        duration = time.perf_counter() - started
        raw.append(elapsed_row(
            "hyperbolic_candidate_ranking",
            duration,
            image_file=row["actual_file"],
            crop=result["crop"],
            details=f"candidates={len(diseases)}; hyperbolic-only; no weather values",
        ))
        uncertain_records.append({
            "manifest": row,
            "policy": result,
            "ranked": ranked,
        })

    api_key = ""
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    attempted_external_calls = 0
    succeeded_external_calls = 0
    llm_failures: list[str] = []
    if not api_key:
        print("LLM timing: GEMINI_API_KEY is not configured; no mock or external call used.")
    else:
        client = GeminiClient(LLMConfig(api_key=api_key))
        client.MAX_ATTEMPTS = 1
        eligible = direct_records[:5]
        for item in eligible:
            image_path = item["manifest"]["actual_file"]
            question = "What should I do about this plant based on the photo?"
            started_e2e = time.perf_counter()
            image_bytes = Path(image_path).read_bytes()
            policy = classify_bytes(classifier, image_bytes)
            if policy["status"] != "direct_match":
                stop(
                    "Part 3 byte-based inference changed the eligible direct result; "
                    "refusing to issue an LLM call."
                )
            verdict = get_evidence(
                retriever,
                crop=policy["crop"],
                disease=policy["disease"],
            )
            if verdict.status != "verified":
                stop("Part 3 direct result did not produce verified KB evidence")
            recommendation = build_recommendation(verdict)
            prompt = (
                f'Farmer\'s question: "{question}"\n\nVerified information:\n'
                + _format_verified_context(recommendation)
            )
            prompt_chars = len(BAND1_SYSTEM_PROMPT) + len(prompt)
            llm_started = time.perf_counter()
            attempted_external_calls += 1
            try:
                answer = generate_response(
                    verdict,
                    recommendation,
                    question,
                    client,
                )
            except Exception as error:
                duration = time.perf_counter() - llm_started
                elapsed_e2e = time.perf_counter() - started_e2e
                succeeded_external_calls += 0
                message = f"{type(error).__name__}: {error}"
                message = message.replace(api_key, "[REDACTED]")
                llm_failures.append(message)
                raw.append(elapsed_row(
                    "llm_answer_generation_failed",
                    duration,
                    image_file=image_path,
                    crop=policy["crop"],
                    external_calls=1,
                    details=f"prompt_chars={prompt_chars}; error={message}",
                ))
                raw.append(elapsed_row(
                    "end_to_end_image_bytes_to_llm_response_failed",
                    elapsed_e2e,
                    image_file=image_path,
                    crop=policy["crop"],
                    external_calls=1,
                    details="LLM request failed; no successful final response",
                ))
                print(
                    "LLM timing: one request failed; stopped further LLM calls. "
                    f"Failure: {message}"
                )
                break
            duration = time.perf_counter() - llm_started
            elapsed_e2e = time.perf_counter() - started_e2e
            succeeded_external_calls += 1
            raw.append(elapsed_row(
                "llm_answer_generation",
                duration,
                image_file=image_path,
                crop=policy["crop"],
                external_calls=1,
                details=(
                    f"prompt_chars_total={prompt_chars}; "
                    f"final_response_chars={len(answer)}"
                ),
            ))
            raw.append(elapsed_row(
                "end_to_end_image_bytes_to_llm_response",
                elapsed_e2e,
                image_file=image_path,
                crop=policy["crop"],
                external_calls=1,
                details=f"prompt_chars_total={prompt_chars}",
            ))
        if not eligible:
            print("LLM timing: no direct-answer cases in the 34-image sample; no call made.")
        elif not llm_failures:
            print(f"LLM timing: {succeeded_external_calls} real call(s) completed.")

    if uncertain_records:
        item = uncertain_records[0]
        row = item["manifest"]
        started = time.perf_counter()
        image_bytes = Path(row["actual_file"]).read_bytes()
        policy = classify_bytes(classifier, image_bytes)
        ranked = rank_diseases_by_hierarchy(
            embedder,
            policy["crop"],
            [disease for disease, _ in policy["candidates"]],
        )
        answer, _ = build_unconfirmed_response(
            policy["crop"], ranked, retriever
        )
        duration = time.perf_counter() - started
        raw.append(elapsed_row(
            "end_to_end_image_bytes_to_static_unconfirmed_response",
            duration,
            image_file=row["actual_file"],
            crop=policy["crop"],
            details=(
                f"status={policy['status']}; no LLM; hyperbolic-only order; "
                f"response_chars={len(answer)}"
            ),
        ))
    else:
        print("Static unconfirmed response timing: no unconfirmed sample; not measured.")

    write_csv(
        OUTPUT_DIR / "latency_raw.csv",
        [
            "metric", "seconds", "image_file", "crop", "kb_rows",
            "context_chars", "external_calls", "details",
        ],
        raw,
    )

    metrics = (
        "model_load_once",
        "hyperbolic_embedder_startup_once",
        "classifier_inference_after_warmup",
        "gradcam_per_image",
        "exact_kb_retrieval",
        "recommendation_build",
        "hyperbolic_candidate_ranking",
        "llm_answer_generation",
        "end_to_end_image_bytes_to_llm_response",
        "end_to_end_image_bytes_to_static_unconfirmed_response",
    )
    lines = [
        "PART 3 — Latency and data measurement",
        "Sample: exactly 34 inner_val images, 2 per class, 17 classes, seed 42.",
        "All timings are measured on this computer; other machines will differ.",
        "",
        "Latency (seconds; p95 shown only when n >= 20)",
    ]
    for metric in metrics:
        lines.append(f"  {metric}: {metric_stats(raw, metric)}")
    retrieval_rows = [row for row in raw if row["metric"] == "exact_kb_retrieval"]
    if retrieval_rows:
        row_counts = [int(row["kb_rows"]) for row in retrieval_rows]
        context_counts = [int(row["context_chars"]) for row in retrieval_rows]
        lines.extend([
            "",
            f"Exact KB retrieval queries: {len(retrieval_rows)}",
            (
                f"KB source rows per query: median={statistics.median(row_counts):.1f}, "
                f"range={min(row_counts)}–{max(row_counts)}"
            ),
            (
                "Characters passed forward in the verified KB context per query: "
                f"median={statistics.median(context_counts):.1f}, "
                f"range={min(context_counts)}–{max(context_counts)}"
            ),
        ])
    else:
        lines.extend([
            "",
            "Exact KB retrieval queries: 0 (no direct_match images in the sample).",
        ])
    llm_rows = [
        row for row in raw
        if row["metric"] in {
            "llm_answer_generation",
            "llm_answer_generation_failed",
        }
    ]
    prompt_lengths = []
    for row in llm_rows:
        marker = "prompt_chars_total="
        if marker in row["details"]:
            prompt_lengths.append(
                int(row["details"].split(marker, 1)[1].split(";", 1)[0])
            )
        elif "prompt_chars=" in row["details"]:
            prompt_lengths.append(
                int(row["details"].split("prompt_chars=", 1)[1].split(";", 1)[0])
            )
    lines.extend([
        "",
        f"External calls made: {attempted_external_calls} real Gemini request(s) attempted; "
        f"{succeeded_external_calls} succeeded.",
        (
            "Prompt character length (system instruction + user prompt): "
            f"median={statistics.median(prompt_lengths):.1f}, "
            f"range={min(prompt_lengths)}–{max(prompt_lengths)}"
            if prompt_lengths else
            "Prompt character length: n/a (no real LLM request made)."
        ),
        "No weather or web calls were made. Weather-based candidate ordering was not measured "
        "because inner_val contains no case-specific weather data.",
        "The static unconfirmed response timing uses the hyperbolic-only candidate order; "
        "no weather values were fabricated.",
    ])
    if llm_failures:
        lines.append("LLM failures (additional calls stopped after the first failure):")
        lines.extend(f"  {failure}" for failure in llm_failures)
    else:
        lines.append("LLM failures: none.")
    summary = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "latency_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    collisions = [
        name for name in OUTPUT_NAMES
        if (OUTPUT_DIR / name).exists()
    ]
    if collisions:
        stop(
            "Refusing to overwrite existing output(s): "
            + ", ".join(str(OUTPUT_DIR / name) for name in collisions)
        )

    manifest_rows = read_manifest()
    classifier, validation_rows, model_load_seconds, raw_accuracy = run_part1(
        manifest_rows
    )
    if abs(raw_accuracy - RAW_ACCURACY_EXPECTED) > RAW_ACCURACY_TOLERANCE:
        print(
            "STOP CONDITION: Part 1 raw top-1 accuracy failed the ±0.002 "
            "sanity gate. Parts 2 and 3 were not run."
        )
        return 2

    retriever, embedder, embedder_startup_seconds, _ = run_part2(
        classifier, manifest_rows
    )
    run_part3(
        classifier,
        model_load_seconds,
        retriever,
        embedder,
        embedder_startup_seconds,
        manifest_rows,
    )
    print("All three parts completed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"STOP: {type(error).__name__}: {error}", file=sys.stderr)
        raise
