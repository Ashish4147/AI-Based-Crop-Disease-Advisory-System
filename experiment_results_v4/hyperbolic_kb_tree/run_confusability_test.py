"""Downstream confusability test for corrected KB-tree embeddings.

The default command runs 12 fits: Tree A and Tree B, Poincare and Euclidean,
dimension 10, seeds 0/1/2.  Each completed fit is saved as an NPZ embedding
archive and appended to results_confusability_partial.csv.  The command can
therefore be interrupted and rerun safely.

--smoke-test trains one short Tree B Poincare fit and evaluates the inner-val
cases from that output without writing a result row or an embedding archive.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
KB_PATH = ROOT / "Full_KB_Dataset.csv"
INNER_VAL_PATH = ROOT / "experiment_results_v4" / "final_checks" / "inner_val_full_probs.csv"
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"
PARTIAL_PATH = OUTPUT_DIR / "results_confusability_partial.csv"
FINAL_PATH = OUTPUT_DIR / "results_confusability.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary_confusability.txt"

TREES = ("A", "B")
METHODS = ("poincare", "euclidean")
DIM = 10
SEEDS = (0, 1, 2)

# Fixed corrected schedule copied from the passing synthetic v2 trainer.
EPOCHS = 1000
NEGATIVES = 10
LEARNING_RATE = 0.01
BURN_IN_EPOCHS = 20
BURN_IN_LR_FACTOR = 0.1
LR_DECAY = 0.7
INIT_LOW = -1e-3
INIT_HIGH = 1e-3
GRADIENT_CLIP = 10.0
BALL_EPS = 1e-5
COLLAPSE_THRESHOLD = 1e-3
SMOKE_EPOCHS = 5
SOFT_PERMUTATIONS = 1000
SOFT_PERMUTATION_SEED = 20261020

CONFUSABLE_GROUPS = (
    ("Tomato Septoria", "Tomato Verticillium Wilt"),
    ("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"),
    ("Tomato Spider Mites", "Tomato Target Spot"),
)

PATHOGEN_TYPES = {
    ("potato", "early blight"): "fungal",
    ("potato", "late blight"): "oomycete",
    ("potato", "black scurf"): "fungal",
    ("potato", "nematode"): "pest",
    ("rice", "bacterial leaf blight"): "bacterial",
    ("rice", "brown spot"): "fungal",
    ("rice", "leaf blast"): "fungal",
    ("tomato", "early blight"): "fungal",
    ("tomato", "late blight"): "oomycete",
    ("tomato", "leaf mold"): "fungal",
    ("tomato", "leaf miner"): "pest",
    ("tomato", "mosaic virus"): "viral",
    ("tomato", "septoria"): "fungal",
    ("tomato", "spider mites"): "pest",
    ("tomato", "target spot"): "fungal",
    ("tomato", "verticillium wilt"): "fungal",
    ("tomato", "yellow leaf curl virus"): "viral",
}

RESULT_FIELDS = [
    "tree",
    "method",
    "dim",
    "seed",
    "wrong_cases_total",
    "excluded_no_node_or_healthy",
    "excluded_cross_crop",
    "eligible_cases",
    "top1_hit",
    "top2_hit",
    "top3_hit",
    "mrr",
    "random_top1",
    "random_top2",
    "random_top3",
    "random_mrr",
    "group_cases",
    "same_group_rate",
    "per_crop_json",
    "embedding_file",
    "seconds",
]
REQUIRED_FIELDS = RESULT_FIELDS[:18]


def normalize(text: str) -> str:
    return " ".join((text or "").casefold().split())


def nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


@dataclass
class TreeData:
    name: str
    edges: list[tuple[str, str]]
    leaves: list[str]
    leaf_meta: dict[str, tuple[str, str, str]]
    nodes: list[str]
    depths: dict[str, int]
    disease_nodes_by_crop: dict[str, list[str]]
    class_to_node: dict[str, str]


def build_tree(name: str) -> TreeData:
    """Build Tree A or Tree B and verify every KB disease has a type entry."""
    if name not in TREES:
        raise ValueError(f"Unknown tree: {name}")
    with KB_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    edges: list[tuple[str, str]] = []
    edge_set: set[tuple[str, str]] = set()
    crops_seen: set[str] = set()
    diseases_seen: set[str] = set()
    features_seen: set[str] = set()
    pathogen_nodes_seen: set[str] = set()
    line_counts: defaultdict[str, int] = defaultdict(int)
    leaves: list[str] = []
    leaf_meta: dict[str, tuple[str, str, str]] = {}
    disease_nodes_by_crop: defaultdict[str, list[str]] = defaultdict(list)
    class_to_node: dict[str, str] = {}
    observed_diseases: set[tuple[str, str]] = set()

    def add_edge(parent: str, child: str) -> None:
        edge = (parent, child)
        if edge not in edge_set:
            edge_set.add(edge)
            edges.append(edge)

    for row in rows:
        crop = row["Crop"].strip()
        disease = row["Disease"].strip()
        feature = row["Features"].strip()
        disease_key = (normalize(crop), normalize(disease))
        observed_diseases.add(disease_key)

        crop_node = f"crop|{crop}"
        if name == "A":
            disease_parent = crop_node
            disease_node = f"{crop_node}|disease|{disease}"
        else:
            pathogen = PATHOGEN_TYPES.get(disease_key)
            if pathogen is None:
                continue
            pathogen_node = f"{crop_node}|pathogen_type|{pathogen}"
            add_edge(crop_node, pathogen_node)
            pathogen_nodes_seen.add(pathogen_node)
            disease_parent = pathogen_node
            disease_node = f"{pathogen_node}|disease|{disease}"

        if crop not in crops_seen:
            add_edge("root", crop_node)
            crops_seen.add(crop)
        if disease_node not in diseases_seen:
            add_edge(disease_parent, disease_node)
            diseases_seen.add(disease_node)
            disease_nodes_by_crop[crop].append(disease_node)
            class_to_node[normalize(f"{crop} {disease}")] = disease_node
        if name == "A":
            class_to_node[normalize(f"{crop} {disease}")] = disease_node

        feature_node = f"{disease_node}|feature|{feature}"
        if feature_node not in features_seen:
            add_edge(disease_node, feature_node)
            features_seen.add(feature_node)

        for line in nonempty_lines(row.get("Description", "")):
            index = line_counts[feature_node]
            line_counts[feature_node] += 1
            leaf_node = f"{feature_node}|line|{index}"
            add_edge(feature_node, leaf_node)
            leaves.append(leaf_node)
            leaf_meta[leaf_node] = (crop, disease, feature)

    missing = sorted(key for key in observed_diseases if key not in PATHOGEN_TYPES)
    if name == "B" and missing:
        formatted = ", ".join(f"{crop}/{disease}" for crop, disease in missing)
        raise RuntimeError(f"STOP: KB diseases missing pathogen mapping: {formatted}")

    nodes = sorted({node for edge in edges for node in edge})
    depths = compute_depths(edges)
    if name == "B" and not pathogen_nodes_seen:
        raise RuntimeError("STOP: Tree B has no pathogen-type nodes")
    return TreeData(
        name=name,
        edges=edges,
        leaves=leaves,
        leaf_meta=leaf_meta,
        nodes=nodes,
        depths=depths,
        disease_nodes_by_crop={crop: list(nodes_) for crop, nodes_ in disease_nodes_by_crop.items()},
        class_to_node=class_to_node,
    )


def compute_depths(edges: list[tuple[str, str]]) -> dict[str, int]:
    depths = {"root": 0}
    pending = list(edges)
    while pending:
        remaining: list[tuple[str, str]] = []
        progressed = False
        for parent, child in pending:
            if parent in depths:
                depths[child] = depths[parent] + 1
                progressed = True
            else:
                remaining.append((parent, child))
        if not progressed:
            raise RuntimeError("Tree depth resolution failed")
        pending = remaining
    return depths


def read_inner_probability_rows() -> tuple[list[dict[str, str]], list[tuple[int, str, str]]]:
    """Read only calibrated probabilities from inner_val_full_probs.csv."""
    with INNER_VAL_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "class" not in reader.fieldnames:
            raise RuntimeError("inner_val_full_probs.csv lacks the class column")
        probability_fields = []
        for field in reader.fieldnames:
            if not field.startswith("p_"):
                continue
            parts = field.split("_", 2)
            if len(parts) != 3 or not parts[1].isdigit():
                raise RuntimeError(f"Unrecognized probability column: {field}")
            probability_fields.append((int(parts[1]), field, parts[2].replace("_", " ")))
        probability_fields.sort()
        if not probability_fields:
            raise RuntimeError("inner_val_full_probs.csv has no probability columns")
        return list(reader), probability_fields


def load_wrong_cases() -> tuple[list[dict[str, str]], dict[str, int], dict[str, set[str]]]:
    """Load the existing wrong-case metrics input without changing its definition."""
    rows, probability_fields = read_inner_probability_rows()
    labels = [label for _index, _field, label in probability_fields]

    group_by_label: dict[str, set[str]] = defaultdict(set)
    normalized_groups = [tuple(normalize(label) for label in group) for group in CONFUSABLE_GROUPS]
    for group in normalized_groups:
        group_set = set(group)
        for label in group:
            group_by_label[label].update(group_set)

    counts = {
        "inner_val_rows": len(rows),
        "wrong_cases_total": 0,
        "excluded_no_node_or_healthy": 0,
        "excluded_cross_crop": 0,
        "eligible_cases": 0,
        "group_cases": 0,
    }
    cases: list[dict[str, str]] = []

    for row in rows:
        probabilities = np.asarray(
            [float(row[field]) for _index, field, _label in probability_fields],
            dtype=np.float64,
        )
        predicted = labels[int(np.argmax(probabilities))]
        actual = row["class"].strip()
        if normalize(predicted) == normalize(actual):
            continue
        counts["wrong_cases_total"] += 1

        predicted_parts = predicted.split(" ", 1)
        actual_parts = actual.split(" ", 1)
        predicted_crop = predicted_parts[0] if len(predicted_parts) == 2 else ""
        actual_crop = actual_parts[0] if len(actual_parts) == 2 else ""
        predicted_disease = predicted_parts[1] if len(predicted_parts) == 2 else ""
        actual_disease = actual_parts[1] if len(actual_parts) == 2 else ""
        predicted_is_node = normalize(predicted_disease) != "healthy"
        actual_is_node = normalize(actual_disease) != "healthy"
        if not predicted_is_node or not actual_is_node:
            counts["excluded_no_node_or_healthy"] += 1
            continue
        if normalize(predicted_crop) != normalize(actual_crop):
            counts["excluded_cross_crop"] += 1
            continue

        group_members = group_by_label.get(normalize(predicted), set())
        if group_members:
            counts["group_cases"] += 1
        counts["eligible_cases"] += 1
        cases.append(
            {
                "predicted_label": predicted,
                "actual_label": actual,
                "crop": predicted_crop,
                "predicted_disease": predicted_disease,
                "actual_disease": actual_disease,
            }
        )
    return cases, counts, group_by_label


def label_crop(label: str) -> str:
    parts = label.split(" ", 1)
    return normalize(parts[0]) if len(parts) == 2 else ""


def load_soft_confusion(tree: TreeData) -> dict[str, object]:
    """Build C(i,j) from every inner-val row with a valid disease truth i."""
    rows, probability_fields = read_inner_probability_rows()
    valid_labels = {
        normalize(label): label
        for _index, _field, label in probability_fields
        if normalize(label) in tree.class_to_node
    }
    excluded_target_labels = [
        label
        for _index, _field, label in probability_fields
        if normalize(label) not in tree.class_to_node
    ]
    probability_label_keys = {normalize(label) for _index, _field, label in probability_fields}
    unavailable_tree_disease_labels = sorted(
        f"{node.split('|')[1]} {node.split('|')[-1]}"
        for key, node in tree.class_to_node.items()
        if key not in probability_label_keys
    )
    sums: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    image_counts: defaultdict[str, int] = defaultdict(int)
    excluded_true_labels: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        actual = row["class"].strip()
        actual_key = normalize(actual)
        if actual_key not in valid_labels:
            excluded_true_labels[actual] += 1
            continue
        image_counts[actual_key] += 1
        crop = label_crop(actual)
        for _index, field, target in probability_fields:
            target_key = normalize(target)
            if target_key not in valid_labels or target_key == actual_key:
                continue
            if label_crop(target) != crop:
                continue
            sums[actual_key][target_key] += float(row[field])

    pairs_by_crop: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for source_key, source_count in sorted(image_counts.items()):
        source_label = valid_labels[source_key]
        crop = label_crop(source_label)
        for target_key, target_label in sorted(valid_labels.items()):
            if target_key == source_key or label_crop(target_label) != crop:
                continue
            pairs_by_crop[crop].append(
                {
                    "source": source_label,
                    "target": target_label,
                    "confusion": float(sums[source_key][target_key] / source_count),
                }
            )
    ordered_pairs = [pair for crop in sorted(pairs_by_crop) for pair in pairs_by_crop[crop]]
    return {
        "images_total": len(rows),
        "images_used": int(sum(image_counts.values())),
        "observed_true_labels": {
            valid_labels[key]: int(count) for key, count in sorted(image_counts.items())
        },
        "unavailable_tree_disease_labels": unavailable_tree_disease_labels,
        "excluded_true_images": int(sum(excluded_true_labels.values())),
        "excluded_true_labels": dict(sorted(excluded_true_labels.items())),
        "excluded_target_labels": sorted(excluded_target_labels),
        "pairs_by_crop": dict(sorted(pairs_by_crop.items())),
        "pooled_pairs": ordered_pairs,
    }


# ---------------------------------------------------------------------------
# Corrected trainer copied from run_kb_tree_embedding_v2.py.
# ---------------------------------------------------------------------------


def stable_poincare_distance(first: np.ndarray, second: np.ndarray) -> float:
    first_sq = float(np.dot(first, first))
    second_sq = float(np.dot(second, second))
    delta_sq = float(np.dot(first - second, first - second))
    denominator = max((1.0 - first_sq) * (1.0 - second_sq), 1e-15)
    return float(2.0 * np.arcsinh(math.sqrt(delta_sq / denominator)))


def stable_poincare_distance_grad(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_sq = float(np.dot(first, first))
    second_sq = float(np.dot(second, second))
    alpha = max(1.0 - first_sq, 1e-15)
    beta = max(1.0 - second_sq, 1e-15)
    delta = first - second
    delta_sq = float(np.dot(delta, delta))
    if delta_sq == 0.0:
        return np.zeros_like(first)
    t = 2.0 * delta_sq / (alpha * beta)
    coefficient = 4.0 / (beta * math.sqrt(t * (2.0 + t)))
    inner = (
        ((second_sq - 2.0 * float(np.dot(first, second)) + 1.0) / (alpha * alpha))
        * first
        - second / alpha
    )
    return coefficient * inner


def project_to_ball(point: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(point))
    if norm >= 1.0 - BALL_EPS:
        return point * ((1.0 - BALL_EPS) / max(norm, 1e-15))
    return point


def riemannian_gradient(point: np.ndarray, euclidean_gradient: np.ndarray) -> np.ndarray:
    return ((1.0 - float(np.dot(point, point))) ** 2 / 4.0) * euclidean_gradient


def clip_gradient(gradient: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(gradient))
    if norm > GRADIENT_CLIP:
        return gradient * (GRADIENT_CLIP / norm)
    return gradient


def softplus(value: float) -> float:
    return float(max(value, 0.0) + math.log1p(math.exp(-abs(value))))


def sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(value, 700.0)))
    exponential = math.exp(max(value, -700.0))
    return exponential / (1.0 + exponential)


def learning_rate_for_epoch(epoch: int, epochs: int) -> float:
    if epoch < BURN_IN_EPOCHS:
        return LEARNING_RATE * BURN_IN_LR_FACTOR
    progress = (epoch - BURN_IN_EPOCHS) / max(1, epochs - BURN_IN_EPOCHS)
    return LEARNING_RATE * (1.0 - LR_DECAY * progress)


def train_corrected(
    edges: list[tuple[str, str]],
    dim: int,
    seed: int,
    method: str,
    epochs: int = EPOCHS,
) -> tuple[dict[str, np.ndarray], dict[int, float]]:
    rng = np.random.default_rng(seed)
    nodes = sorted({node for edge in edges for node in edge})
    embeddings = {
        node: rng.uniform(INIT_LOW, INIT_HIGH, size=dim).astype(np.float64)
        for node in nodes
    }
    work_edges = list(edges)
    losses: dict[int, float] = {}
    checkpoints = {1, 100, 500, epochs}

    for epoch in range(epochs):
        current_lr = learning_rate_for_epoch(epoch, epochs)
        rng.shuffle(work_edges)
        epoch_losses: list[float] = []
        for parent, child in work_edges:
            negative_pool = [node for node in nodes if node != parent and node != child]
            indices = rng.choice(
                len(negative_pool), size=min(NEGATIVES, len(negative_pool)), replace=False
            )
            negatives = [negative_pool[int(index)] for index in indices]
            parent_vector = embeddings[parent]
            child_vector = embeddings[child]
            parent_gradient = np.zeros(dim, dtype=np.float64)

            if method == "poincare":
                positive_distance = stable_poincare_distance(parent_vector, child_vector)
                coefficient = sigmoid(positive_distance)
                child_gradient = coefficient * stable_poincare_distance_grad(
                    child_vector, parent_vector
                )
                parent_gradient += coefficient * stable_poincare_distance_grad(
                    parent_vector, child_vector
                )
            else:
                delta = parent_vector - child_vector
                positive_distance = float(np.linalg.norm(delta))
                coefficient = sigmoid(positive_distance)
                direction = delta / max(positive_distance, 1e-12)
                child_gradient = -coefficient * direction
                parent_gradient += coefficient * direction
            loss = softplus(positive_distance)

            negative_updates: list[tuple[str, np.ndarray]] = []
            for negative in negatives:
                negative_vector = embeddings[negative]
                if method == "poincare":
                    negative_distance = stable_poincare_distance(parent_vector, negative_vector)
                    coefficient = -sigmoid(-negative_distance)
                    negative_gradient = coefficient * stable_poincare_distance_grad(
                        negative_vector, parent_vector
                    )
                    parent_gradient += coefficient * stable_poincare_distance_grad(
                        parent_vector, negative_vector
                    )
                else:
                    delta = parent_vector - negative_vector
                    negative_distance = float(np.linalg.norm(delta))
                    coefficient = -sigmoid(-negative_distance)
                    direction = delta / max(negative_distance, 1e-12)
                    negative_gradient = -coefficient * direction
                    parent_gradient += coefficient * direction
                negative_updates.append((negative, negative_gradient))
                loss += softplus(-negative_distance)

            parent_gradient = clip_gradient(parent_gradient)
            child_gradient = clip_gradient(child_gradient)
            negative_updates = [
                (node, clip_gradient(gradient))
                for node, gradient in negative_updates
            ]
            if method == "poincare":
                embeddings[parent] = project_to_ball(
                    parent_vector
                    - current_lr * riemannian_gradient(parent_vector, parent_gradient)
                )
                embeddings[child] = project_to_ball(
                    child_vector
                    - current_lr * riemannian_gradient(child_vector, child_gradient)
                )
                for node, gradient in negative_updates:
                    vector = embeddings[node]
                    embeddings[node] = project_to_ball(
                        vector - current_lr * riemannian_gradient(vector, gradient)
                    )
            else:
                embeddings[parent] = parent_vector - current_lr * parent_gradient
                embeddings[child] = child_vector - current_lr * child_gradient
                for node, gradient in negative_updates:
                    embeddings[node] = embeddings[node] - current_lr * gradient
            epoch_losses.append(loss)
        if epoch + 1 in checkpoints:
            losses[epoch + 1] = float(np.mean(epoch_losses))
    return embeddings, losses


# ---------------------------------------------------------------------------
# Confusability metrics and fit output.
# ---------------------------------------------------------------------------


def metric_distance(method: str, first: np.ndarray, second: np.ndarray) -> float:
    if method == "poincare":
        return stable_poincare_distance(first, second)
    delta = first - second
    return float(np.dot(delta, delta))


def random_expected(candidate_count: int) -> tuple[float, float, float, float]:
    if candidate_count <= 0:
        return 0.0, 0.0, 0.0, 0.0
    top1 = min(1, candidate_count) / candidate_count
    top2 = min(2, candidate_count) / candidate_count
    top3 = min(3, candidate_count) / candidate_count
    mrr = sum(1.0 / rank for rank in range(1, candidate_count + 1)) / candidate_count
    return top1, top2, top3, mrr


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def spearman_rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2 or np.all(first == first[0]) or np.all(second == second[0]):
        return 0.0
    first_ranks = average_ranks(first)
    second_ranks = average_ranks(second)
    first_centered = first_ranks - np.mean(first_ranks)
    second_centered = second_ranks - np.mean(second_ranks)
    denominator = float(np.linalg.norm(first_centered) * np.linalg.norm(second_centered))
    return float(np.dot(first_centered, second_centered) / denominator) if denominator else 0.0


def permutation_spearman(
    distances: np.ndarray,
    confusion: np.ndarray,
    seed_offset: int,
) -> tuple[float, float]:
    observed = spearman_rank_correlation(distances, confusion)
    if len(distances) < 2 or np.all(distances == distances[0]) or np.all(confusion == confusion[0]):
        return observed, 1.0
    rng = np.random.default_rng(SOFT_PERMUTATION_SEED + seed_offset)
    permutation_count = 0
    for _ in range(SOFT_PERMUTATIONS):
        permuted = rng.permutation(confusion)
        if spearman_rank_correlation(distances, permuted) <= observed + 1e-12:
            permutation_count += 1
    return observed, float((permutation_count + 1) / (SOFT_PERMUTATIONS + 1))


def soft_confusion_metrics(
    tree: TreeData,
    embeddings: dict[str, np.ndarray],
    method: str,
    soft_data: dict[str, object],
    group_by_label: dict[str, set[str]],
) -> dict[str, object]:
    pairs_by_crop = soft_data["pairs_by_crop"]
    per_crop: dict[str, dict[str, object]] = {}
    pooled_distances: list[float] = []
    pooled_confusion: list[float] = []
    pooled_group_indicator: list[float] = []
    for crop_index, crop in enumerate(sorted(pairs_by_crop)):
        pairs = pairs_by_crop[crop]
        distances = np.asarray(
            [
                metric_distance(
                    method,
                    embeddings[tree.class_to_node[normalize(pair["source"])]],
                    embeddings[tree.class_to_node[normalize(pair["target"])]],
                )
                for pair in pairs
            ],
            dtype=np.float64,
        )
        confusion = np.asarray([float(pair["confusion"]) for pair in pairs], dtype=np.float64)
        group_indicator = np.asarray(
            [
                float(normalize(pair["target"]) in group_by_label.get(normalize(pair["source"]), set()))
                for pair in pairs
            ],
            dtype=np.float64,
        )
        correlation, p_value = permutation_spearman(distances, confusion, crop_index + 1)
        group_correlation = spearman_rank_correlation(group_indicator, confusion)
        per_crop[crop] = {
            "pair_count": len(pairs),
            "spearman": correlation,
            "permutation_p": p_value,
            "group_spearman": group_correlation,
            "group_pair_count": int(np.sum(group_indicator)),
            "crop_only_reference": 0.0,
        }
        pooled_distances.extend(distances.tolist())
        pooled_confusion.extend(confusion.tolist())
        pooled_group_indicator.extend(group_indicator.tolist())

    pooled_distances_array = np.asarray(pooled_distances, dtype=np.float64)
    pooled_confusion_array = np.asarray(pooled_confusion, dtype=np.float64)
    pooled_group_array = np.asarray(pooled_group_indicator, dtype=np.float64)
    pooled_correlation, pooled_p_value = permutation_spearman(
        pooled_distances_array, pooled_confusion_array, 0
    )
    return {
        "images_total": soft_data["images_total"],
        "images_used": soft_data["images_used"],
        "observed_true_labels": soft_data["observed_true_labels"],
        "unavailable_tree_disease_labels": soft_data["unavailable_tree_disease_labels"],
        "excluded_true_images": soft_data["excluded_true_images"],
        "excluded_true_labels": soft_data["excluded_true_labels"],
        "excluded_target_labels": soft_data["excluded_target_labels"],
        "pair_count": len(pooled_distances),
        "spearman": pooled_correlation,
        "permutation_p": pooled_p_value,
        "group_spearman": spearman_rank_correlation(pooled_group_array, pooled_confusion_array),
        "group_pair_count": int(np.sum(pooled_group_array)),
        "crop_only_reference": 0.0,
        "permutations": SOFT_PERMUTATIONS,
        "permutation_seed": SOFT_PERMUTATION_SEED,
        "per_crop": per_crop,
    }


def evaluate_embeddings(
    tree: TreeData,
    embeddings: dict[str, np.ndarray],
    method: str,
    cases: list[dict[str, str]],
    group_by_label: dict[str, set[str]],
    soft_data: dict[str, object],
) -> dict[str, object]:
    scores: list[tuple[float, float, float, float]] = []
    random_scores: list[tuple[float, float, float, float]] = []
    per_crop: defaultdict[str, list[tuple[float, float, float, float, float, float, float, float]]] = defaultdict(list)
    group_hits = 0
    group_cases = 0

    for case in cases:
        crop = case["crop"]
        predicted_node = tree.class_to_node[normalize(case["predicted_label"])]
        true_node = tree.class_to_node[normalize(case["actual_label"])]
        candidates = [node for node in tree.disease_nodes_by_crop[crop] if node != predicted_node]
        ranking = sorted(
            candidates,
            key=lambda node: (
                metric_distance(method, embeddings[predicted_node], embeddings[node]),
                node,
            ),
        )
        rank = ranking.index(true_node) + 1
        actual = (float(rank == 1), float(rank <= 2), float(rank <= 3), 1.0 / rank)
        expected = random_expected(len(candidates))
        scores.append(actual)
        random_scores.append(expected)

        group_members = group_by_label.get(normalize(case["predicted_label"]), set())
        if group_members:
            group_cases += 1
            if normalize(case["actual_label"]) in group_members:
                group_hits += 1

        per_crop[crop].append((*actual, *expected))

    actual_array = np.asarray(scores, dtype=np.float64)
    random_array = np.asarray(random_scores, dtype=np.float64)
    per_crop_result: dict[str, dict[str, float | int]] = {}
    for crop, values in sorted(per_crop.items()):
        array = np.asarray(values, dtype=np.float64)
        per_crop_result[crop] = {
            "cases": int(len(values)),
            "top1_hit": float(np.mean(array[:, 0])),
            "top2_hit": float(np.mean(array[:, 1])),
            "top3_hit": float(np.mean(array[:, 2])),
            "mrr": float(np.mean(array[:, 3])),
            "random_top1": float(np.mean(array[:, 4])),
            "random_top2": float(np.mean(array[:, 5])),
            "random_top3": float(np.mean(array[:, 6])),
            "random_mrr": float(np.mean(array[:, 7])),
        }
    return {
        "eligible_cases": len(cases),
        "top1_hit": float(np.mean(actual_array[:, 0])),
        "top2_hit": float(np.mean(actual_array[:, 1])),
        "top3_hit": float(np.mean(actual_array[:, 2])),
        "mrr": float(np.mean(actual_array[:, 3])),
        "random_top1": float(np.mean(random_array[:, 0])),
        "random_top2": float(np.mean(random_array[:, 1])),
        "random_top3": float(np.mean(random_array[:, 2])),
        "random_mrr": float(np.mean(random_array[:, 3])),
        "group_cases": group_cases,
        "same_group_rate": float(group_hits / group_cases) if group_cases else None,
        "per_crop": per_crop_result,
        "soft_confusion": soft_confusion_metrics(tree, embeddings, method, soft_data, group_by_label),
    }


def save_embeddings(path: Path, embeddings: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = sorted(embeddings)
    matrix = np.asarray([embeddings[node] for node in nodes], dtype=np.float64)
    np.savez_compressed(path, node_ids=np.asarray(nodes), vectors=matrix)


def run_fit_task(task: tuple) -> dict[str, object]:
    (
        tree,
        method,
        dim,
        seed,
        edges,
        cases,
        group_by_label,
        tree_data,
        embedding_path,
        counts,
        soft_data,
    ) = task
    started = time.perf_counter()
    embeddings, losses = train_corrected(edges, dim, seed, method, epochs=EPOCHS)
    save_embeddings(Path(embedding_path), embeddings)
    evaluation = evaluate_embeddings(tree_data, embeddings, method, cases, group_by_label, soft_data)
    elapsed = time.perf_counter() - started
    return {
        "tree": tree,
        "method": method,
        "dim": dim,
        "seed": seed,
        "wrong_cases_total": counts["wrong_cases_total"],
        "excluded_no_node_or_healthy": counts["excluded_no_node_or_healthy"],
        "excluded_cross_crop": counts["excluded_cross_crop"],
        "eligible_cases": evaluation["eligible_cases"],
        "top1_hit": evaluation["top1_hit"],
        "top2_hit": evaluation["top2_hit"],
        "top3_hit": evaluation["top3_hit"],
        "mrr": evaluation["mrr"],
        "random_top1": evaluation["random_top1"],
        "random_top2": evaluation["random_top2"],
        "random_top3": evaluation["random_top3"],
        "random_mrr": evaluation["random_mrr"],
        "group_cases": evaluation["group_cases"],
        "same_group_rate": evaluation["same_group_rate"],
        "per_crop_json": json.dumps(
            {
                "wrong_case": evaluation["per_crop"],
                "soft_confusion": evaluation["soft_confusion"],
            },
            sort_keys=True,
        ),
        "embedding_file": str(Path(embedding_path).relative_to(OUTPUT_DIR)),
        "seconds": elapsed,
        "loss_1": losses.get(1),
        "loss_100": losses.get(100),
        "loss_500": losses.get(500),
        "loss_last": losses.get(EPOCHS),
    }


def result_key(row: dict[str, object]) -> tuple[str, str, int, int]:
    return str(row["tree"]), str(row["method"]), int(row["dim"]), int(row["seed"])


def ensure_partial_file() -> None:
    if not PARTIAL_PATH.exists():
        with PARTIAL_PATH.open("w", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=RESULT_FIELDS).writeheader()


def read_partial_rows() -> list[dict[str, object]]:
    if not PARTIAL_PATH.exists():
        return []
    with PARTIAL_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in REQUIRED_FIELDS):
            raise RuntimeError("results_confusability_partial.csv has an incompatible header")
        rows = [dict(row) for row in reader]
    seen: set[tuple[str, str, int, int]] = set()
    for row in rows:
        key = result_key(row)
        if key in seen:
            raise RuntimeError(f"Duplicate completed fit in partial file: {key}")
        seen.add(key)
        path = OUTPUT_DIR / str(row["embedding_file"])
        if not path.exists():
            raise RuntimeError(f"Partial row has no embedding archive: {path}")
    return rows


def append_partial_row(row: dict[str, object]) -> None:
    ensure_partial_file()
    with PARTIAL_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writerow(row)
        handle.flush()


def write_final_results(rows: list[dict[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: result_key(row))
    with FINAL_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=RESULT_FIELDS + ["loss_1", "loss_100", "loss_500", "loss_last"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(ordered)


def all_tasks(
    trees: dict[str, TreeData],
    cases: list[dict[str, str]],
    group_by_label: dict[str, set[str]],
    counts: dict[str, int],
    soft_data: dict[str, object],
    completed: set[tuple[str, str, int, int]],
) -> list[tuple]:
    tasks = []
    for tree_name in TREES:
        tree = trees[tree_name]
        for method in METHODS:
            for seed in SEEDS:
                key = (tree_name, method, DIM, seed)
                if key in completed:
                    continue
                filename = f"tree_{tree_name.lower()}_{method}_d{DIM}_s{seed}.npz"
                tasks.append(
                    (
                        tree_name,
                        method,
                        DIM,
                        seed,
                        tree.edges,
                        cases,
                        group_by_label,
                        tree,
                        str(EMBEDDINGS_DIR / filename),
                        counts,
                        soft_data,
                    )
                )
    return tasks


def numeric(row: dict[str, object], field: str) -> float:
    return float(row[field])


def group_rows(rows: list[dict[str, object]], tree: str, method: str) -> list[dict[str, object]]:
    return [row for row in rows if row["tree"] == tree and row["method"] == method]


def mean_std(rows: Iterable[dict[str, object]], field: str) -> tuple[float, float]:
    values = [numeric(row, field) for row in rows]
    return float(np.mean(values)), float(np.std(values, ddof=0))


def decode_metric_json(row: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    decoded = json.loads(str(row["per_crop_json"]))
    if "wrong_case" in decoded:
        return decoded["wrong_case"], decoded.get("soft_confusion", {})
    return decoded, {}


def summary_text(
    rows: list[dict[str, object]],
    trees: dict[str, TreeData],
    counts: dict[str, int],
    soft_data: dict[str, object],
) -> str:
    lines = [
        "KB-TREE CONFUSABILITY TEST",
        "",
        "INPUTS AND EXCLUSIONS",
        f"inner_val_rows={counts['inner_val_rows']}",
        f"wrong_cases_total={counts['wrong_cases_total']}",
        f"excluded_no_node_or_healthy={counts['excluded_no_node_or_healthy']}",
        f"excluded_cross_crop={counts['excluded_cross_crop']}",
        f"eligible_same_crop_cases={counts['eligible_cases']}",
        f"confusable_group_cases={counts['group_cases']}",
        "Only inner_val_full_probs.csv was read; no validation split, images, model, temperature.json, or app code was used.",
        "",
        "TREE DEFINITIONS",
        f"Tree A: nodes={len(trees['A'].nodes)}, edges={len(trees['A'].edges)}, depths={sorted(set(trees['A'].depths.values()))}",
        f"Tree B: nodes={len(trees['B'].nodes)}, edges={len(trees['B'].edges)}, depths={sorted(set(trees['B'].depths.values()))}",
        "Tree B inserts per-crop pathogen_type nodes between crop and disease.",
        "",
        "FIXED TRAINING SCHEDULE",
        f"trees={TREES}; methods={METHODS}; dim={DIM}; seeds={SEEDS}; fits={len(TREES) * len(METHODS) * len(SEEDS)}",
        f"epochs={EPOCHS}; negatives={NEGATIVES}; learning_rate={LEARNING_RATE}",
        f"burn_in_epochs={BURN_IN_EPOCHS}; burn_in_lr_factor={BURN_IN_LR_FACTOR}; linear_lr_decay_fraction={LR_DECAY}",
        f"initialization=uniform({INIT_LOW}, {INIT_HIGH}); gradient_clip={GRADIENT_CLIP}",
        "Poincare uses unclamped 2*asinh distance, Riemannian SGD, and projection into the open unit ball.",
        "Both methods use corrected negative-sampling logistic loss with simultaneous per-edge gradients.",
        "",
        "VALIDITY HISTORY",
        "The earlier hyperbolic experiments were invalid because the existing PoincareEmbedder had a gradient bug: its distance was clamped at small arccosh arguments while its gradient remained nonzero.",
        "The earlier hyperbolic experiments used that existing PoincareEmbedder. This downstream runner copies the corrected trainer and does not modify hyperbolic_embeddings.py.",
        "",
        "METRICS",
        "For each wrong same-crop case, rank all other KB diseases in the predicted crop by distance from the predicted disease.",
        "Top-k hit means the true disease rank is at most k; MRR is the reciprocal true-disease rank.",
        "The random baseline is the exact expected value for a uniform random order over the same per-case candidate set.",
        "The CONFUSABLE_GROUPS reference is unordered membership only: same_group_rate is reported; top-k and MRR are not defined without inventing an order.",
        "",
        "MEAN +/- POPULATION STD OVER 3 SEEDS",
        "tree\tmethod\tcases\ttop1_mean\ttop1_std\ttop2_mean\ttop2_std\ttop3_mean\ttop3_std\tmrr_mean\tmrr_std\trandom_top1\trandom_top2\trandom_top3\trandom_mrr\tgroup_cases\tsame_group_mean\tsame_group_std",
    ]

    aggregates: dict[tuple[str, str], dict[str, float]] = {}
    for tree in TREES:
        for method in METHODS:
            selected = group_rows(rows, tree, method)
            if len(selected) != len(SEEDS):
                raise RuntimeError(f"Expected 3 rows for {tree}/{method}, found {len(selected)}")
            top1_mean, top1_std = mean_std(selected, "top1_hit")
            top2_mean, top2_std = mean_std(selected, "top2_hit")
            top3_mean, top3_std = mean_std(selected, "top3_hit")
            mrr_mean, mrr_std = mean_std(selected, "mrr")
            group_values = [float(row["same_group_rate"]) for row in selected if row["same_group_rate"] not in ("", "None", None)]
            group_mean = float(np.mean(group_values)) if group_values else float("nan")
            group_std = float(np.std(group_values, ddof=0)) if group_values else float("nan")
            aggregates[(tree, method)] = {
                "top1_mean": top1_mean,
                "top1_std": top1_std,
                "top2_mean": top2_mean,
                "top2_std": top2_std,
                "top3_mean": top3_mean,
                "top3_std": top3_std,
                "mrr_mean": mrr_mean,
                "mrr_std": mrr_std,
                "random_top1": numeric(selected[0], "random_top1"),
                "random_top2": numeric(selected[0], "random_top2"),
                "random_top3": numeric(selected[0], "random_top3"),
                "random_mrr": numeric(selected[0], "random_mrr"),
                "group_cases": float(selected[0]["group_cases"]),
                "group_mean": group_mean,
                "group_std": group_std,
            }
            lines.append(
                f"{tree}\t{method}\t{selected[0]['eligible_cases']}\t"
                f"{top1_mean:.12f}\t{top1_std:.12f}\t{top2_mean:.12f}\t{top2_std:.12f}\t"
                f"{top3_mean:.12f}\t{top3_std:.12f}\t{mrr_mean:.12f}\t{mrr_std:.12f}\t"
                f"{numeric(selected[0], 'random_top1'):.12f}\t{numeric(selected[0], 'random_top2'):.12f}\t"
                f"{numeric(selected[0], 'random_top3'):.12f}\t{numeric(selected[0], 'random_mrr'):.12f}\t"
                f"{int(float(selected[0]['group_cases']))}\t{group_mean:.12f}\t{group_std:.12f}"
            )

    lines.extend([
        "",
        "PER-CROP MEAN +/- POPULATION STD OVER 3 SEEDS",
        "tree\tmethod\tcrop\tcases\ttop1_mean\ttop1_std\ttop2_mean\ttop2_std\ttop3_mean\ttop3_std\tmrr_mean\tmrr_std\trandom_top3",
    ])
    for tree in TREES:
        for method in METHODS:
            selected = group_rows(rows, tree, method)
            crop_names = sorted({crop for row in selected for crop in decode_metric_json(row)[0]})
            for crop in crop_names:
                crop_rows = [decode_metric_json(row)[0][crop] for row in selected]
                values = {
                    field: [float(item[field]) for item in crop_rows]
                    for field in ("top1_hit", "top2_hit", "top3_hit", "mrr")
                }
                lines.append(
                    f"{tree}\t{method}\t{crop}\t{crop_rows[0]['cases']}\t"
                    f"{np.mean(values['top1_hit']):.12f}\t{np.std(values['top1_hit'], ddof=0):.12f}\t"
                    f"{np.mean(values['top2_hit']):.12f}\t{np.std(values['top2_hit'], ddof=0):.12f}\t"
                    f"{np.mean(values['top3_hit']):.12f}\t{np.std(values['top3_hit'], ddof=0):.12f}\t"
                    f"{np.mean(values['mrr']):.12f}\t{np.std(values['mrr'], ddof=0):.12f}\t"
                    f"{float(crop_rows[0]['random_top3']):.12f}"
                )

    lines.extend([
        "",
        "SOFT CONFUSION MATRIX FROM ALL INNER-VAL IMAGES",
        f"images_total={soft_data['images_total']}",
        f"images_used_valid_true_disease={soft_data['images_used']}",
        f"observed_true_labels={json.dumps(soft_data['observed_true_labels'], sort_keys=True)}",
        f"unavailable_tree_disease_labels={json.dumps(soft_data['unavailable_tree_disease_labels'])}",
        f"excluded_true_images={soft_data['excluded_true_images']}",
        f"excluded_true_labels={json.dumps(soft_data['excluded_true_labels'], sort_keys=True)}",
        f"excluded_target_labels={json.dumps(soft_data['excluded_target_labels'])}",
        "C(i,j) is the mean calibrated probability assigned to target disease j when the true disease is i; only same-crop ordered i != j pairs are included.",
        "crop\tsource_i\ttarget_j\tC(i,j)",
    ])
    for crop in sorted(soft_data["pairs_by_crop"]):
        for pair in soft_data["pairs_by_crop"][crop]:
            lines.append(
                f"{crop}\t{pair['source']}\t{pair['target']}\t{float(pair['confusion']):.12f}"
            )

    lines.extend([
        "",
        "SOFT-CONFUSION EMBEDDING CORRELATION: MEAN +/- POPULATION STD OVER 3 SEEDS",
        f"Spearman is over directed ordered same-crop disease pairs; permutations={SOFT_PERMUTATIONS}; fixed_seed={SOFT_PERMUTATION_SEED}; expected geometry sign is negative.",
        "tree\tmethod\tpair_count\tspearman_mean\tspearman_std\tp_mean\tp_std\tgroup_spearman_mean\tgroup_spearman_std\tgroup_pair_count\tcrop_only_reference",
    ])
    soft_aggregates: dict[tuple[str, str], dict[str, float]] = {}
    for tree in TREES:
        for method in METHODS:
            selected = group_rows(rows, tree, method)
            soft_rows = [decode_metric_json(row)[1] for row in selected]
            if not all(soft_rows):
                raise RuntimeError(f"Missing soft-confusion metrics for {tree}/{method}")
            spearman_values = [float(item["spearman"]) for item in soft_rows]
            p_values = [float(item["permutation_p"]) for item in soft_rows]
            group_values = [float(item["group_spearman"]) for item in soft_rows]
            soft_aggregates[(tree, method)] = {
                "spearman_mean": float(np.mean(spearman_values)),
                "spearman_std": float(np.std(spearman_values, ddof=0)),
                "p_mean": float(np.mean(p_values)),
                "p_std": float(np.std(p_values, ddof=0)),
            }
            lines.append(
                f"{tree}\t{method}\t{int(float(soft_rows[0]['pair_count']))}\t"
                f"{np.mean(spearman_values):.12f}\t{np.std(spearman_values, ddof=0):.12f}\t"
                f"{np.mean(p_values):.12f}\t{np.std(p_values, ddof=0):.12f}\t"
                f"{np.mean(group_values):.12f}\t{np.std(group_values, ddof=0):.12f}\t"
                f"{int(float(soft_rows[0]['group_pair_count']))}\t0.000000000000"
            )

    lines.extend([
        "",
        "SOFT-CONFUSION EMBEDDING CORRELATION BY CROP: MEAN +/- POPULATION STD OVER 3 SEEDS",
        "tree\tmethod\tcrop\tpair_count\tspearman_mean\tspearman_std\tp_mean\tp_std\tgroup_spearman_mean\tgroup_spearman_std\tcrop_only_reference",
    ])
    for tree in TREES:
        for method in METHODS:
            selected = group_rows(rows, tree, method)
            decoded_soft = [decode_metric_json(row)[1] for row in selected]
            crop_names = sorted(decoded_soft[0]["per_crop"])
            for crop in crop_names:
                crop_metrics = [item["per_crop"][crop] for item in decoded_soft]
                crop_spearman = [float(item["spearman"]) for item in crop_metrics]
                crop_p = [float(item["permutation_p"]) for item in crop_metrics]
                crop_group = [float(item["group_spearman"]) for item in crop_metrics]
                lines.append(
                    f"{tree}\t{method}\t{crop}\t{int(float(crop_metrics[0]['pair_count']))}\t"
                    f"{np.mean(crop_spearman):.12f}\t{np.std(crop_spearman, ddof=0):.12f}\t"
                    f"{np.mean(crop_p):.12f}\t{np.std(crop_p, ddof=0):.12f}\t"
                    f"{np.mean(crop_group):.12f}\t{np.std(crop_group, ddof=0):.12f}\t0.000000000000"
                )

    lines.extend([
        "",
        "SOFT-CONFUSION BASELINES",
        "Crop-only assigns one equal distance to every same-crop pair, so its Spearman correlation is undefined; it is reported as the fixed 0.0 reference.",
        "The CONFUSABLE_GROUPS baseline uses an indicator of whether target j is in any fixed group containing source i; its Spearman correlation is reported above.",
    ])

    lines.extend([
        "",
        "CONFUSABLE_GROUPS MEMBERSHIP REFERENCE",
        "Membership is evaluated for the cases whose predicted label belongs to at least one fixed group; same_group_rate means the true label is in the union of groups containing the prediction.",
        "tree\tgroup_cases\tsame_group_rate",
    ])
    for tree in TREES:
        selected = group_rows(rows, tree, "poincare")
        lines.append(
            f"{tree}\t{selected[0]['group_cases']}\t{float(selected[0]['same_group_rate']):.12f}"
        )

    lines.extend([
        "",
        "SEED-LEVEL TREE B TOP-3 COMPARISON",
        "seed\tpoincare_top3\teuclidean_top3\trandom_expected_top3",
    ])
    tree_b_p = {int(row["seed"]): numeric(row, "top3_hit") for row in group_rows(rows, "B", "poincare")}
    tree_b_e = {int(row["seed"]): numeric(row, "top3_hit") for row in group_rows(rows, "B", "euclidean")}
    random_top3 = numeric(group_rows(rows, "B", "poincare")[0], "random_top3")
    for seed in SEEDS:
        lines.append(f"{seed}\t{tree_b_p[seed]:.12f}\t{tree_b_e[seed]:.12f}\t{random_top3:.12f}")

    lines.extend(["", "LEGACY WRONG-CASE VERDICT"])
    eligible = counts["eligible_cases"]
    if eligible < 100:
        lines.append(f"Too few wrong same-crop cases to conclude anything: {eligible} eligible cases (<100).")
    else:
        lines.append(f"Wrong-case sample-size check: {eligible} eligible cases (>=100).")

    p = aggregates[("B", "poincare")]
    e = aggregates[("B", "euclidean")]
    p_rows = group_rows(rows, "B", "poincare")
    e_rows = group_rows(rows, "B", "euclidean")
    p_values = [numeric(row, "top3_hit") for row in sorted(p_rows, key=lambda row: int(row["seed"]))]
    e_values = [numeric(row, "top3_hit") for row in sorted(e_rows, key=lambda row: int(row["seed"]))]
    p_random_each = all(value > p["random_top3"] for value in p_values)
    p_random_strong = p["top3_mean"] - p["random_top3"] > p["top3_std"]
    p_e_each = all(p_value > e_value for p_value, e_value in zip(p_values, e_values))
    p_e_strong = p["top3_mean"] - e["top3_mean"] > p["top3_std"] + e["top3_std"]
    geometry_benefit = p_random_each and p_random_strong and p_e_each and p_e_strong
    lines.append(
        f"Tree B Poincare beats random in all seeds={p_random_each}; mean_diff={p['top3_mean'] - p['random_top3']:.12f}; std_sum={p['top3_std']:.12f}."
    )
    lines.append(
        f"Tree B Poincare beats Euclidean in all seeds={p_e_each}; mean_diff={p['top3_mean'] - e['top3_mean']:.12f}; std_sum={p['top3_std'] + e['top3_std']:.12f}."
    )

    for method in METHODS:
        a_mean = aggregates[("A", method)]["top3_mean"]
        b_mean = aggregates[("B", method)]["top3_mean"]
        lines.append(f"Tree B versus Tree A for {method}: mean top-3 difference={b_mean - a_mean:.12f}; {'B higher' if b_mean > a_mean else 'B not higher' }.")
    lines.append(
        "legacy wrong-case rule: geometry captures confusability"
        if geometry_benefit
        else "legacy wrong-case rule: no confusability benefit"
    )

    lines.extend([
        "",
        "SOFT-CONFUSION VERDICT (FIXED RULE)",
        f"The soft-confusion test uses {len(soft_data['pooled_pairs'])} directed ordered same-crop disease pairs; this is a small pair count.",
        "Pooled Spearman is expected to be negative because smaller embedding distance should mean greater soft confusion.",
    ])
    soft_p_rows = sorted(group_rows(rows, "B", "poincare"), key=lambda row: int(row["seed"]))
    soft_e_rows = sorted(group_rows(rows, "B", "euclidean"), key=lambda row: int(row["seed"]))
    lines.append("seed\tpoincare_spearman\teuclidean_spearman\tpoincare_permutation_p")
    soft_p_seed_values = []
    soft_e_seed_values = []
    soft_p_seed_pvalues = []
    for p_row, e_row in zip(soft_p_rows, soft_e_rows):
        p_soft = decode_metric_json(p_row)[1]
        e_soft = decode_metric_json(e_row)[1]
        p_value = float(p_soft["spearman"])
        e_value = float(e_soft["spearman"])
        p_pvalue = float(p_soft["permutation_p"])
        soft_p_seed_values.append(p_value)
        soft_e_seed_values.append(e_value)
        soft_p_seed_pvalues.append(p_pvalue)
        lines.append(f"{p_row['seed']}\t{p_value:.12f}\t{e_value:.12f}\t{p_pvalue:.12f}")
    p_soft_aggregate = soft_aggregates[("B", "poincare")]
    e_soft_aggregate = soft_aggregates[("B", "euclidean")]
    more_negative_each = all(p_value < e_value for p_value, e_value in zip(soft_p_seed_values, soft_e_seed_values))
    mean_negative_difference = e_soft_aggregate["spearman_mean"] - p_soft_aggregate["spearman_mean"]
    soft_std_sum = p_soft_aggregate["spearman_std"] + e_soft_aggregate["spearman_std"]
    p_permutation_significant = all(p_value < 0.05 for p_value in soft_p_seed_pvalues)
    soft_geometry_benefit = (
        more_negative_each
        and mean_negative_difference > soft_std_sum
        and p_permutation_significant
    )
    lines.append(
        f"Tree B Poincare is more negative than Euclidean in all seeds={more_negative_each}; "
        f"mean_negative_difference={mean_negative_difference:.12f}; std_sum={soft_std_sum:.12f}."
    )
    lines.append(
        f"Tree B Poincare permutation p<0.05 in all seeds={p_permutation_significant}; "
        f"p_values={[round(value, 12) for value in soft_p_seed_pvalues]}."
    )
    for method in METHODS:
        a_soft = soft_aggregates[("A", method)]["spearman_mean"]
        b_soft = soft_aggregates[("B", method)]["spearman_mean"]
        lines.append(
            f"Tree B versus Tree A for {method}: pooled Spearman difference (A-B)={a_soft - b_soft:.12f}; "
            f"{'B more negative' if b_soft < a_soft else 'B not more negative'}."
        )
    lines.append("geometry captures confusability" if soft_geometry_benefit else "no confusability benefit")
    return "\n".join(lines) + "\n"


def run_smoke_test() -> None:
    trees = {name: build_tree(name) for name in TREES}
    cases, counts, groups = load_wrong_cases()
    soft_data = load_soft_confusion(trees["A"])
    started = time.perf_counter()
    embeddings, losses = train_corrected(
        trees["B"].edges, dim=DIM, seed=0, method="poincare", epochs=SMOKE_EPOCHS
    )
    evaluation = evaluate_embeddings(trees["B"], embeddings, "poincare", cases, groups, soft_data)
    elapsed = time.perf_counter() - started
    print("SMOKE TEST PASS")
    print(
        f"Tree A nodes={len(trees['A'].nodes)} edges={len(trees['A'].edges)}; "
        f"Tree B nodes={len(trees['B'].nodes)} edges={len(trees['B'].edges)}"
    )
    print(
        f"inner_val wrong={counts['wrong_cases_total']} excluded_no_node_or_healthy={counts['excluded_no_node_or_healthy']} "
        f"excluded_cross_crop={counts['excluded_cross_crop']} eligible={counts['eligible_cases']}"
    )
    print(
        f"fit=TreeB/poincare/dim{DIM}/seed0/epochs{SMOKE_EPOCHS} "
        f"top1={evaluation['top1_hit']:.6f} top3={evaluation['top3_hit']:.6f} "
        f"mrr={evaluation['mrr']:.6f} random_top3={evaluation['random_top3']:.6f} "
        f"loss1={losses.get(1):.6f} loss_last={losses.get(SMOKE_EPOCHS):.6f} seconds={elapsed:.3f}"
    )
    soft = evaluation["soft_confusion"]
    print(
        f"soft_images_total={soft['images_total']} images_used={soft['images_used']} "
        f"excluded_true_images={soft['excluded_true_images']} "
        f"excluded_true_labels={json.dumps(soft['excluded_true_labels'], sort_keys=True)} "
        f"unavailable_tree_disease_labels={json.dumps(soft['unavailable_tree_disease_labels'])}"
    )
    print(
        f"soft_excluded_target_labels={json.dumps(soft['excluded_target_labels'])} "
        f"soft_pairs={soft['pair_count']} pooled_spearman={soft['spearman']:.6f} "
        f"permutation_p={soft['permutation_p']:.6f} group_spearman={soft['group_spearman']:.6f} "
        f"crop_only_reference={soft['crop_only_reference']:.6f}"
    )
    for crop, crop_metrics in soft["per_crop"].items():
        print(
            f"soft_crop={crop} pairs={crop_metrics['pair_count']} "
            f"spearman={crop_metrics['spearman']:.6f} p={crop_metrics['permutation_p']:.6f}"
        )
    print("Smoke test used in-memory embeddings only; no result row or embedding file was written.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise ValueError("--workers must be between 1 and 8")

    if args.smoke_test:
        run_smoke_test()
        return

    trees = {name: build_tree(name) for name in TREES}
    cases, counts, groups = load_wrong_cases()
    soft_data = load_soft_confusion(trees["A"])
    ensure_partial_file()
    rows = read_partial_rows()
    completed = {result_key(row) for row in rows}
    tasks = all_tasks(trees, cases, groups, counts, soft_data, completed)
    print(
        f"Tree A nodes={len(trees['A'].nodes)} edges={len(trees['A'].edges)}; "
        f"Tree B nodes={len(trees['B'].nodes)} edges={len(trees['B'].edges)}; "
        f"eligible_cases={counts['eligible_cases']}; fits_remaining={len(tasks)}; workers={args.workers}"
    )
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_fit_task, task) for task in tasks]
            for future in as_completed(futures):
                row = future.result()
                append_partial_row(row)
                rows.append(row)
                print(
                    f"completed tree={row['tree']} method={row['method']} dim={row['dim']} seed={row['seed']} "
                    f"top3={float(row['top3_hit']):.6f} mrr={float(row['mrr']):.6f} seconds={float(row['seconds']):.1f}",
                    flush=True,
                )

    expected = len(TREES) * len(METHODS) * len(SEEDS)
    if len(rows) != expected:
        raise RuntimeError(f"Only {len(rows)}/{expected} fits present; rerun to resume")
    write_final_results(rows)
    SUMMARY_PATH.write_text(summary_text(rows, trees, counts, soft_data), encoding="utf-8")
    print(f"Wrote {FINAL_PATH}")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
