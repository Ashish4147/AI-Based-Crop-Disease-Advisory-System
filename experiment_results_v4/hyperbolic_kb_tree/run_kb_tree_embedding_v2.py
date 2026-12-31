"""Rerun the KB-tree embedding experiment with the corrected trainers.

The default command runs 20 fits (2 methods x 2 dimensions x 5 seeds),
resuming from results_v2_partial.csv and appending after every completed fit.
Use --smoke-test for one short fit; the smoke test never writes result files.

This file intentionally does not import or modify the old PoincareEmbedder.
It copies the KB tree construction and uses the corrected synthetic trainer:
small uniform initialization, 20-epoch lr/10 burn-in, 10 negatives, 1000
epochs, 30% linear lr decay, and simultaneous Riemannian/logistic updates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
KB_PATH = ROOT / "Full_KB_Dataset.csv"
PARTIAL_PATH = OUTPUT_DIR / "results_v2_partial.csv"
FINAL_PATH = OUTPUT_DIR / "results_v2.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary_v2.txt"

DIMENSIONS = (5, 10)
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("poincare", "euclidean")

# Fixed from the passing synthetic corrected-trainer run.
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

RESULT_FIELDS = [
    "method",
    "dim",
    "seed",
    "edge_MAP",
    "mean_rank",
    "ancestor_MAP",
    "collapse_fraction",
    "seconds",
    "loss_1",
    "loss_100",
    "loss_500",
    "loss_last",
    "poincare_depth_norms_json",
]
REQUIRED_FIELDS = RESULT_FIELDS[:8]


# ---------------------------------------------------------------------------
# Exact tree construction copied from run_kb_tree_embedding.py.
# ---------------------------------------------------------------------------


def nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def build_tree() -> tuple[list[tuple[str, str]], list[str], dict[str, tuple[str, str, str]]]:
    """Build root/crop/disease/feature-category/description-line nodes."""
    with KB_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    edges: list[tuple[str, str]] = []
    edge_set: set[tuple[str, str]] = set()
    crops_seen: set[str] = set()
    diseases_seen: set[str] = set()
    features_seen: set[str] = set()
    line_counts: defaultdict[str, int] = defaultdict(int)
    leaves: list[str] = []
    leaf_meta: dict[str, tuple[str, str, str]] = {}

    def add_edge(parent: str, child: str) -> None:
        edge = (parent, child)
        if edge not in edge_set:
            edge_set.add(edge)
            edges.append(edge)

    for row in rows:
        crop = row["Crop"].strip()
        disease = row["Disease"].strip()
        feature = row["Features"].strip()

        crop_node = f"crop|{crop}"
        disease_node = f"{crop_node}|disease|{disease}"
        feature_node = f"{disease_node}|feature|{feature}"

        if crop not in crops_seen:
            add_edge("root", crop_node)
            crops_seen.add(crop)
        if disease_node not in diseases_seen:
            add_edge(crop_node, disease_node)
            diseases_seen.add(disease_node)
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

    return edges, leaves, leaf_meta


def node_depths(edges: list[tuple[str, str]]) -> dict[str, int]:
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
            raise ValueError("Tree contains an edge whose parent depth cannot be resolved")
        pending = remaining
    return depths


# ---------------------------------------------------------------------------
# Corrected Nickel-Kiela-style trainers copied from the synthetic debug run.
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
    factor = ((1.0 - float(np.dot(point, point))) ** 2) / 4.0
    return factor * euclidean_gradient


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


def learning_rate_for_epoch(epoch_zero_based: int, epochs: int) -> float:
    if epoch_zero_based < BURN_IN_EPOCHS:
        return LEARNING_RATE * BURN_IN_LR_FACTOR
    progress = (epoch_zero_based - BURN_IN_EPOCHS) / max(1, epochs - BURN_IN_EPOCHS)
    return LEARNING_RATE * (1.0 - LR_DECAY * progress)


def train_corrected(
    edges: list[tuple[str, str]],
    dim: int,
    seed: int,
    method: str,
    epochs: int = EPOCHS,
) -> tuple[dict[str, np.ndarray], dict[int, float]]:
    """Train one corrected fit with simultaneous per-edge gradients."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    rng = np.random.default_rng(seed)
    nodes = sorted({node for edge in edges for node in edge})
    embeddings = {
        node: rng.uniform(INIT_LOW, INIT_HIGH, size=dim).astype(np.float64)
        for node in nodes
    }
    work_edges = list(edges)
    losses: dict[int, float] = {}
    checkpoint_epochs = {1, 100, 500, epochs}

    for epoch in range(epochs):
        current_lr = learning_rate_for_epoch(epoch, epochs)
        rng.shuffle(work_edges)
        epoch_losses: list[float] = []

        for parent, child in work_edges:
            negative_pool = [node for node in nodes if node != parent and node != child]
            negative_indices = rng.choice(
                len(negative_pool), size=min(NEGATIVES, len(negative_pool)), replace=False
            )
            negatives = [negative_pool[int(index)] for index in negative_indices]

            parent_vector = embeddings[parent]
            child_vector = embeddings[child]
            parent_gradient = np.zeros(dim, dtype=np.float64)

            if method == "poincare":
                positive_distance = stable_poincare_distance(parent_vector, child_vector)
                positive_coefficient = sigmoid(positive_distance)
                child_gradient = positive_coefficient * stable_poincare_distance_grad(
                    child_vector, parent_vector
                )
                parent_gradient += positive_coefficient * stable_poincare_distance_grad(
                    parent_vector, child_vector
                )
            else:
                delta = parent_vector - child_vector
                positive_distance = float(np.linalg.norm(delta))
                positive_coefficient = sigmoid(positive_distance)
                direction = delta / max(positive_distance, 1e-12)
                child_gradient = -positive_coefficient * direction
                parent_gradient += positive_coefficient * direction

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

        if epoch + 1 in checkpoint_epochs:
            losses[epoch + 1] = float(np.mean(epoch_losses))

    return embeddings, losses


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------


def distance_for(method: str, first: np.ndarray, second: np.ndarray) -> float:
    if method == "poincare":
        return stable_poincare_distance(first, second)
    delta = first - second
    return float(np.dot(delta, delta))


def rank_nodes(
    query: str,
    nodes: list[str],
    embeddings: dict[str, np.ndarray],
    method: str,
) -> list[str]:
    candidates = [node for node in nodes if node != query]
    return sorted(
        candidates,
        key=lambda node: (
            distance_for(method, embeddings[query], embeddings[node]),
            node,
        ),
    )


def edge_metrics(
    edges: list[tuple[str, str]],
    nodes: list[str],
    embeddings: dict[str, np.ndarray],
    method: str,
) -> tuple[float, float]:
    reciprocal_ranks: list[float] = []
    ranks: list[int] = []
    for parent, child in edges:
        ranking = rank_nodes(child, nodes, embeddings, method)
        rank = ranking.index(parent) + 1
        ranks.append(rank)
        reciprocal_ranks.append(1.0 / rank)
    return float(np.mean(reciprocal_ranks)), float(np.mean(ranks))


def ancestor_metrics(
    leaves: list[str],
    leaf_meta: dict[str, tuple[str, str, str]],
    nodes: list[str],
    embeddings: dict[str, np.ndarray],
    method: str,
) -> float:
    scores: list[float] = []
    for leaf in leaves:
        crop, disease, _feature = leaf_meta[leaf]
        relevant = {
            "root",
            f"crop|{crop}",
            f"crop|{crop}|disease|{disease}",
        }
        ranking = rank_nodes(leaf, nodes, embeddings, method)
        hits = 0
        precision_sum = 0.0
        for rank, node in enumerate(ranking, start=1):
            if node in relevant:
                hits += 1
                precision_sum += hits / rank
        scores.append(precision_sum / len(relevant))
    return float(np.mean(scores))


def collapse_fraction(
    nodes: list[str],
    embeddings: dict[str, np.ndarray],
    method: str,
) -> float:
    total = len(nodes) * (len(nodes) - 1) // 2
    collapsed = 0
    for start, first_node in enumerate(nodes[:-1]):
        first = embeddings[first_node]
        for second_node in nodes[start + 1 :]:
            second = embeddings[second_node]
            if method == "poincare":
                distance = stable_poincare_distance(first, second)
            else:
                delta = first - second
                distance = float(np.dot(delta, delta))
            if distance < COLLAPSE_THRESHOLD:
                collapsed += 1
    return float(collapsed / total)


def depth_norms(
    nodes: list[str],
    depths: dict[str, int],
    embeddings: dict[str, np.ndarray],
    method: str,
) -> dict[str, float]:
    if method != "poincare":
        return {}
    grouped: defaultdict[int, list[float]] = defaultdict(list)
    for node in nodes:
        grouped[depths[node]].append(float(np.linalg.norm(embeddings[node])))
    return {
        str(depth): float(np.mean(values))
        for depth, values in sorted(grouped.items())
    }


# ---------------------------------------------------------------------------
# Fit orchestration and resumable output.
# ---------------------------------------------------------------------------


def run_fit_task(task: tuple) -> dict[str, object]:
    (
        method,
        dim,
        seed,
        edges,
        leaves,
        leaf_meta,
        depths,
        epochs,
    ) = task
    started = time.perf_counter()
    embeddings, losses = train_corrected(edges, dim, seed, method, epochs=epochs)
    nodes = sorted(embeddings)
    edge_map, mean_rank = edge_metrics(edges, nodes, embeddings, method)
    ancestor_map = ancestor_metrics(leaves, leaf_meta, nodes, embeddings, method)
    collapse = collapse_fraction(nodes, embeddings, method)
    depth_summary = depth_norms(nodes, depths, embeddings, method)
    elapsed = time.perf_counter() - started
    return {
        "method": method,
        "dim": dim,
        "seed": seed,
        "edge_MAP": edge_map,
        "mean_rank": mean_rank,
        "ancestor_MAP": ancestor_map,
        "collapse_fraction": collapse,
        "seconds": elapsed,
        "loss_1": losses.get(1),
        "loss_100": losses.get(100),
        "loss_500": losses.get(500),
        "loss_last": losses.get(epochs),
        "poincare_depth_norms_json": json.dumps(depth_summary, sort_keys=True),
    }


def result_key(row: dict[str, object]) -> tuple[str, int, int]:
    return str(row["method"]), int(row["dim"]), int(row["seed"])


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
            raise ValueError("results_v2_partial.csv has an incompatible header")
        rows = [dict(row) for row in reader]
    seen: set[tuple[str, int, int]] = set()
    for row in rows:
        key = result_key(row)
        if key in seen:
            raise ValueError(f"Duplicate fit in results_v2_partial.csv: {key}")
        seen.add(key)
    return rows


def append_partial_row(row: dict[str, object]) -> None:
    ensure_partial_file()
    with PARTIAL_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writerow(row)
        handle.flush()


def task_list(
    edges: list[tuple[str, str]],
    leaves: list[str],
    leaf_meta: dict[str, tuple[str, str, str]],
    depths: dict[str, int],
    completed: set[tuple[str, int, int]],
) -> list[tuple]:
    tasks = []
    for method in METHODS:
        for dim in DIMENSIONS:
            for seed in SEEDS:
                key = (method, dim, seed)
                if key not in completed:
                    tasks.append((method, dim, seed, edges, leaves, leaf_meta, depths, EPOCHS))
    return tasks


def numeric(row: dict[str, object], field: str) -> float:
    return float(row[field])


def mean_std(rows: Iterable[dict[str, object]], field: str) -> tuple[float, float]:
    values = [numeric(row, field) for row in rows]
    return float(np.mean(values)), float(np.std(values, ddof=0))


def random_expectations(node_count: int) -> tuple[float, float]:
    candidates = node_count - 1
    expected_map = float(sum(1.0 / rank for rank in range(1, candidates + 1)) / candidates)
    return expected_map, node_count / 2.0


def group_rows(rows: list[dict[str, object]], method: str, dim: int) -> list[dict[str, object]]:
    return [
        row
        for row in rows
        if row["method"] == method and int(row["dim"]) == dim
    ]


def summary_text(
    rows: list[dict[str, object]],
    edges: list[tuple[str, str]],
    leaves: list[str],
    depths: dict[str, int],
) -> str:
    nodes = sorted({node for edge in edges for node in edge})
    random_map, random_rank = random_expectations(len(nodes))
    lines = [
        "KB-TREE EMBEDDING EXPERIMENT V2",
        "",
        "VALIDITY HISTORY",
        "The earlier hyperbolic experiments were invalid because the existing PoincareEmbedder had a gradient bug: its distance was clamped at small arccosh arguments while its gradient remained nonzero.",
        "That existing PoincareEmbedder was used by the earlier hyperbolic experiments. This rerun uses the corrected trainer copied into run_kb_tree_embedding_v2.py; hyperbolic_embeddings.py was not modified.",
        "",
        "TREE",
        f"nodes={len(nodes)}",
        f"edges={len(edges)}",
        f"leaves={len(leaves)}",
        f"depths={sorted(set(depths.values()))}",
        "",
        "FIXED TRAINING SCHEDULE",
        f"methods={METHODS}",
        f"dimensions={DIMENSIONS}",
        f"seeds={SEEDS}",
        f"epochs={EPOCHS}",
        f"negatives={NEGATIVES}",
        f"learning_rate={LEARNING_RATE}",
        f"burn_in_epochs={BURN_IN_EPOCHS}",
        f"burn_in_lr_factor={BURN_IN_LR_FACTOR}",
        f"linear_lr_decay_fraction={LR_DECAY}",
        f"initialization=uniform({INIT_LOW}, {INIT_HIGH})",
        f"gradient_clip={GRADIENT_CLIP}",
        "Poincare uses unclamped 2*asinh distance, Riemannian SGD, and projection into the open unit ball.",
        "Both methods use the corrected negative-sampling logistic loss with simultaneous per-edge gradients; Euclidean uses L2 distance.",
        "",
        "METRIC DEFINITIONS",
        "Edge MAP is mean reciprocal rank for the one-relevant-parent edge query: rank the true parent from the child among all other nodes.",
        "Mean rank uses that same child-to-parent ranking.",
        "Ancestor MAP ranks root, crop, and disease as the three relevant ancestors for each description-line leaf.",
        "Collapse fraction is the fraction of unordered node pairs with distance < 1e-3; Euclidean uses squared L2 distance for this threshold, matching the earlier metric.",
        "",
        "RANDOM BASELINE EXPECTATION",
        f"MAP={random_map:.12f}",
        f"mean_rank={random_rank:.6f} (N/2)",
        "",
        "MEAN +/- POPULATION STD OVER 5 SEEDS",
        "method\tdim\tedge_MAP_mean\tedge_MAP_std\tmean_rank_mean\tmean_rank_std\tancestor_MAP_mean\tancestor_MAP_std\tcollapse_mean\tcollapse_std",
    ]

    aggregate: dict[tuple[str, int], dict[str, float]] = {}
    for method in METHODS:
        for dim in DIMENSIONS:
            selected = group_rows(rows, method, dim)
            if len(selected) != len(SEEDS):
                raise ValueError(f"Expected {len(SEEDS)} rows for {method}/{dim}, found {len(selected)}")
            edge_mean, edge_std = mean_std(selected, "edge_MAP")
            rank_mean, rank_std = mean_std(selected, "mean_rank")
            ancestor_mean, ancestor_std = mean_std(selected, "ancestor_MAP")
            collapse_mean, collapse_std = mean_std(selected, "collapse_fraction")
            aggregate[(method, dim)] = {
                "edge_mean": edge_mean,
                "edge_std": edge_std,
                "rank_mean": rank_mean,
                "rank_std": rank_std,
                "ancestor_mean": ancestor_mean,
                "ancestor_std": ancestor_std,
                "collapse_mean": collapse_mean,
                "collapse_std": collapse_std,
            }
            lines.append(
                f"{method}\t{dim}\t{edge_mean:.12f}\t{edge_std:.12f}\t"
                f"{rank_mean:.12f}\t{rank_std:.12f}\t{ancestor_mean:.12f}\t"
                f"{ancestor_std:.12f}\t{collapse_mean:.12f}\t{collapse_std:.12f}"
            )

    lines.extend([
        "",
        "POINCARE MEAN EMBEDDING NORM BY TREE DEPTH (mean +/- population std over seeds)",
        "dim\tdepth\tmean_norm_mean\tmean_norm_std",
    ])
    for dim in DIMENSIONS:
        depth_values: defaultdict[int, list[float]] = defaultdict(list)
        for row in group_rows(rows, "poincare", dim):
            data = json.loads(str(row.get("poincare_depth_norms_json", "{}")))
            for depth, value in data.items():
                depth_values[int(depth)].append(float(value))
        for depth in sorted(depth_values):
            lines.append(
                f"{dim}\t{depth}\t{np.mean(depth_values[depth]):.12f}\t"
                f"{np.std(depth_values[depth], ddof=0):.12f}"
            )

    lines.extend([
        "",
        "LOSS CHECKPOINTS FOR SEED 0",
        "method\tdim\tloss_1\tloss_100\tloss_500\tloss_last",
    ])
    for method in METHODS:
        for dim in DIMENSIONS:
            selected = [row for row in group_rows(rows, method, dim) if int(row["seed"]) == 0]
            if len(selected) != 1:
                raise ValueError(f"Missing seed-0 loss row for {method}/{dim}")
            row = selected[0]
            lines.append(
                f"{method}\t{dim}\t{row.get('loss_1')}\t{row.get('loss_100')}\t"
                f"{row.get('loss_500')}\t{row.get('loss_last')}"
            )

    lines.extend([
        "",
        "PER-SEED SAME-DIMENSION EDGE-MAP COMPARISON",
        "dim\tseed\tpoincare_MAP\teuclidean_MAP\tP_minus_E",
    ])
    comparison: dict[int, list[float]] = {}
    for dim in DIMENSIONS:
        p_rows = {int(row["seed"]): row for row in group_rows(rows, "poincare", dim)}
        e_rows = {int(row["seed"]): row for row in group_rows(rows, "euclidean", dim)}
        differences: list[float] = []
        for seed in SEEDS:
            p_map = numeric(p_rows[seed], "edge_MAP")
            e_map = numeric(e_rows[seed], "edge_MAP")
            differences.append(p_map - e_map)
            lines.append(f"{dim}\t{seed}\t{p_map:.12f}\t{e_map:.12f}\t{p_map - e_map:.12f}")
        comparison[dim] = differences

    valid_means = all(
        aggregate[(method, dim)]["rank_mean"] < random_rank
        for method in METHODS
        for dim in DIMENSIONS
    )
    lines.extend([
        "",
        "VERDICT",
        f"First validity check (all method/dimension mean ranks < random {random_rank:.6f}): {'PASS' if valid_means else 'FAIL'}",
    ])
    if not valid_means:
        lines.append("INVALID RUN: training failed")
        return "\n".join(lines) + "\n"

    hyperbolic_all = True
    euclidean_all = True
    for dim in DIMENSIONS:
        differences = comparison[dim]
        p = aggregate[("poincare", dim)]
        e = aggregate[("euclidean", dim)]
        p_beats_each = all(value > 0.0 for value in differences)
        e_beats_each = all(value < 0.0 for value in differences)
        hyperbolic_strong = p_beats_each and np.mean(differences) > p["edge_std"] + e["edge_std"]
        euclidean_strong = e_beats_each and abs(np.mean(differences)) > p["edge_std"] + e["edge_std"]
        hyperbolic_all = hyperbolic_all and hyperbolic_strong
        euclidean_all = euclidean_all and euclidean_strong
        lines.append(
            f"dim={dim}: mean(P-E)={np.mean(differences):.12f}; "
            f"std_sum={p['edge_std'] + e['edge_std']:.12f}; "
            f"P_higher_all_5={p_beats_each}; E_higher_all_5={e_beats_each}"
        )
    if hyperbolic_all:
        lines.append("hyperbolic better")
    elif euclidean_all:
        lines.append("Euclidean better")
    else:
        lines.append("no difference")
    return "\n".join(lines) + "\n"


def write_final_results(rows: list[dict[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: (str(row["method"]), int(row["dim"]), int(row["seed"])))
    with FINAL_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)


def run_smoke_test() -> None:
    edges, leaves, leaf_meta = build_tree()
    depths = node_depths(edges)
    started = time.perf_counter()
    embeddings, losses = train_corrected(
        edges, dim=5, seed=0, method="poincare", epochs=SMOKE_EPOCHS
    )
    nodes = sorted(embeddings)
    edge_map, mean_rank = edge_metrics(edges, nodes, embeddings, "poincare")
    elapsed = time.perf_counter() - started
    print("SMOKE TEST PASS")
    print(f"tree_nodes={len(nodes)} tree_edges={len(edges)} leaves={len(leaves)} depths={sorted(set(depths.values()))}")
    print(
        f"fit=poincare dim=5 seed=0 epochs={SMOKE_EPOCHS} "
        f"edge_MAP={edge_map:.6f} mean_rank={mean_rank:.3f} "
        f"loss_1={losses.get(1):.6f} loss_last={losses.get(SMOKE_EPOCHS):.6f} "
        f"seconds={elapsed:.3f}"
    )
    print("No result files were written by the smoke test.")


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

    edges, leaves, leaf_meta = build_tree()
    depths = node_depths(edges)
    ensure_partial_file()
    rows = read_partial_rows()
    completed = {result_key(row) for row in rows}
    tasks = task_list(edges, leaves, leaf_meta, depths, completed)
    print(
        f"tree_nodes={len({node for edge in edges for node in edge})} "
        f"tree_edges={len(edges)} fits_remaining={len(tasks)} workers={args.workers}"
    )

    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_fit_task, task) for task in tasks]
            for future in as_completed(futures):
                row = future.result()
                append_partial_row(row)
                rows.append(row)
                print(
                    f"completed method={row['method']} dim={row['dim']} seed={row['seed']} "
                    f"edge_MAP={float(row['edge_MAP']):.6f} mean_rank={float(row['mean_rank']):.3f} "
                    f"seconds={float(row['seconds']):.1f}",
                    flush=True,
                )

    expected = len(METHODS) * len(DIMENSIONS) * len(SEEDS)
    if len(rows) != expected:
        raise RuntimeError(
            f"Only {len(rows)}/{expected} fits are present; rerun to resume from the partial CSV"
        )
    write_final_results(rows)
    SUMMARY_PATH.write_text(
        summary_text(rows, edges, leaves, depths),
        encoding="utf-8",
    )
    print(f"Wrote {FINAL_PATH}")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
