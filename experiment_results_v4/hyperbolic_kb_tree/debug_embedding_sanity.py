"""Offline validity debug for the KB-tree embedding experiment.

Only synthetic trees are used here. The existing PoincareEmbedder is imported
but not edited. The script writes only debug_summary.txt beside itself.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hyperbolic_embeddings as existing_hyperbolic
from hyperbolic_embeddings import PoincareEmbedder


DIM = 5
TREE_SIZE = 63
STEP2_EPOCHS = 300
STEP2_NEGATIVES = 10
STEP2_LRS = (0.01, 0.05, 0.1)
BURN_IN_EPOCHS = 20
BURN_IN_FACTOR = 0.1
LR_DECAY = 0.7
GRAD_CLIP = 1.0
REPORT_EPOCHS = (1, 50, 100, 200, 300)

# Step 4 is synthetic-only: small initialization, burn-in, 10 negatives, and
# more than 1,000 epochs.
CORRECTED_EPOCHS = 1000
CORRECTED_NEGATIVES = 10
CORRECTED_LR = 0.01
BALL_EPS = 1e-5


def balanced_binary_tree(node_count: int = TREE_SIZE) -> tuple[list[tuple[str, str]], list[str]]:
    """Return a heap-indexed full binary tree with 2**k - 1 nodes."""
    if node_count < 3 or (node_count & (node_count + 1)) != 0:
        raise ValueError("node_count must be a full binary-tree size (2**k - 1)")
    nodes = [f"n{index:02d}" for index in range(node_count)]
    edges = [(nodes[(index - 1) // 2], nodes[index]) for index in range(1, node_count)]
    return edges, nodes


def edge_reconstruction_metrics(
    nodes: list[str],
    edges: list[tuple[str, str]],
    distance: Callable[[str, str], float],
) -> tuple[float, float]:
    """Return the experiment's edge score and mean rank.

    For each directed edge parent -> child, rank the true parent among all
    nodes except the query child. There is one relevant answer per query, so
    mean reciprocal rank is numerically the same as MAP for this edge task.
    Ties are deterministic by node id.
    """
    reciprocal_ranks: list[float] = []
    ranks: list[int] = []
    for parent, child in edges:
        candidates = [node for node in nodes if node != child]
        ranking = sorted(candidates, key=lambda node: (distance(child, node), node))
        rank = ranking.index(parent) + 1
        ranks.append(rank)
        reciprocal_ranks.append(1.0 / rank)
    return float(np.mean(reciprocal_ranks)), float(np.mean(ranks))


def stable_poincare_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Numerically stable Poincare distance without a distance floor."""
    first_sq = float(np.dot(first, first))
    second_sq = float(np.dot(second, second))
    delta_sq = float(np.dot(first - second, first - second))
    denominator = max((1.0 - first_sq) * (1.0 - second_sq), 1e-15)
    return float(2.0 * np.arcsinh(math.sqrt(delta_sq / denominator)))


def stable_poincare_distance_grad(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Euclidean derivative of the stable Poincare distance."""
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


def _project_to_ball(point: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(point))
    if norm >= 1.0 - BALL_EPS:
        return point * ((1.0 - BALL_EPS) / max(norm, 1e-15))
    return point


def _riemannian_gradient(point: np.ndarray, euclidean_gradient: np.ndarray) -> np.ndarray:
    factor = ((1.0 - float(np.dot(point, point))) ** 2) / 4.0
    return factor * euclidean_gradient


def _clip_gradient(gradient: np.ndarray, maximum: float = 10.0) -> np.ndarray:
    norm = float(np.linalg.norm(gradient))
    if norm > maximum:
        return gradient * (maximum / norm)
    return gradient


def _softplus(value: float) -> float:
    return float(max(value, 0.0) + math.log1p(math.exp(-abs(value))))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(value, 700.0)))
    exponential = math.exp(max(value, -700.0))
    return exponential / (1.0 + exponential)


def _scheduled_lr(epoch_zero_based: int, base_lr: float, epochs: int) -> float:
    if epoch_zero_based < BURN_IN_EPOCHS:
        return base_lr * BURN_IN_FACTOR
    progress = (epoch_zero_based - BURN_IN_EPOCHS) / max(1, epochs - BURN_IN_EPOCHS)
    return base_lr * (1.0 - LR_DECAY * progress)


def _mean_norm(embeddings: dict[str, np.ndarray]) -> float:
    return float(np.mean([np.linalg.norm(value) for value in embeddings.values()]))


def _max_norm(embeddings: dict[str, np.ndarray]) -> float:
    return max(float(np.linalg.norm(value)) for value in embeddings.values())


def _perfect_tree_embeddings(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    """Give every edge a distinct axis and make deeper edges longer."""
    vectors = {nodes[0]: np.zeros(len(edges), dtype=np.float64)}
    edge_axis = {edge: axis for axis, edge in enumerate(edges)}
    depth = {nodes[0]: 0}
    for parent, child in edges:
        depth[child] = depth[parent] + 1
        vector = vectors[parent].copy()
        vector[edge_axis[(parent, child)]] = float(depth[child] + 1)
        vectors[child] = vector
    return vectors


def _finite_difference_gradient_error(
    distance: Callable[[np.ndarray, np.ndarray], float],
    analytic_gradient: Callable[[np.ndarray, np.ndarray], np.ndarray],
    scale: float,
) -> float:
    first = np.asarray([0.13, -0.08, 0.04, 0.03, 0.01]) * scale
    second = np.asarray([-0.07, 0.11, 0.02, -0.04, 0.09]) * scale
    analytic = analytic_gradient(first, second)
    step = 1e-7
    numeric = np.empty_like(first)
    for index in range(first.size):
        offset = np.zeros_like(first)
        offset[index] = step
        numeric[index] = (
            distance(first + offset, second) - distance(first - offset, second)
        ) / (2.0 * step)
    return float(
        np.linalg.norm(analytic - numeric)
        / max(np.linalg.norm(analytic), 1e-12)
    )


def run_metric_sanity() -> tuple[list[str], bool]:
    lines = ["STEP 1 - METRIC SANITY"]

    hand_nodes = ["root", "branch", "leaf"]
    hand_edges = [("root", "branch"), ("branch", "leaf")]
    hand_vectors = {
        "root": np.array([0.0, 0.0]),
        "branch": np.array([1.0, 0.0]),
        "leaf": np.array([3.0, 0.0]),
    }
    hand_map, hand_rank = edge_reconstruction_metrics(
        hand_nodes,
        hand_edges,
        lambda first, second: float(np.linalg.norm(hand_vectors[first] - hand_vectors[second])),
    )
    lines.append(
        f"Hand-made 3-node tree: MAP={hand_map:.6f}, mean_rank={hand_rank:.6f} "
        "(expected 1, 1)"
    )

    perfect_edges, perfect_nodes = balanced_binary_tree(7)
    perfect_vectors = _perfect_tree_embeddings(perfect_nodes, perfect_edges)
    perfect_map, perfect_rank = edge_reconstruction_metrics(
        perfect_nodes,
        perfect_edges,
        lambda first, second: float(
            np.linalg.norm(perfect_vectors[first] - perfect_vectors[second])
        ),
    )
    lines.append(
        f"Known-perfect 7-node embeddings: MAP={perfect_map:.6f}, "
        f"mean_rank={perfect_rank:.6f} (expected near 1)"
    )

    random_edges, random_nodes = balanced_binary_tree(TREE_SIZE)
    random_maps: list[float] = []
    random_ranks: list[float] = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        vectors = {node: rng.normal(size=DIM) for node in random_nodes}
        score, mean_rank = edge_reconstruction_metrics(
            random_nodes,
            random_edges,
            lambda first, second, vectors=vectors: float(
                np.linalg.norm(vectors[first] - vectors[second])
            ),
        )
        random_maps.append(score)
        random_ranks.append(mean_rank)
    random_map = float(np.mean(random_maps))
    random_rank = float(np.mean(random_ranks))
    expected_rank = TREE_SIZE / 2.0
    lines.append(
        f"Random embeddings (200 seeds, N={TREE_SIZE}): MAP={random_map:.6f}, "
        f"mean_rank={random_rank:.6f}, expected mean_rank={expected_rank:.6f}"
    )

    passed = (
        abs(hand_map - 1.0) < 1e-12
        and abs(hand_rank - 1.0) < 1e-12
        and perfect_map >= 0.99
        and perfect_rank <= 1.1
        and abs(random_rank - expected_rank) <= 1.0
    )
    lines.append(f"Metric sanity gate: {'PASS' if passed else 'FAIL'}")
    return lines, passed


class _TraceRng:
    """Proxy that records initialization values and exact epoch boundaries."""

    def __init__(self, generator: np.random.Generator, on_uniform, on_shuffle):
        self.generator = generator
        self.on_uniform = on_uniform
        self.on_shuffle = on_shuffle

    def uniform(self, *args, **kwargs):
        value = self.generator.uniform(*args, **kwargs)
        self.on_uniform(value)
        return value

    def choice(self, *args, **kwargs):
        return self.generator.choice(*args, **kwargs)

    def shuffle(self, *args, **kwargs):
        self.on_shuffle()
        return self.generator.shuffle(*args, **kwargs)


@dataclass
class _Run:
    method: str
    lr: float
    embeddings: dict[str, np.ndarray]
    nodes: list[str]
    map_score: float
    mean_rank: float
    start_norm: float
    end_norm: float
    init_min: float
    init_max: float
    inside_ball: str
    losses: dict[int, float]
    max_norm: float | None = None


def _fit_existing_poincare(edges: list[tuple[str, str]], lr: float) -> _Run:
    """Run the unchanged PoincareEmbedder and trace its per-epoch loss."""
    embedder = PoincareEmbedder(dim=DIM, seed=0)
    initial_values: list[float] = []
    recorded_distances: list[float] = []
    losses: dict[int, float] = {}
    epoch_number = 0

    def on_uniform(value) -> None:
        initial_values.extend(np.asarray(value, dtype=np.float64).reshape(-1).tolist())

    def finish_epoch() -> None:
        nonlocal recorded_distances
        expected = len(edges) * (STEP2_NEGATIVES + 1)
        if len(recorded_distances) != expected:
            raise RuntimeError(
                f"Poincare trace expected {expected} distances, "
                f"observed {len(recorded_distances)}"
            )
        epoch_losses = []
        for start in range(0, expected, STEP2_NEGATIVES + 1):
            distances = np.asarray(
                recorded_distances[start : start + STEP2_NEGATIVES + 1],
                dtype=np.float64,
            )
            logits = -distances
            logits -= float(np.max(logits))
            probabilities = np.exp(logits)
            probabilities /= float(np.sum(probabilities))
            epoch_losses.append(float(-np.log(probabilities[0] + 1e-15)))
        losses[epoch_number] = float(np.mean(epoch_losses))
        recorded_distances = []

    def on_shuffle() -> None:
        nonlocal epoch_number
        if epoch_number:
            finish_epoch()
        epoch_number += 1

    original_distance = existing_hyperbolic.poincare_distance

    def traced_distance(first: np.ndarray, second: np.ndarray) -> float:
        value = original_distance(first, second)
        recorded_distances.append(value)
        return value

    embedder.rng = _TraceRng(embedder.rng, on_uniform, on_shuffle)
    existing_hyperbolic.poincare_distance = traced_distance
    try:
        embedder.fit(
            list(edges),
            epochs=STEP2_EPOCHS,
            lr=lr,
            burn_in_epochs=BURN_IN_EPOCHS,
            burn_in_lr_factor=BURN_IN_FACTOR,
            n_negatives=STEP2_NEGATIVES,
            grad_clip=GRAD_CLIP,
            verbose=False,
        )
        finish_epoch()
    finally:
        existing_hyperbolic.poincare_distance = original_distance

    initial = np.asarray(initial_values, dtype=np.float64)
    map_score, mean_rank = edge_reconstruction_metrics(
        embedder.nodes,
        edges,
        lambda first, second: original_distance(
            embedder.embeddings[first], embedder.embeddings[second]
        ),
    )
    max_norm = _max_norm(embedder.embeddings)
    return _Run(
        method="Poincare existing",
        lr=lr,
        embeddings=embedder.embeddings,
        nodes=embedder.nodes,
        map_score=map_score,
        mean_rank=mean_rank,
        start_norm=float(np.mean([np.linalg.norm(value) for value in initial.reshape(-1, DIM)])),
        end_norm=_mean_norm(embedder.embeddings),
        init_min=float(initial.min()),
        init_max=float(initial.max()),
        inside_ball=str(
            max_norm < 1.0
            and all(np.all(np.isfinite(value)) for value in embedder.embeddings.values())
        ),
        losses=losses,
        max_norm=max_norm,
    )


class _EarlierEuclideanEmbedder:
    """The earlier baseline: squared-L2 sampled softmax SGD."""

    def __init__(self, edges: list[tuple[str, str]], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.edges = list(edges)
        self.nodes = sorted({node for edge in edges for node in edge})
        self.embeddings = {
            node: self.rng.uniform(-1e-3, 1e-3, size=DIM)
            for node in self.nodes
        }
        values = np.concatenate(list(self.embeddings.values()))
        self.init_min = float(values.min())
        self.init_max = float(values.max())
        self.start_norm = _mean_norm(self.embeddings)
        self.losses: dict[int, float] = {}

    def fit(self, lr: float) -> None:
        for epoch in range(STEP2_EPOCHS):
            current_lr = _scheduled_lr(epoch, lr, STEP2_EPOCHS)
            self.rng.shuffle(self.edges)
            epoch_losses: list[float] = []
            for parent, child in self.edges:
                negatives = self._sample_negatives(parent, child, STEP2_NEGATIVES)
                candidates = [child] + negatives
                parent_vector = self.embeddings[parent]
                distances = np.asarray(
                    [
                        np.dot(parent_vector - self.embeddings[node], parent_vector - self.embeddings[node])
                        for node in candidates
                    ],
                    dtype=np.float64,
                )
                logits = -distances
                logits -= float(np.max(logits))
                probabilities = np.exp(logits)
                probabilities /= float(np.sum(probabilities))
                epoch_losses.append(float(-np.log(probabilities[0] + 1e-15)))
                parent_gradient = np.zeros(DIM, dtype=np.float64)
                for position, node in enumerate(candidates):
                    target = 1.0 if position == 0 else 0.0
                    d_loss_d_distance = probabilities[position] - target
                    vector = self.embeddings[node]
                    grad_parent = d_loss_d_distance * 2.0 * (parent_vector - vector)
                    grad_vector = d_loss_d_distance * 2.0 * (vector - parent_vector)
                    grad_parent = _clip_gradient(grad_parent, GRAD_CLIP)
                    grad_vector = _clip_gradient(grad_vector, GRAD_CLIP)
                    self.embeddings[node] = vector - current_lr * grad_vector
                    parent_gradient += grad_parent
                self.embeddings[parent] = parent_vector - current_lr * parent_gradient
            self.losses[epoch + 1] = float(np.mean(epoch_losses))

    def _sample_negatives(self, parent: str, child: str, count: int) -> list[str]:
        pool = [node for node in self.nodes if node != parent and node != child]
        indices = self.rng.choice(len(pool), size=count, replace=False)
        return [pool[int(index)] for index in indices]


def _fit_earlier_euclidean(edges: list[tuple[str, str]], lr: float) -> _Run:
    embedder = _EarlierEuclideanEmbedder(edges, seed=0)
    embedder.fit(lr)
    map_score, mean_rank = edge_reconstruction_metrics(
        embedder.nodes,
        edges,
        lambda first, second: float(
            np.dot(
                embedder.embeddings[first] - embedder.embeddings[second],
                embedder.embeddings[first] - embedder.embeddings[second],
            )
        ),
    )
    return _Run(
        method="Euclidean earlier",
        lr=lr,
        embeddings=embedder.embeddings,
        nodes=embedder.nodes,
        map_score=map_score,
        mean_rank=mean_rank,
        start_norm=embedder.start_norm,
        end_norm=_mean_norm(embedder.embeddings),
        init_min=embedder.init_min,
        init_max=embedder.init_max,
        inside_ball="n/a",
        losses=embedder.losses,
    )


def render_step2(lines: list[str], edges: list[tuple[str, str]]) -> list[_Run]:
    lines.extend(
        [
            "",
            "STEP 2 - EXISTING TRAINERS",
            "balanced binary tree: 63 nodes, 62 edges; dim=5; seed=0; epochs=300; negatives=10",
            "initialization U[-1e-3, 1e-3]; burn-in=20 epochs at lr/10; then linear 30% LR decay",
            "method\tlr\tMAP\tmean_rank\tmean_norm_start\tmean_norm_end\tinside_ball\tinit_min\tinit_max\tmax_norm\tloss_1\tloss_50\tloss_100\tloss_200\tloss_300",
        ]
    )
    runs: list[_Run] = []
    for lr in STEP2_LRS:
        runs.append(_fit_existing_poincare(edges, lr))
        runs.append(_fit_earlier_euclidean(edges, lr))
    for run in runs:
        losses = "\t".join(f"{run.losses[epoch]:.6f}" for epoch in REPORT_EPOCHS)
        max_norm = "n/a" if run.max_norm is None else f"{run.max_norm:.6g}"
        lines.append(
            f"{run.method}\t{run.lr:.2f}\t{run.map_score:.6f}\t{run.mean_rank:.3f}\t"
            f"{run.start_norm:.7g}\t{run.end_norm:.7g}\t{run.inside_ball}\t"
            f"{run.init_min:.7g}\t{run.init_max:.7g}\t{max_norm}\t{losses}"
        )
    return runs


def _fit_corrected_standard(edges: list[tuple[str, str]], geometry: str) -> _Run:
    """Nickel-Kiela-style negative-sampling SGD with Riemannian updates."""
    rng = np.random.default_rng(0)
    nodes = sorted({node for edge in edges for node in edge})
    embeddings = {
        node: rng.uniform(-1e-3, 1e-3, size=DIM).astype(np.float64)
        for node in nodes
    }
    initial_norm = _mean_norm(embeddings)
    work_edges = list(edges)
    losses: dict[int, float] = {}

    for epoch in range(CORRECTED_EPOCHS):
        current_lr = _scheduled_lr(epoch, CORRECTED_LR, CORRECTED_EPOCHS)
        rng.shuffle(work_edges)
        epoch_losses: list[float] = []
        for parent, child in work_edges:
            negative_pool = [node for node in nodes if node != parent and node != child]
            indices = rng.choice(
                len(negative_pool),
                size=CORRECTED_NEGATIVES,
                replace=False,
            )
            negatives = [negative_pool[int(index)] for index in indices]

            parent_vector = embeddings[parent]
            child_vector = embeddings[child]
            parent_gradient = np.zeros(DIM, dtype=np.float64)

            if geometry == "poincare":
                positive_distance = stable_poincare_distance(parent_vector, child_vector)
                positive_coefficient = _sigmoid(positive_distance)
                child_gradient = positive_coefficient * stable_poincare_distance_grad(
                    child_vector, parent_vector
                )
                parent_gradient += positive_coefficient * stable_poincare_distance_grad(
                    parent_vector, child_vector
                )
            else:
                delta = parent_vector - child_vector
                positive_distance = float(np.linalg.norm(delta))
                positive_coefficient = _sigmoid(positive_distance)
                direction = delta / max(positive_distance, 1e-12)
                child_gradient = -positive_coefficient * direction
                parent_gradient += positive_coefficient * direction

            loss = _softplus(positive_distance)
            negative_updates: list[tuple[str, np.ndarray]] = []
            for negative in negatives:
                negative_vector = embeddings[negative]
                if geometry == "poincare":
                    negative_distance = stable_poincare_distance(parent_vector, negative_vector)
                    coefficient = -_sigmoid(-negative_distance)
                    negative_gradient = coefficient * stable_poincare_distance_grad(
                        negative_vector, parent_vector
                    )
                    parent_gradient += coefficient * stable_poincare_distance_grad(
                        parent_vector, negative_vector
                    )
                else:
                    delta = parent_vector - negative_vector
                    negative_distance = float(np.linalg.norm(delta))
                    coefficient = -_sigmoid(-negative_distance)
                    direction = delta / max(negative_distance, 1e-12)
                    negative_gradient = -coefficient * direction
                    parent_gradient += coefficient * direction
                negative_updates.append((negative, negative_gradient))
                loss += _softplus(-negative_distance)

            parent_gradient = _clip_gradient(parent_gradient)
            child_gradient = _clip_gradient(child_gradient)
            negative_updates = [
                (node, _clip_gradient(gradient))
                for node, gradient in negative_updates
            ]

            if geometry == "poincare":
                parent_step = _riemannian_gradient(parent_vector, parent_gradient)
                child_step = _riemannian_gradient(child_vector, child_gradient)
                embeddings[parent] = _project_to_ball(parent_vector - current_lr * parent_step)
                embeddings[child] = _project_to_ball(child_vector - current_lr * child_step)
                for node, gradient in negative_updates:
                    vector = embeddings[node]
                    embeddings[node] = _project_to_ball(
                        vector - current_lr * _riemannian_gradient(vector, gradient)
                    )
            else:
                embeddings[parent] = parent_vector - current_lr * parent_gradient
                embeddings[child] = child_vector - current_lr * child_gradient
                for node, gradient in negative_updates:
                    embeddings[node] = embeddings[node] - current_lr * gradient
            epoch_losses.append(loss)
        losses[epoch + 1] = float(np.mean(epoch_losses))

    if geometry == "poincare":
        distance = lambda first, second: stable_poincare_distance(
            embeddings[first], embeddings[second]
        )
    else:
        distance = lambda first, second: float(
            np.linalg.norm(embeddings[first] - embeddings[second])
        )
    map_score, mean_rank = edge_reconstruction_metrics(nodes, edges, distance)
    max_norm = _max_norm(embeddings)
    return _Run(
        method=f"{geometry.title()} corrected",
        lr=CORRECTED_LR,
        embeddings=embeddings,
        nodes=nodes,
        map_score=map_score,
        mean_rank=mean_rank,
        start_norm=initial_norm,
        end_norm=_mean_norm(embeddings),
        init_min=-1e-3,
        init_max=1e-3,
        inside_ball=str(geometry != "poincare" or max_norm < 1.0),
        losses=losses,
        max_norm=max_norm,
    )


def render_step4(lines: list[str], edges: list[tuple[str, str]]) -> bool:
    lines.extend(
        [
            "",
            "STEP 4 - CORRECTED STANDARD TRAINER (SYNTHETIC TREE ONLY)",
            f"dim=5; seed=0; lr={CORRECTED_LR}; epochs={CORRECTED_EPOCHS}; negatives={CORRECTED_NEGATIVES}; "
            "init=U[-1e-3,1e-3]; burn-in=20 at lr/10; then linear 30% decay",
            "Loss: softplus(distance_positive) + sum(softplus(-distance_negative)); simultaneous gradients per edge.",
            "Poincare: unclamped 2*asinh distance, Riemannian SGD, projection into the open unit ball.",
            "Euclidean: matched L2-distance logistic baseline with the same schedule.",
            "method\tMAP\tmean_rank\tmean_norm_start\tmean_norm_end\tmax_norm\tinside_ball\tloss_1\tloss_50\tloss_100\tloss_200\tloss_300\tloss_1000",
        ]
    )
    runs = [
        _fit_corrected_standard(edges, "poincare"),
        _fit_corrected_standard(edges, "euclidean"),
    ]
    for run in runs:
        losses = "\t".join(
            f"{run.losses[epoch]:.6f}"
            for epoch in (1, 50, 100, 200, 300, CORRECTED_EPOCHS)
        )
        lines.append(
            f"{run.method}\t{run.map_score:.6f}\t{run.mean_rank:.3f}\t"
            f"{run.start_norm:.7g}\t{run.end_norm:.7g}\t{run.max_norm:.7g}\t"
            f"{run.inside_ball}\t{losses}"
        )
    passed = all(run.map_score >= 0.5 for run in runs)
    lines.append(f"Step 4 pass criterion (both MAP >= 0.5): {'PASS' if passed else 'FAIL'}")
    return passed


def _existing_gradient_floor_error() -> float:
    return _finite_difference_gradient_error(
        existing_hyperbolic.poincare_distance,
        existing_hyperbolic.poincare_distance_grad,
        1e-3,
    )


def main() -> None:
    lines = [
        "KB-TREE EMBEDDING VALIDITY DEBUG",
        "Synthetic trees only. No KB, images, validation split, model, app, or network used.",
    ]
    metric_lines, metric_passed = run_metric_sanity()
    lines.extend(["", *metric_lines])
    if not metric_passed:
        lines.extend(["", "STOP: metric sanity failed; training was not run."])
        _write_report(lines)
        raise SystemExit(1)

    edges, nodes = balanced_binary_tree(TREE_SIZE)
    lines.extend(["", f"Training tree: balanced binary, nodes={len(nodes)}, edges={len(edges)}."])
    step2_runs = render_step2(lines, edges)

    floor_error = _existing_gradient_floor_error()
    all_maps_weak = all(run.map_score < 0.5 for run in step2_runs)
    any_loss_increased = any(
        run.losses[REPORT_EPOCHS[-1]] > run.losses[REPORT_EPOCHS[0]] + 1e-4
        for run in step2_runs
    )
    lines.extend(
        [
            "",
            "STEP 3 - DIAGNOSIS",
            "Metric bug: NO. Step 1 passed: perfect embeddings give MAP 1 and random mean rank matches N/2.",
            f"Existing Poincare distance/gradient finite-difference relative error at initialization scale 1e-3: {floor_error:.6f}.",
            "Training bug: YES. The existing Poincare distance clamps arccosh at 1+1e-5, but its gradient is nonzero there; the implemented distance and gradient therefore disagree at the requested initialization scale.",
            "The sampled-softmax sign is not the bug: d(loss)/d(distance) = probability - target, as used by the existing loop.",
            f"The 300-epoch reproduction has all MAP values below 0.5={all_maps_weak} and at least one loss increase from epoch 1 to 300={any_loss_increased}.",
            "Secondary factor: 300 epochs and 10 negatives are weak for this 63-node reconstruction task; the corrected synthetic-only run uses 1000 epochs with the same 10-negative budget.",
            "Category: training bug, with insufficient training budget as a secondary weakness. No real KB tree was tuned.",
        ]
    )

    corrected_passed = render_step4(lines, edges)
    lines.extend(
        [
            "",
            "FINAL",
            "Metric sanity: PASS",
            f"Step 2 existing-trainer reproduction: {'WEAK/INVALID' if all_maps_weak else 'NOT uniformly weak'}",
            f"Corrected synthetic-tree pass: {'PASS' if corrected_passed else 'FAIL'}",
        ]
    )
    _write_report(lines)


def _write_report(lines: list[str]) -> None:
    content = "\n".join(lines) + "\n"
    destination = Path(__file__).resolve().with_name("debug_summary.txt")
    destination.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
