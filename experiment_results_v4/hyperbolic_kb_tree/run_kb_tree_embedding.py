"""KB-only reconstruction test: Poincare versus Euclidean embeddings.

This script is intentionally self-contained for the experiment.  It reads only
Full_KB_Dataset.csv and imports the existing PoincareEmbedder without editing
the application or embedding implementation.
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
KB_PATH = ROOT / "Full_KB_Dataset.csv"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperbolic_embeddings import PoincareEmbedder, poincare_distance

DIMENSIONS = (5, 10)
LR_GRID = (0.01, 0.05, 0.1)
SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 300
NEGATIVES = 10  # PoincareEmbedder.fit default
BURN_IN_EPOCHS = 20
BURN_IN_LR_FACTOR = 0.1
GRAD_CLIP = 1.0
COLLAPSE_THRESHOLD = 1e-3


def nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def build_tree() -> tuple[list[tuple[str, str]], list[str], dict[str, tuple[str, str, str]]]:
    """Build the requested root/crop/disease/feature/line tree.

    Feature nodes are created for every KB row, including the one row whose
    Description is empty.  Leaf nodes are created only for non-empty lines.
    The returned leaf metadata maps leaf id to (disease, crop, feature).
    """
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


def learning_rate_for_epoch(epoch: int, lr: float) -> float:
    if epoch < BURN_IN_EPOCHS:
        return lr * BURN_IN_LR_FACTOR
    progress = (epoch - BURN_IN_EPOCHS) / max(1, EPOCHS - BURN_IN_EPOCHS)
    return lr * (1.0 - 0.7 * progress)


def clip_gradient(gradient: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(gradient)
    if norm > GRAD_CLIP:
        return gradient * (GRAD_CLIP / norm)
    return gradient


class EuclideanEmbedder:
    """Euclidean analogue of PoincareEmbedder's sampled softmax SGD loop."""

    def __init__(self, dim: int, seed: int):
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self.nodes: list[str] = []
        self.edges: list[tuple[str, str]] = []
        self.embeddings: dict[str, np.ndarray] = {}

    def fit(self, edges: list[tuple[str, str]], lr: float) -> None:
        self.edges = list(edges)
        self.nodes = sorted({node for edge in self.edges for node in edge})
        for node in self.nodes:
            self.embeddings[node] = self.rng.uniform(
                -1e-3, 1e-3, size=self.dim
            )

        for epoch in range(EPOCHS):
            current_lr = learning_rate_for_epoch(epoch, lr)
            self.rng.shuffle(self.edges)
            for parent, child in self.edges:
                negatives = self._sample_negatives(parent, child, NEGATIVES)
                candidates = [child] + negatives
                u = self.embeddings[parent]
                distances = np.array(
                    [np.sum((u - self.embeddings[node]) ** 2) for node in candidates],
                    dtype=np.float64,
                )
                # Stable softmax over negative squared distances.  This is
                # algebraically the same loss as the Poincare loop, while
                # avoiding underflow when squared Euclidean distances are
                # positive and large.
                shifted = -(distances - distances.min())
                exp_neg_distance = np.exp(np.clip(shifted, -745.0, 0.0))
                probabilities = exp_neg_distance / exp_neg_distance.sum()

                grad_u_total = np.zeros(self.dim, dtype=np.float64)
                for position, node in enumerate(candidates):
                    target_probability = 1.0 if position == 0 else 0.0
                    d_loss_d_distance = probabilities[position] - target_probability
                    v = self.embeddings[node]

                    grad_u = d_loss_d_distance * 2.0 * (u - v)
                    grad_v = d_loss_d_distance * 2.0 * (v - u)
                    grad_u = clip_gradient(grad_u)
                    grad_v = clip_gradient(grad_v)

                    self.embeddings[node] = v - current_lr * grad_v
                    grad_u_total += grad_u

                self.embeddings[parent] = u - current_lr * grad_u_total

    def _sample_negatives(self, parent: str, true_child: str, count: int) -> list[str]:
        candidates = [
            node for node in self.nodes if node != parent and node != true_child
        ]
        if len(candidates) <= count:
            return candidates
        indices = self.rng.choice(len(candidates), size=count, replace=False)
        return [candidates[index] for index in indices]

    def distance(self, node_a: str, node_b: str) -> float:
        difference = self.embeddings[node_a] - self.embeddings[node_b]
        return float(np.sum(difference * difference))


def rank_nodes(
    query: str, nodes: list[str], distance_function
) -> list[str]:
    candidates = [node for node in nodes if node != query]
    return sorted(
        candidates,
        key=lambda node: (distance_function(query, node), node),
    )


def edge_metrics(embedder, edges: list[tuple[str, str]]) -> tuple[float, float]:
    nodes = embedder.nodes
    reciprocal_ranks: list[float] = []
    ranks: list[int] = []
    for parent, child in edges:
        ranking = rank_nodes(child, nodes, embedder.distance)
        rank = ranking.index(parent) + 1
        ranks.append(rank)
        reciprocal_ranks.append(1.0 / rank)
    return float(np.mean(reciprocal_ranks)), float(np.mean(ranks))


def ancestor_metrics(
    embedder,
    leaves: list[str],
    leaf_meta: dict[str, tuple[str, str, str]],
) -> float:
    """MAP for the requested disease, crop, and root ancestors."""
    scores: list[float] = []
    for leaf in leaves:
        crop, disease, _feature = leaf_meta[leaf]
        relevant = {
            "root",
            f"crop|{crop}",
            f"crop|{crop}|disease|{disease}",
        }
        ranking = rank_nodes(leaf, embedder.nodes, embedder.distance)
        hits = 0
        precision_sum = 0.0
        for rank, node in enumerate(ranking, start=1):
            if node in relevant:
                hits += 1
                precision_sum += hits / rank
        scores.append(precision_sum / len(relevant))
    return float(np.mean(scores))


def collapse_fraction(embedder, method: str) -> float:
    nodes = embedder.nodes
    vectors = np.asarray([embedder.embeddings[node] for node in nodes])
    total = len(nodes) * (len(nodes) - 1) // 2
    collapsed = 0
    for start in range(len(nodes) - 1):
        differences = vectors[start + 1 :] - vectors[start]
        if method == "poincare":
            sq_u = float(np.sum(vectors[start] * vectors[start]))
            sq_v = np.sum(differences * 0.0 + vectors[start + 1 :] ** 2, axis=1)
            sq_diff = np.sum(differences * differences, axis=1)
            denominator = np.maximum(
                (1.0 - sq_u) * (1.0 - sq_v), 1e-5
            )
            argument = 1.0 + 2.0 * sq_diff / denominator
            distances = np.arccosh(np.maximum(argument, 1.0 + 1e-5))
        else:
            distances = np.sum(differences * differences, axis=1)
        collapsed += int(np.count_nonzero(distances < COLLAPSE_THRESHOLD))
    return float(collapsed / total)


def fit_one(
    method: str,
    dim: int,
    lr: float,
    seed: int,
    edges: list[tuple[str, str]],
    leaves: list[str],
    leaf_meta: dict[str, tuple[str, str, str]],
) -> dict[str, object]:
    if method == "poincare":
        embedder = PoincareEmbedder(dim=dim, seed=seed)
        embedder.fit(
            list(edges),
            epochs=EPOCHS,
            lr=lr,
            burn_in_epochs=BURN_IN_EPOCHS,
            burn_in_lr_factor=BURN_IN_LR_FACTOR,
            n_negatives=NEGATIVES,
            grad_clip=GRAD_CLIP,
            verbose=False,
        )
    else:
        embedder = EuclideanEmbedder(dim=dim, seed=seed)
        embedder.fit(list(edges), lr=lr)

    reconstruction_map, mean_rank = edge_metrics(embedder, edges)
    ancestor_map = ancestor_metrics(embedder, leaves, leaf_meta)
    collapse = collapse_fraction(embedder, method)
    return {
        "method": method,
        "dimension": dim,
        "lr": lr,
        "seed": seed,
        "reconstruction_map": reconstruction_map,
        "mean_rank": mean_rank,
        "ancestor_map": ancestor_map,
        "collapse_fraction": collapse,
    }


def grouped(rows: list[dict[str, object]], method: str, dim: int, lr: float):
    return [
        row
        for row in rows
        if row["method"] == method
        and row["dimension"] == dim
        and row["lr"] == lr
    ]


def mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=0))


def choose_best(rows: list[dict[str, object]]) -> dict[tuple[str, int], float]:
    best: dict[tuple[str, int], float] = {}
    for method in ("poincare", "euclidean"):
        for dim in DIMENSIONS:
            candidates = []
            for lr in LR_GRID:
                current = grouped(rows, method, dim, lr)
                score = float(np.mean([row["reconstruction_map"] for row in current]))
                candidates.append((score, -lr, lr))
            best[(method, dim)] = max(candidates)[2]
    return best


def summary_text(
    edges: list[tuple[str, str]],
    leaves: list[str],
    rows: list[dict[str, object]],
    best: dict[tuple[str, int], float],
) -> tuple[str, str]:
    nodes = sorted({node for edge in edges for node in edge})
    root_count = 1
    crop_count = len([node for node in nodes if node.startswith("crop|") and "|disease|" not in node])
    disease_count = len([node for node in nodes if "|disease|" in node and "|feature|" not in node])
    feature_count = len([node for node in nodes if "|feature|" in node and "|line|" not in node])
    leaf_count = len(leaves)

    lines = [
        "Euclidean vs Poincare embedding of the existing KB tree",
        "Read-only KB input; no app files changed.",
        "",
        "TREE",
        f"root_nodes={root_count}",
        f"crop_nodes={crop_count}",
        f"disease_nodes={disease_count}",
        f"feature_category_nodes={feature_count}",
        f"description_line_leaf_nodes={leaf_count}",
        f"total_nodes={len(nodes)}",
        f"total_edges={len(edges)}",
        "Feature-category nodes include the KB row with an empty Description; leaf nodes include only non-empty lines.",
        "",
        "METHOD",
        "Poincare: imported PoincareEmbedder from hyperbolic_embeddings.py.",
        "Euclidean: new-script analogue using squared Euclidean distance, the same sampled softmax SGD loop, negative sampling, burn-in, decay, clipping, epochs, and seeds.",
        "Poincare and Euclidean use the same initial uniform range and RNG sequence per seed.",
        f"dimensions={DIMENSIONS}; lr_grid={LR_GRID}; epochs={EPOCHS}; negatives={NEGATIVES}; seeds={SEEDS}",
        "Best learning rate is selected by mean edge-reconstruction MAP over the five seeds; selection is on these same tree edges.",
        "",
        "METRIC DEFINITIONS",
        "Edge reconstruction MAP is mean reciprocal rank of the true parent among all nodes ranked from the child; the child itself is excluded.",
        "Mean rank uses the same ranking and excludes the child.",
        "Ancestor MAP uses the requested relevant ancestors: disease, crop, and root; the feature-category parent is treated as a non-relevant distractor.",
        "Collapse fraction is the fraction of unordered node pairs with method distance < 1e-3; Euclidean uses squared Euclidean distance, matching its loss.",
        "",
        "BEST SETTINGS: MEAN +/- POPULATION STD OVER 5 SEEDS",
        "method\tdimension\tbest_lr\tedge_MAP_mean\tedge_MAP_std\tmean_rank_mean\tmean_rank_std\tancestor_MAP_mean\tancestor_MAP_std\tcollapse_mean\tcollapse_std",
    ]

    best_rows = []
    for method in ("poincare", "euclidean"):
        for dim in DIMENSIONS:
            lr = best[(method, dim)]
            selected = grouped(rows, method, dim, lr)
            edge_mean, edge_std = mean_std([row["reconstruction_map"] for row in selected])
            rank_mean, rank_std = mean_std([row["mean_rank"] for row in selected])
            ancestor_mean, ancestor_std = mean_std([row["ancestor_map"] for row in selected])
            collapse_mean, collapse_std = mean_std([row["collapse_fraction"] for row in selected])
            best_rows.append(
                {
                    "method": method,
                    "dimension": dim,
                    "best_lr": lr,
                    "edge_map_mean": edge_mean,
                    "edge_map_std": edge_std,
                    "mean_rank_mean": rank_mean,
                    "mean_rank_std": rank_std,
                    "ancestor_map_mean": ancestor_mean,
                    "ancestor_map_std": ancestor_std,
                    "collapse_mean": collapse_mean,
                    "collapse_std": collapse_std,
                }
            )
            lines.append(
                "\t".join(
                    [
                        method,
                        str(dim),
                        f"{lr:.2f}",
                        f"{edge_mean:.12f}",
                        f"{edge_std:.12f}",
                        f"{rank_mean:.12f}",
                        f"{rank_std:.12f}",
                        f"{ancestor_mean:.12f}",
                        f"{ancestor_std:.12f}",
                        f"{collapse_mean:.12f}",
                        f"{collapse_std:.12f}",
                    ]
                )
            )

    lines.extend(["", "LR GRID SELECTION SCORES", "method\tdimension\tlr\tedge_MAP_mean"])
    for method in ("poincare", "euclidean"):
        for dim in DIMENSIONS:
            for lr in LR_GRID:
                selected = grouped(rows, method, dim, lr)
                score = float(np.mean([row["reconstruction_map"] for row in selected]))
                marker = " selected" if best[(method, dim)] == lr else ""
                lines.append(f"{method}\t{dim}\t{lr:.2f}\t{score:.12f}{marker}")

    lines.extend(["", "SAME-DIMENSION SEED COMPARISON", "dimension\tseed\tpoincare_edge_MAP\teuclidean_edge_MAP\tdifference_P_minus_E"])
    comparison = {}
    for dim in DIMENSIONS:
        p_lr = best[("poincare", dim)]
        e_lr = best[("euclidean", dim)]
        p_rows = grouped(rows, "poincare", dim, p_lr)
        e_rows = grouped(rows, "euclidean", dim, e_lr)
        p_by_seed = {row["seed"]: row["reconstruction_map"] for row in p_rows}
        e_by_seed = {row["seed"]: row["reconstruction_map"] for row in e_rows}
        p_values = [p_by_seed[seed] for seed in SEEDS]
        e_values = [e_by_seed[seed] for seed in SEEDS]
        p_mean, p_std = mean_std(p_values)
        e_mean, e_std = mean_std(e_values)
        difference = p_mean - e_mean
        comparison[dim] = {
            "p_values": p_values,
            "e_values": e_values,
            "p_mean": p_mean,
            "e_mean": e_mean,
            "p_std": p_std,
            "e_std": e_std,
            "difference": difference,
        }
        for seed, p_value, e_value in zip(SEEDS, p_values, e_values):
            lines.append(
                f"{dim}\t{seed}\t{p_value:.12f}\t{e_value:.12f}\t{p_value - e_value:.12f}"
            )

    lines.extend(["", "VERDICT CHECKS"])
    p_better_all = True
    e_better_all = True
    for dim in DIMENSIONS:
        item = comparison[dim]
        p_all = all(p > e for p, e in zip(item["p_values"], item["e_values"]))
        e_all = all(e > p for p, e in zip(item["p_values"], item["e_values"]))
        p_margin = item["difference"] > item["p_std"] + item["e_std"]
        e_margin = -item["difference"] > item["p_std"] + item["e_std"]
        p_condition = p_all and p_margin
        e_condition = e_all and e_margin
        p_better_all = p_better_all and p_condition
        e_better_all = e_better_all and e_condition
        lines.append(
            f"dimension={dim}; P_all_seeds_higher={p_all}; P_mean_difference_gt_sum_std={p_margin}; "
            f"E_all_seeds_higher={e_all}; E_mean_difference_gt_sum_std={e_margin}"
        )

    p_collapse_failures = []
    for dim in DIMENSIONS:
        lr = best[("poincare", dim)]
        for row in grouped(rows, "poincare", dim, lr):
            if row["collapse_fraction"] > 0.5:
                p_collapse_failures.append((dim, row["seed"], row["collapse_fraction"]))

    if p_collapse_failures:
        failure_text = "; ".join(
            f"dim={dim}, seed={seed}, fraction={fraction:.12f}"
            for dim, seed, fraction in p_collapse_failures
        )
        lines.append(f"Poincare collapse failure: YES ({failure_text})")
    else:
        lines.append("Poincare collapse failure: NO (no best-setting seed exceeded 0.5)")

    if p_better_all and not p_collapse_failures:
        verdict = "hyperbolic better"
    elif e_better_all:
        verdict = "Euclidean better"
    else:
        verdict = "no hyperbolic benefit"
    if p_collapse_failures:
        verdict += "; Poincare failed training due to collapse"
    lines.append(f"VERDICT: {verdict}")

    printed = "\n".join(lines)
    return printed, verdict


def write_results(rows: list[dict[str, object]], best: dict[tuple[str, int], float]) -> None:
    fields = [
        "method",
        "dimension",
        "lr",
        "seed",
        "selected_best_lr",
        "reconstruction_map",
        "mean_rank",
        "ancestor_map",
        "collapse_fraction",
    ]
    with (OUTPUT_DIR / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["selected_best_lr"] = (
                "true" if best[(row["method"], row["dimension"])] == row["lr"] else "false"
            )
            writer.writerow(output)


def main() -> None:
    edges, leaves, leaf_meta = build_tree()
    rows: list[dict[str, object]] = []
    total_runs = len(DIMENSIONS) * len(LR_GRID) * len(SEEDS) * 2
    jobs = []
    run_number = 0
    for method in ("poincare", "euclidean"):
        for dim in DIMENSIONS:
            for lr in LR_GRID:
                for seed in SEEDS:
                    run_number += 1
                    jobs.append(
                        (run_number, method, dim, lr, seed, edges, leaves, leaf_meta)
                    )

    worker_count = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_info = {
            executor.submit(
                fit_one, method, dim, lr, seed, job_edges, job_leaves, job_meta
            ): (run_number, method, dim, lr, seed)
            for run_number, method, dim, lr, seed, job_edges, job_leaves, job_meta in jobs
        }
        for completed, future in enumerate(as_completed(future_info), start=1):
            run_number, method, dim, lr, seed = future_info[future]
            rows.append(future.result())
            print(
                f"[completed {completed}/{total_runs}] run={run_number} "
                f"method={method} dim={dim} lr={lr} seed={seed}",
                flush=True,
            )

    method_order = {"poincare": 0, "euclidean": 1}
    rows.sort(key=lambda row: (method_order[row["method"]], row["dimension"], row["lr"], row["seed"]))

    best = choose_best(rows)
    write_results(rows, best)
    report, _verdict = summary_text(edges, leaves, rows, best)
    (OUTPUT_DIR / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
