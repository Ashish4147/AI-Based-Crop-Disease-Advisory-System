"""Fit the preliminary OOD gate from frozen v4 image embeddings.

This script never trains or modifies the classifier. It writes only the fitted
gate artifacts under ``ood_gate/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT = ROOT.parent / "New_Data_split_v3"
OUTPUT_ROOT = ROOT / "ood_gate"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
BATCH_SIZE = 64
REGULARIZATION_FACTOR = 1e-3

sys.path.insert(0, str(ROOT))

from image_classifier import (  # noqa: E402
    EXPECTED_CLASS_NAMES,
    OOD_EMBEDDING_LAYER,
    OOD_EMBEDDING_SIZE,
    ImageClassifier,
)


def split_files(split_name: str) -> tuple[list[Path], list[int]]:
    split_root = SPLIT_ROOT / split_name
    if not split_root.is_dir():
        raise RuntimeError(f"Split directory not found: {split_root}")

    paths: list[Path] = []
    labels: list[int] = []
    for class_index, class_name in enumerate(EXPECTED_CLASS_NAMES):
        class_root = split_root / class_name
        if not class_root.is_dir():
            raise RuntimeError(f"Class directory not found: {class_root}")
        class_paths = sorted(
            path for path in class_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not class_paths:
            raise RuntimeError(f"No images found under {class_root}")
        paths.extend(class_paths)
        labels.extend([class_index] * len(class_paths))
    return paths, labels


def extract_embeddings(classifier: ImageClassifier, paths: list[Path]) -> np.ndarray:
    path_tensor = tf.constant([str(path) for path in paths])

    def decode_and_resize(path):
        raw = tf.io.read_file(path)
        image = tf.image.decode_image(raw, channels=3, expand_animations=False)
        return tf.image.resize(image, (224, 224))

    dataset = (
        tf.data.Dataset.from_tensor_slices(path_tensor)
        .map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    embeddings = classifier.embedding_model.predict(dataset, verbose=1)
    return np.asarray(embeddings, dtype=np.float64)


def fit_shared_covariance(embeddings: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    means = np.vstack([
        embeddings[labels == class_index].mean(axis=0)
        for class_index in range(len(EXPECTED_CLASS_NAMES))
    ])
    residuals = embeddings - means[labels]
    covariance = (residuals.T @ residuals) / max(1, len(embeddings) - len(EXPECTED_CLASS_NAMES))
    scale = float(np.trace(covariance) / covariance.shape[0])
    regularization = REGULARIZATION_FACTOR * max(scale, np.finfo(np.float64).eps)
    covariance_regularized = covariance + regularization * np.eye(covariance.shape[0])
    covariance_inverse = np.linalg.inv(covariance_regularized)
    return means, covariance_inverse, regularization


def scores_for(embeddings: np.ndarray, means: np.ndarray, covariance_inverse: np.ndarray) -> np.ndarray:
    per_class = []
    for mean in means:
        deltas = embeddings - mean
        projected = deltas @ covariance_inverse
        quadratic = np.sum(projected * deltas, axis=1)
        per_class.append(np.sqrt(np.maximum(quadratic, 0.0)))
    return np.min(np.vstack(per_class), axis=0)


def print_acceptance(title: str, scores: np.ndarray, labels: list[int], threshold: float) -> None:
    accepted = scores <= threshold
    print(f"{title}: {int(accepted.sum())}/{len(scores)} accepted ({100.0 * accepted.mean():.2f}%)")
    for class_index, class_name in enumerate(EXPECTED_CLASS_NAMES):
        mask = np.asarray(labels) == class_index
        class_accepted = int(accepted[mask].sum())
        print(
            f"  {class_name}: {class_accepted}/{int(mask.sum())} accepted "
            f"({100.0 * accepted[mask].mean():.2f}%)"
        )


def main() -> None:
    required_outputs = (
        OUTPUT_ROOT / "class_means.npy",
        OUTPUT_ROOT / "covariance_inverse.npy",
        OUTPUT_ROOT / "threshold.json",
        OUTPUT_ROOT / "metadata.json",
    )
    existing = [path for path in required_outputs if path.exists()]
    if existing:
        raise RuntimeError(
            "Refusing to overwrite existing OOD gate files: "
            + ", ".join(str(path) for path in existing)
        )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = split_files("train")
    inner_paths, inner_labels = split_files("inner_val")
    validation_paths, validation_labels = split_files("validation")
    print(f"Train images: {len(train_paths)}; inner_val images: {len(inner_paths)}; validation images: {len(validation_paths)}")

    classifier = ImageClassifier(require_ood_gate=False)
    if classifier.embedding_layer_name != OOD_EMBEDDING_LAYER:
        raise RuntimeError(f"Unexpected embedding layer: {classifier.embedding_layer_name}")
    print(f"Embedding layer: {classifier.embedding_layer_name}; size: {classifier.embedding_model.output_shape[-1]}")

    train_embeddings = extract_embeddings(classifier, train_paths)
    inner_embeddings = extract_embeddings(classifier, inner_paths)
    validation_embeddings = extract_embeddings(classifier, validation_paths)
    if train_embeddings.shape[1] != OOD_EMBEDDING_SIZE:
        raise RuntimeError(f"Unexpected embedding matrix shape: {train_embeddings.shape}")

    train_labels_array = np.asarray(train_labels, dtype=np.int64)
    means, covariance_inverse, regularization = fit_shared_covariance(
        train_embeddings,
        train_labels_array,
    )
    inner_scores = scores_for(inner_embeddings, means, covariance_inverse)
    validation_scores = scores_for(validation_embeddings, means, covariance_inverse)
    threshold = float(np.percentile(inner_scores, 99.0))

    np.save(OUTPUT_ROOT / "class_means.npy", means)
    np.save(OUTPUT_ROOT / "covariance_inverse.npy", covariance_inverse)
    (OUTPUT_ROOT / "threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "percentile": 99.0,
                "score_definition": "minimum standard Mahalanobis distance to the 17 class means",
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "embedding_layer": OOD_EMBEDDING_LAYER,
                "embedding_size": OOD_EMBEDDING_SIZE,
                "class_names": EXPECTED_CLASS_NAMES,
                "covariance": "shared pooled within-class covariance",
                "regularization": regularization,
                "threshold_definition": "99th percentile of OOD scores on inner_val",
                "train_images": len(train_paths),
                "inner_val_images": len(inner_paths),
                "validation_images": len(validation_paths),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(f"Regularization added to covariance diagonal: {regularization:.12g}")
    print(f"OOD threshold (inner_val 99th percentile): {threshold:.12f}")
    print_acceptance("inner_val acceptance", inner_scores, inner_labels, threshold)
    print_acceptance("validation acceptance", validation_scores, validation_labels, threshold)
    print(f"Saved fitted gate files under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
