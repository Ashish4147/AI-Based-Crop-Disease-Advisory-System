"""Deterministic inference for the frozen v4 MobileNetV3-Large classifier.

The training model contains Random* augmentation layers that can remain
stochastic in some Keras runtimes even when ``training=False``.  Production
inference must therefore use the saved ``unified_crop_model_v4_large_infer``
model, which has the same frozen weights and preprocessing but no Random*
layers.  This module never trains, tunes, or changes the model weights.

Preprocessing matches training exactly: decode RGB, resize to 224x224, and
keep raw float32 pixel values in the 0-255 range.  No /255, BGR conversion,
mean subtraction, or PIL resize is used.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.saving import register_keras_serializable


PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_V4_DIR = PROJECT_ROOT / "training_v4"
DEFAULT_MODEL_PATH = TRAINING_V4_DIR / "unified_crop_model_v4_large_infer.keras"
DEFAULT_LABELS_PATH = TRAINING_V4_DIR / "unified_crop_labels_v4_large.json"
DEFAULT_TEMPERATURE_PATH = TRAINING_V4_DIR / "temperature.json"

IMAGE_SIZE = (224, 224)
OOD_GATE_DIR = PROJECT_ROOT / "ood_gate"
OOD_MEANS_PATH = OOD_GATE_DIR / "class_means.npy"
OOD_COVARIANCE_INVERSE_PATH = OOD_GATE_DIR / "covariance_inverse.npy"
OOD_THRESHOLD_PATH = OOD_GATE_DIR / "threshold.json"
OOD_EMBEDDING_LAYER = "gap"
OOD_EMBEDDING_SIZE = 960
OOD_MESSAGE = (
    "This does not look like a potato, tomato or rice leaf. "
    "Please upload a clear close-up photo of a single leaf."
)
CROP_THRESHOLDS = {
    "Potato": 0.70,
    "Tomato": 0.90,
    "Rice": 0.90,
}
CONFUSABLE_GROUPS = (
    ("Tomato Septoria", "Tomato Verticillium Wilt"),
    ("Tomato Early Blight", "Tomato Target Spot", "Tomato Septoria"),
    ("Tomato Spider Mites", "Tomato Target Spot"),
    # chosen on inner_val only
    ("Rice Brown Spot", "Rice Leaf Blast"),
)
# The 0.98 precision cut-off was fixed before looking at the data.
GROUP_RELEASED_CLASSES = frozenset({
    "Tomato Septoria",
    "Tomato Spider Mites",
})
# Backwards-compatible name for older reports/imports. The former numeric
# pair rule is neutralized; unreleased group members still require confirmation.
PAIR_AMBIGUITY_MARGIN = None
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.7
TOP_K_WHEN_UNCERTAIN = 3

EXPECTED_CLASS_NAMES = [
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
]


@register_keras_serializable(package="Custom")
class ContrastEnhance(Layer):
    """The exact custom layer used by the frozen v4 model."""

    def __init__(self, contrast_factor=1.15, **kwargs):
        super().__init__(**kwargs)
        self.contrast_factor = contrast_factor

    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        return (inputs - mean) * self.contrast_factor + mean

    def get_config(self):
        config = super().get_config()
        config.update({"contrast_factor": self.contrast_factor})
        return config


# Explicit model-label -> KB Crop/Disease mapping.  It deliberately does not
# parse label strings generically and contains no legacy aggregate categories.
LABEL_MAP = {
    "Potato Early Blight": ("Potato", "Early Blight"),
    "Potato Healthy": ("Potato", "Healthy"),
    "Potato Late Blight": ("Potato", "Late Blight"),
    "Rice Bacterial Leaf Blight": ("Rice", "Bacterial Leaf Blight"),
    "Rice Brown Spot": ("Rice", "Brown Spot"),
    "Rice Healthy": ("Rice", "Healthy"),
    "Rice Leaf Blast": ("Rice", "Leaf Blast"),
    "Tomato Early Blight": ("Tomato", "Early Blight"),
    "Tomato Healthy": ("Tomato", "Healthy"),
    "Tomato Late Blight": ("Tomato", "Late Blight"),
    "Tomato Leaf Mold": ("Tomato", "Leaf Mold"),
    "Tomato Mosaic Virus": ("Tomato", "Mosaic Virus"),
    "Tomato Septoria": ("Tomato", "Septoria"),
    "Tomato Spider Mites": ("Tomato", "Spider Mites"),
    "Tomato Target Spot": ("Tomato", "Target Spot"),
    "Tomato Verticillium Wilt": ("Tomato", "Verticillium Wilt"),
    "Tomato Yellow Leaf Curl Virus": ("Tomato", "Yellow Leaf Curl Virus"),
}


@dataclass
class ClassifierResult:
    status: str  # "healthy", "direct_match", "needs_confirmation", "uncertain", or "not_a_target_leaf"
    crop: str = ""
    disease: Optional[str] = None
    candidate_diseases: list = field(default_factory=list)
    candidate_probabilities: list[tuple[str, float]] = field(default_factory=list)
    confidence: float = 0.0  # calibrated confidence
    raw_confidence: float = 0.0
    raw_label: str = ""
    top3: list = field(default_factory=list)
    explanation: dict = field(default_factory=dict)
    note: str = ""
    ood_score: Optional[float] = None


def load_image(image_path: str) -> np.ndarray:
    """Load an image exactly as training did: raw float32 values, 0-255."""
    raw = tf.io.read_file(image_path)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMAGE_SIZE)
    return image.numpy()


def load_ood_gate() -> Optional[dict[str, np.ndarray | float]]:
    """Load the fitted OOD gate without changing any classifier weights."""
    paths = (OOD_MEANS_PATH, OOD_COVARIANCE_INVERSE_PATH, OOD_THRESHOLD_PATH)
    if not all(path.is_file() for path in paths):
        return None

    means = np.asarray(np.load(OOD_MEANS_PATH), dtype=np.float64)
    covariance_inverse = np.asarray(np.load(OOD_COVARIANCE_INVERSE_PATH), dtype=np.float64)
    with OOD_THRESHOLD_PATH.open(encoding="utf-8") as handle:
        threshold_data = json.load(handle)
    threshold = float(threshold_data["threshold"])

    if means.shape != (len(EXPECTED_CLASS_NAMES), OOD_EMBEDDING_SIZE):
        raise ValueError(f"Invalid OOD class means shape: {means.shape}")
    if covariance_inverse.shape != (OOD_EMBEDDING_SIZE, OOD_EMBEDDING_SIZE):
        raise ValueError(f"Invalid OOD covariance inverse shape: {covariance_inverse.shape}")
    if not np.isfinite(means).all() or not np.isfinite(covariance_inverse).all():
        raise ValueError("OOD gate contains non-finite fitted values")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"Invalid OOD threshold: {threshold!r}")
    return {
        "means": means,
        "covariance_inverse": covariance_inverse,
        "threshold": threshold,
    }


def mahalanobis_score(
    embedding: np.ndarray,
    class_means: np.ndarray,
    covariance_inverse: np.ndarray,
) -> float:
    """Return the minimum standard Mahalanobis distance to the class means."""
    vector = np.asarray(embedding, dtype=np.float64)
    deltas = class_means - vector
    quadratic = np.einsum("ki,ij,kj->k", deltas, covariance_inverse, deltas)
    return float(np.sqrt(max(0.0, float(np.min(quadratic)))))


class ImageClassifier:
    """Frozen v4 classifier with temperature calibration and no augmentation."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        labels_path: str | Path = DEFAULT_LABELS_PATH,
        temperature_path: str | Path = DEFAULT_TEMPERATURE_PATH,
        require_ood_gate: bool = True,
    ):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.temperature_path = Path(temperature_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Frozen v4 inference model not found: {self.model_path}")
        if not self.labels_path.exists():
            raise FileNotFoundError(f"Frozen v4 labels not found: {self.labels_path}")
        if not self.temperature_path.exists():
            raise FileNotFoundError(f"Frozen v4 temperature not found: {self.temperature_path}")

        self.model = tf.keras.models.load_model(
            self.model_path,
            custom_objects={"ContrastEnhance": ContrastEnhance},
            compile=False,
        )
        with self.labels_path.open(encoding="utf-8") as handle:
            self.class_names = json.load(handle)
        if self.class_names != EXPECTED_CLASS_NAMES:
            raise ValueError(
                "The v4 labels JSON is not the required 17-class order: "
                f"{self.class_names!r}"
            )
        if len(self.class_names) != len(LABEL_MAP):
            raise ValueError("LABEL_MAP and v4 labels JSON have different class counts")

        self.embedding_layer_name = OOD_EMBEDDING_LAYER
        self.embedding_model = tf.keras.Model(
            inputs=self.model.input,
            outputs=self.model.get_layer(self.embedding_layer_name).output,
        )
        embedding_shape = self.embedding_model.output_shape
        if embedding_shape[-1] != OOD_EMBEDDING_SIZE:
            raise ValueError(
                f"Unexpected {self.embedding_layer_name} embedding size: {embedding_shape}"
            )
        self.ood_gate = load_ood_gate()
        if require_ood_gate and self.ood_gate is None:
            raise FileNotFoundError(
                "Fitted OOD gate not found. Run scripts/fit_ood_gate.py before using the classifier."
            )

        with self.temperature_path.open(encoding="utf-8") as handle:
            temperature_data = json.load(handle)
        self.temperature = float(temperature_data["temperature"])
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError(f"Invalid v4 temperature: {self.temperature!r}")

    def _ood_score(self, image: np.ndarray) -> Optional[float]:
        if self.ood_gate is None:
            return None
        embedding = np.asarray(
            self.embedding_model.predict(np.expand_dims(image, 0), verbose=0)[0],
            dtype=np.float64,
        )
        return mahalanobis_score(
            embedding,
            self.ood_gate["means"],
            self.ood_gate["covariance_inverse"],
        )

    def _calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        scaled = np.power(np.clip(raw_probs, 0.0, None), 1.0 / self.temperature)
        total = float(scaled.sum())
        if total <= 0.0:
            raise ValueError("Model returned probabilities with zero total")
        return scaled / total

    def _load_explanation_helper(self):
        helper_path = TRAINING_V4_DIR / "explain_gradcam.py"
        spec = importlib.util.spec_from_file_location("v4_explain_gradcam", helper_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load explanation helper: {helper_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def classify_image(
        self,
        image_path: str | Path,
        explain: bool = False,
        overlay_path: str | Path | None = None,
    ) -> ClassifierResult:
        """Classify one image using calibrated probabilities.

        ``confidence`` and ``top3`` use calibrated probabilities.  The raw
        model confidence is retained separately in ``raw_confidence``.
        """
        image = load_image(str(image_path))
        ood_score = self._ood_score(image)
        if self.ood_gate is not None and ood_score is not None:
            if ood_score > float(self.ood_gate["threshold"]):
                return ClassifierResult(
                    status="not_a_target_leaf",
                    confidence=0.0,
                    raw_confidence=0.0,
                    note=OOD_MESSAGE,
                    ood_score=ood_score,
                )
        raw_probs = np.asarray(
            self.model.predict(np.expand_dims(image, 0), verbose=0)[0], dtype=np.float64
        )
        raw_total = float(raw_probs.sum())
        if raw_total <= 0.0:
            raise ValueError("Model returned probabilities with zero total")
        raw_probs = raw_probs / raw_total
        calibrated_probs = self._calibrate(raw_probs)

        top_indices = np.argsort(calibrated_probs)[::-1][:TOP_K_WHEN_UNCERTAIN]
        top3 = [
            (self.class_names[int(index)], float(calibrated_probs[int(index)]))
            for index in top_indices
        ]
        top_idx = int(top_indices[0])
        top_label = self.class_names[top_idx]
        raw_confidence = float(raw_probs[top_idx])
        confidence = float(calibrated_probs[top_idx])
        crop, disease = LABEL_MAP[top_label]

        group_labels = []
        for group in CONFUSABLE_GROUPS:
            if top_label in group:
                for label in group:
                    if label not in group_labels:
                        group_labels.append(label)

        if group_labels and top_label not in GROUP_RELEASED_CLASSES:
            group_indices = [self.class_names.index(label) for label in group_labels]
            group_indices.sort(key=lambda index: float(calibrated_probs[index]), reverse=True)
            group_total = float(sum(calibrated_probs[index] for index in group_indices))
            candidate_labels = [self.class_names[index] for index in group_indices]
            result = ClassifierResult(
                status="needs_confirmation",
                crop=crop,
                candidate_diseases=[
                    (
                        LABEL_MAP[label][1],
                        float(calibrated_probs[self.class_names.index(label)] / group_total),
                    )
                    for label in candidate_labels
                ],
                candidate_probabilities=[
                    (
                        LABEL_MAP[label][1],
                        float(calibrated_probs[self.class_names.index(label)]),
                    )
                    for label in candidate_labels
                ],
                confidence=confidence,
                raw_confidence=raw_confidence,
                raw_label=top_label,
                top3=top3,
                note="Top-1 belongs to a fixed confusable group; user confirmation is required.",
            )
        elif confidence < CROP_THRESHOLDS.get(crop, CLASSIFIER_CONFIDENCE_THRESHOLD):
            same_crop_indices = [
                index
                for index, label in enumerate(self.class_names)
                if LABEL_MAP[label][0] == crop and LABEL_MAP[label][1] != "Healthy"
            ]
            candidate_indices = sorted(
                same_crop_indices,
                key=lambda index: float(calibrated_probs[index]),
                reverse=True,
            )[:TOP_K_WHEN_UNCERTAIN]
            candidate_total = float(sum(calibrated_probs[index] for index in candidate_indices))
            candidates = [
                (
                    LABEL_MAP[self.class_names[index]][1],
                    float(calibrated_probs[index] / candidate_total),
                )
                for index in candidate_indices
            ]
            candidate_probabilities = [
                (
                    LABEL_MAP[self.class_names[index]][1],
                    float(calibrated_probs[index]),
                )
                for index in candidate_indices
            ]
            result = ClassifierResult(
                status="uncertain",
                crop=crop,
                candidate_diseases=candidates,
                candidate_probabilities=candidate_probabilities,
                confidence=confidence,
                raw_confidence=raw_confidence,
                raw_label=top_label,
                top3=top3,
                note=(
                    f"Calibrated confidence ({confidence:.2f}) below "
                    f"{CROP_THRESHOLDS.get(crop, CLASSIFIER_CONFIDENCE_THRESHOLD):.2f}; "
                    f"using the top {len(candidates)} same-crop disease candidates."
                ),
            )
        elif disease == "Healthy":
            result = ClassifierResult(
                status="healthy",
                crop=crop,
                disease="Healthy",
                confidence=confidence,
                raw_confidence=raw_confidence,
                raw_label=top_label,
                top3=top3,
                note="Plant appears healthy.",
            )
        else:
            result = ClassifierResult(
                status="direct_match",
                crop=crop,
                disease=disease,
                confidence=confidence,
                raw_confidence=raw_confidence,
                raw_label=top_label,
                top3=top3,
                note=f"Confident calibrated prediction ({confidence:.2f}).",
            )

        result.ood_score = ood_score

        if explain:
            try:
                helper = self._load_explanation_helper()
                result.explanation = helper.explain_image(
                    self.model,
                    self.class_names,
                    str(image_path),
                    T=self.temperature,
                    overlay_path=str(overlay_path) if overlay_path is not None else None,
                )
            except Exception as error:  # explanation must not break classification
                result.explanation = {"error": str(error)}
        return result


def _first_image(directory: Path) -> Path:
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return path
    raise FileNotFoundError(f"No image found under {directory}")


if __name__ == "__main__":
    split_root = PROJECT_ROOT.parent / "New_Data_split_v3"
    test_paths = [
        _first_image(split_root / "train" / "Tomato Early Blight"),
        _first_image(split_root / "train" / "Rice Healthy"),
        _first_image(split_root / "train" / "Potato Early Blight"),
    ]
    classifier = ImageClassifier()
    print("Loaded frozen v4 inference model:", classifier.model_path)
    print("Class count:", len(classifier.class_names), "temperature:", classifier.temperature)

    for path in test_paths:
        first = classifier.classify_image(path)
        second = classifier.classify_image(path)
        print(f"\nSELF_TEST_FILE={path}")
        print(
            "status=", first.status,
            "crop=", first.crop,
            "disease=", first.disease,
            "raw_label=", first.raw_label,
            "raw_confidence=", f"{first.raw_confidence:.8f}",
            "confidence=", f"{first.confidence:.8f}",
        )
        print("top3=", first.top3)
        print("deterministic=", first == second)

    explanation_result = classifier.classify_image(test_paths[0], explain=True)
    print("\nEXPLANATION_SELF_TEST=", explanation_result.explanation)
