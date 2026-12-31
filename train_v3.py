from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf


SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_ROOT / "New_Data_split_v3"
TRAIN_DIR = DATA_ROOT / "train"
INNER_DIR = DATA_ROOT / "inner_val"
MANIFEST_PATH = DATA_ROOT / "split_manifest.csv"
OUTPUT_DIR = SCRIPT_DIR / "training_v3"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 17
BATCH_SIZE = 32
INITIAL_LR = 1e-3
FINE_TUNE_LR = 3e-6
EPOCHS_HEAD = 35
ENABLE_FINETUNE = False
EPOCHS_FINETUNE = 10
UNFREEZE_LAST_N_LAYERS = 15
DROPOUT_RATE = 0.4
LABEL_SMOOTHING = 0.1
EARLY_STOP_PATIENCE = 5


def stop(message: str) -> None:
    print(f"STOP: {message}")
    raise SystemExit(1)


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def image_files(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if is_image(p)), key=lambda p: p.as_posix())


def find_notebook() -> Path | None:
    """Search project code/data-adjacent folders without entering any dataset split."""
    excluded_names = {
        "New_Data",
        "New_Data_split",
        "New_Data_split_v2",
        "New_Data_split_v3",
        "validation",
    }
    for current, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [
            d for d in dirs
            if d not in excluded_names and not d.startswith("New_Data_split")
        ]
        if "final_Model.ipynb" in files:
            return Path(current) / "final_Model.ipynb"
    return None


def notebook_notes(notebook_path: Path) -> list[str]:
    with notebook_path.open("r", encoding="utf-8") as handle:
        notebook = json.load(handle)
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
    )
    required = {
        "Cell 5": "# CELL 5",
        "Cell 6": "# CELL 6",
        "MobileNetV3Small": "MobileNetV3Small",
        "ContrastEnhance": "ContrastEnhance",
        "RandomFlip": "RandomFlip",
        "RandomRotation": "RandomRotation",
        "RandomZoom": "RandomZoom",
        "RandomBrightness": "RandomBrightness",
        "BATCH_SIZE": "BATCH_SIZE",
        "INITIAL_LR": "INITIAL_LR",
        "EPOCHS_HEAD": "EPOCHS_HEAD",
    }
    notes = []
    for label, token in required.items():
        if token not in source:
            notes.append(f"NOT FOUND in notebook: {label} ({token})")
    if "# CELL 6 -- Data augmentation" in source and "def build_model" in source:
        notes.append(
            "Notebook cell labels: Cell 6 contains augmentation/ContrastEnhance; "
            "the model definition is in Cell 7. Cell 7 was used for the model "
            "because no model definition appears in Cell 6."
        )
    if "tf.image.decode_jpeg" in source:
        notes.append(
            "Notebook Cell 5 uses decode_jpeg; the user-mandated image_classifier.py "
            "load_image uses decode_image(channels=3, expand_animations=False), "
            "which is used here."
        )
    return notes


def list_classes(folder: Path) -> list[str]:
    if not folder.is_dir():
        stop(f"Missing required directory: {folder}")
    return sorted(
        p.name for p in folder.iterdir() if p.is_dir()
    )


def relative_source_path_from_manifest(value: str) -> str:
    return value.replace("\\", "/").lstrip("./")


def manifest_checks(classes: list[str], disk_counts: dict[tuple[str, str], int]) -> tuple[int, int]:
    if not MANIFEST_PATH.is_file():
        stop(f"Missing manifest: {MANIFEST_PATH}")
    rows: list[dict[str, str]] = []
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    relevant = [
        row for row in rows
        if row.get("split", "") in {"train", "inner_val"}
    ]
    train_paths = {
        relative_source_path_from_manifest(row["relative_source_path"])
        for row in relevant if row.get("split") == "train"
    }
    inner_paths = {
        relative_source_path_from_manifest(row["relative_source_path"])
        for row in relevant if row.get("split") == "inner_val"
    }
    overlap = train_paths & inner_paths
    if overlap:
        stop(f"Manifest path overlap between train and inner_val: {len(overlap)}")

    manifest_counts = Counter(
        (row.get("split", ""), row.get("class", "")) for row in relevant
    )
    for split in ("train", "inner_val"):
        for class_name in classes:
            expected = disk_counts[(split, class_name)]
            actual = manifest_counts[(split, class_name)]
            if expected != actual:
                stop(
                    f"Manifest/disk count mismatch: {split}/{class_name}: "
                    f"manifest={actual}, disk={expected}"
                )

    train_total = sum(disk_counts[("train", name)] for name in classes)
    inner_total = sum(disk_counts[("inner_val", name)] for name in classes)
    if train_total != 14976:
        stop(f"Expected train total 14976, found {train_total}")
    if inner_total != 2649:
        stop(f"Expected inner_val total 2649, found {inner_total}")
    return len(overlap), len(relevant)


def load_image(filepath: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(filepath)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMAGE_SIZE)
    image.set_shape((*IMAGE_SIZE, 3))
    label_onehot = tf.one_hot(label, NUM_CLASSES)
    return image, label_onehot


def make_dataset(paths: list[str], labels: list[int], training: bool) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        # Keep the notebook's full-buffer, reshuffled-each-epoch behavior while
        # keeping decoded 224x224 tensors out of the shuffle buffer.
        dataset = dataset.shuffle(
            buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True
        )
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options)


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.07),
            tf.keras.layers.RandomZoom(0.2),
            tf.keras.layers.RandomBrightness(0.2),
        ],
        name="augmentation",
    )

    @tf.keras.utils.register_keras_serializable(package="Custom")
    class ContrastEnhance(tf.keras.layers.Layer):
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

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation(inputs)
    x = ContrastEnhance()(x)
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    x = base_model(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base_model


class DiskModelCheckpoint(tf.keras.callbacks.Callback):
    """Package the best ModelCheckpoint weights as a standard .keras archive."""

    def __init__(self, filepath: Path, weights_filepath: Path, monitor: str = "val_loss"):
        super().__init__()
        self.filepath = filepath
        self.weights_filepath = weights_filepath
        self.monitor = monitor
        self.best = np.inf

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None or not np.isfinite(current) or current >= self.best:
            return
        self.best = float(current)
        archive_tmp = self.filepath.with_name(self.filepath.name + ".tmp")
        try:
            if not self.weights_filepath.is_file():
                raise RuntimeError(f"Missing best weights checkpoint: {self.weights_filepath}")
            try:
                from keras.saving import serialize_keras_object
            except ImportError:
                serialize_keras_object = tf.keras.utils.serialize_keras_object
            config = serialize_keras_object(self.model)
            metadata = {
                "keras_version": getattr(tf.keras, "__version__", tf.__version__),
                "date_saved": "",
            }
            archive_tmp.unlink(missing_ok=True)
            with zipfile.ZipFile(archive_tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("metadata.json", json.dumps(metadata))
                archive.writestr("config.json", json.dumps(config))
                archive.write(self.weights_filepath, "model.weights.h5")
            os.replace(archive_tmp, self.filepath)
        finally:
            archive_tmp.unlink(missing_ok=True)


def disk_records(classes: list[str]) -> tuple[list[str], list[int], list[str], list[int]]:
    train_paths: list[str] = []
    train_labels: list[int] = []
    inner_paths: list[str] = []
    inner_labels: list[int] = []
    class_to_index = {name: i for i, name in enumerate(classes)}
    for class_name in classes:
        for path in image_files(TRAIN_DIR / class_name):
            train_paths.append(str(path))
            train_labels.append(class_to_index[class_name])
        for path in image_files(INNER_DIR / class_name):
            inner_paths.append(str(path))
            inner_labels.append(class_to_index[class_name])
    return train_paths, train_labels, inner_paths, inner_labels


def write_confusion_matrix(path: Path, classes: list[str], matrix: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class", *classes])
        for class_name, row in zip(classes, matrix):
            writer.writerow([class_name, *row.tolist()])


def metric_rows(classes: list[str], matrix: np.ndarray) -> tuple[list[dict[str, float | str]], float, float]:
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    rows: list[dict[str, float | str]] = []
    f1s = []
    for i, class_name in enumerate(classes):
        tp = float(matrix[i, i])
        support = float(matrix[i, :].sum())
        predicted = float(matrix[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "class": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        })
        f1s.append(f1)
    return rows, accuracy, float(np.mean(f1s)) if f1s else 0.0


def write_training_report(
    path: Path,
    notebook_path: Path,
    notebook_notes_list: list[str],
    classes: list[str],
    train_counts: dict[str, int],
    inner_counts: dict[str, int],
    weights: dict[str, float],
    metric_data: list[dict[str, float | str]],
    accuracy: float,
    macro_f1: float,
    best_epoch: int,
    gpu: bool,
) -> None:
    lines = [
        "Training report v3",
        "",
        "Environment",
        f"python: {platform.python_version()}",
        f"tensorflow: {tf.__version__}",
        f"gpu_available: {gpu}",
        f"notebook: {notebook_path}",
        "",
        "Notebook/source notes",
        *[f"- {note}" for note in notebook_notes_list],
        "",
        "Class order",
        *[f"{i}: {name}" for i, name in enumerate(classes)],
        "",
        "Per-class counts and weights",
        "class\ttrain\tinner_val\tclass_weight",
    ]
    for name in classes:
        lines.append(f"{name}\t{train_counts[name]}\t{inner_counts[name]}\t{weights[name]:.10f}")
    lines.extend([
        "",
        "Hyperparameters actually used",
        "image_size: 224x224",
        f"batch_size: {BATCH_SIZE} (notebook)",
        "preprocessing: image_classifier.py load_image; decode_image(channels=3, expand_animations=False); resize; raw 0-255",
        "augmentation: RandomFlip(horizontal), RandomRotation(0.07), RandomZoom(0.2), RandomBrightness(0.2) (notebook Cell 6)",
        "contrast: ContrastEnhance(contrast_factor=1.15) (notebook Cell 6)",
        "backbone: MobileNetV3Small(include_top=False, weights=imagenet), frozen (notebook Cell 7)",
        "head: GAP -> BatchNormalization -> Dropout(0.4) -> Dense(256,relu) -> BatchNormalization -> Dropout(0.4) -> Dense(128,relu) -> Dropout(0.4) -> Dense(17,softmax) (notebook Cell 7)",
        "optimizer: Adam (notebook)",
        f"initial_learning_rate: {INITIAL_LR} (notebook)",
        f"fine_tune_learning_rate: {FINE_TUNE_LR} (notebook; not used because ENABLE_FINETUNE={ENABLE_FINETUNE})",
        f"head_epochs_max: {EPOCHS_HEAD} (notebook)",
        f"categorical_label_smoothing: {LABEL_SMOOTHING} (notebook)",
        f"early_stopping_patience: {EARLY_STOP_PATIENCE} (user requirement; notebook value was 8)",
        "reduce_lr_on_plateau: factor=0.5, patience=4, min_lr=1e-8 (notebook)",
        "checkpoint: best inner_val loss; ModelCheckpoint tracks best weights and those weights plus the serialized model config are packaged as unified_crop_model_v3_best.keras",
        "fine_tuning: not used; notebook ENABLE_FINETUNE=False",
        "",
        f"best_epoch_by_inner_val_loss: {best_epoch}",
        f"inner_val_accuracy: {accuracy:.10f}",
        f"inner_val_macro_f1: {macro_f1:.10f}",
        "",
        "Inner-val per-class metrics",
        "class\tprecision\trecall\tf1\tsupport",
    ])
    for row in metric_data:
        lines.append(
            f"{row['class']}\t{row['precision']:.10f}\t{row['recall']:.10f}\t"
            f"{row['f1']:.10f}\t{row['support']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if OUTPUT_DIR.exists():
        existing = list(OUTPUT_DIR.iterdir())
        blocking = [
            p.name for p in existing
            if not p.name.startswith(("tmp", "model_", "model_checkpoint_"))
        ]
        if blocking:
            stop(f"Output directory already contains files: {blocking}")
    if not DATA_ROOT.is_dir():
        stop(f"Missing data root: {DATA_ROOT}")

    tf.keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    print("STEP 0 CHECKS")
    notebook_path = find_notebook()
    if notebook_path is None:
        stop("final_Model.ipynb was not found in the project folders")
    notes = notebook_notes(notebook_path)
    for note in notes:
        print(f"NOTE: {note}")

    train_classes = list_classes(TRAIN_DIR)
    inner_classes = list_classes(INNER_DIR)
    if train_classes != inner_classes:
        stop("Train and inner_val class-folder sets are not identical")
    classes = train_classes
    if len(classes) != NUM_CLASSES:
        stop(f"Expected {NUM_CLASSES} classes, found {len(classes)}")

    disk_counts: dict[tuple[str, str], int] = {}
    for split, directory in (("train", TRAIN_DIR), ("inner_val", INNER_DIR)):
        for class_name in classes:
            disk_counts[(split, class_name)] = len(image_files(directory / class_name))
    overlap_count, relevant_manifest_rows = manifest_checks(classes, disk_counts)

    print(f"notebook_found: {notebook_path}")
    print(f"train_inner_class_sets_identical: PASS ({len(classes)} classes)")
    print(f"manifest_train_inner_path_overlap: PASS ({overlap_count})")
    print(f"manifest_relevant_rows: {relevant_manifest_rows}")
    train_total = sum(disk_counts[("train", c)] for c in classes)
    inner_total = sum(disk_counts[("inner_val", c)] for c in classes)
    print(f"train_image_count: {train_total}")
    print(f"inner_val_image_count: {inner_total}")
    print("class\ttrain_count\tinner_val_count")
    for class_name in classes:
        train_count = disk_counts[("train", class_name)]
        inner_count = disk_counts[("inner_val", class_name)]
        print(f"{class_name}\t{train_count}\t{inner_count}")

    OUTPUT_DIR.mkdir(parents=False, exist_ok=True)
    tempfile.tempdir = str(OUTPUT_DIR)
    labels_path = OUTPUT_DIR / "unified_crop_labels_v3.json"
    labels_path.write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")

    train_paths, train_labels, inner_paths, inner_labels = disk_records(classes)
    train_counts = Counter(classes[label] for label in train_labels)
    inner_counts = Counter(classes[label] for label in inner_labels)
    n_train = len(train_paths)
    weights_by_index = {
        i: float((n_train / (NUM_CLASSES * train_counts[class_name])) ** 0.5)
        for i, class_name in enumerate(classes)
    }
    weights_by_class = {name: weights_by_index[i] for i, name in enumerate(classes)}
    print("CLASS WEIGHTS")
    print("class\ttrain_count\tweight")
    for class_name in classes:
        print(f"{class_name}\t{train_counts[class_name]}\t{weights_by_class[class_name]:.10f}")

    train_ds = make_dataset(train_paths, train_labels, training=True)
    inner_ds = make_dataset(inner_paths, inner_labels, training=False)
    model, base_model = build_model(NUM_CLASSES)
    del base_model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )

    model_path = OUTPUT_DIR / "unified_crop_model_v3_best.keras"
    history_path = OUTPUT_DIR / "training_history.csv"
    weights_checkpoint_path = OUTPUT_DIR / "_best.weights.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOP_PATIENCE, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(weights_checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
        DiskModelCheckpoint(model_path, weights_checkpoint_path, monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-8
        ),
        tf.keras.callbacks.CSVLogger(str(history_path)),
    ]

    print("TRAINING")
    history = model.fit(
        train_ds,
        validation_data=inner_ds,
        epochs=EPOCHS_HEAD,
        class_weight=weights_by_index,
        callbacks=callbacks,
        verbose=2,
    )
    weights_checkpoint_path.unlink(missing_ok=True)
    if not model_path.is_file() or not zipfile.is_zipfile(model_path):
        stop(f"Best model checkpoint was not created as a valid .keras archive: {model_path}")

    probabilities = model.predict(inner_ds, verbose=0)
    true_labels = np.asarray(inner_labels, dtype=np.int64)
    predicted_labels = np.argmax(probabilities, axis=1).astype(np.int64)
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted_labels), 1)
    confusion_path = OUTPUT_DIR / "inner_val_confusion_matrix.csv"
    write_confusion_matrix(confusion_path, classes, matrix)
    metric_data, accuracy, macro_f1 = metric_rows(classes, matrix)

    history_values = history.history.get("val_loss", [])
    best_epoch = int(np.argmin(history_values) + 1) if history_values else 0
    report_path = OUTPUT_DIR / "training_report.txt"
    write_training_report(
        report_path,
        notebook_path,
        notes,
        classes,
        dict(train_counts),
        dict(inner_counts),
        weights_by_class,
        metric_data,
        accuracy,
        macro_f1,
        best_epoch,
        bool(tf.config.list_physical_devices("GPU")),
    )

    print("INNER_VAL METRICS")
    print("class\tprecision\trecall\tf1\tsupport")
    for row in metric_data:
        print(
            f"{row['class']}\t{row['precision']:.10f}\t{row['recall']:.10f}\t"
            f"{row['f1']:.10f}\t{row['support']}"
        )
    print(f"best_epoch_by_inner_val_loss\t{best_epoch}")
    print(f"inner_val_accuracy\t{accuracy:.10f}")
    print(f"inner_val_macro_f1\t{macro_f1:.10f}")
    print("CREATED FILES")
    for created in sorted(OUTPUT_DIR.iterdir(), key=lambda p: p.name):
        print(created)


if __name__ == "__main__":
    main()
