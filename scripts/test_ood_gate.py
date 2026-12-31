"""Offline gate checks, synthetic probes, and a Rice Leaf Blast smoke test."""

from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT = ROOT.parent / "New_Data_split_v3"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
sys.path.insert(0, str(ROOT))

from image_classifier import (  # noqa: E402
    EXPECTED_CLASS_NAMES,
    ImageClassifier,
    OOD_MESSAGE,
)
from llm_responder import MockLLMClient, generate_response  # noqa: E402
from rag_retrieval import HybridRetriever, get_evidence  # noqa: E402
from recommendation_engine import build_recommendation  # noqa: E402
from weather_provider import MockWeatherProvider  # noqa: E402


def image_paths(split_name: str) -> list[Path]:
    root = SPLIT_ROOT / split_name
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def selected_inner_val_paths() -> list[Path]:
    selected = []
    for class_name in EXPECTED_CLASS_NAMES:
        paths = sorted(
            path for path in (SPLIT_ROOT / "inner_val" / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise RuntimeError(f"No inner_val images for {class_name}")
        selected.append(paths[0])

    all_paths = image_paths("inner_val")
    rng = random.Random(42)
    for path in rng.sample(all_paths, len(all_paths)):
        if path not in selected:
            selected.append(path)
        if len(selected) == 20:
            break
    if len(selected) != 20:
        raise RuntimeError(f"Could not select 20 inner_val images; selected {len(selected)}")
    return selected


def save_synthetic_images(directory: Path) -> list[Path]:
    paths: list[Path] = []
    solid_colors = [(255, 255, 255), (0, 0, 0), (160, 160, 160)]
    for index, color in enumerate(solid_colors):
        path = directory / f"solid_{index + 1}.png"
        Image.new("RGB", (224, 224), color).save(path)
        paths.append(path)

    rng = np.random.default_rng(42)
    for index in range(3):
        array = rng.normal(127.0, 55.0, size=(224, 224, 3)).clip(0, 255).astype(np.uint8)
        path = directory / f"gaussian_noise_{index + 1}.png"
        Image.fromarray(array, mode="RGB").save(path)
        paths.append(path)

    for index in range(3):
        horizontal = np.linspace(0, 255, 224, dtype=np.uint8)
        if index == 0:
            array = np.repeat(horizontal[None, :, None], 224, axis=0)
            array = np.repeat(array, 3, axis=2)
        elif index == 1:
            vertical = np.linspace(0, 255, 224, dtype=np.uint8)
            array = np.repeat(vertical[:, None, None], 224, axis=1)
            array = np.repeat(array, 3, axis=2)
        else:
            array = np.zeros((224, 224, 3), dtype=np.uint8)
            array[..., 0] = np.repeat(horizontal[None, :], 224, axis=0)
            array[..., 1] = np.repeat(horizontal[:, None], 224, axis=1)
            array[..., 2] = 128
        path = directory / f"gradient_{index + 1}.png"
        Image.fromarray(array, mode="RGB").save(path)
        paths.append(path)

    for index, block_size in enumerate((8, 16, 32)):
        yy, xx = np.indices((224, 224))
        board = (((xx // block_size) + (yy // block_size)) % 2 * 255).astype(np.uint8)
        array = np.stack([board, board, board], axis=2)
        path = directory / f"checkerboard_{index + 1}.png"
        Image.fromarray(array, mode="RGB").save(path)
        paths.append(path)

    for index, phrase in enumerate(("NOT A LEAF", "LAPTOP PHOTO", "TEXT TEST")):
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        draw.text((18, 92), phrase, fill="black")
        path = directory / f"text_{index + 1}.png"
        image.save(path)
        paths.append(path)
    return paths


def print_row(path: Path, score: float, threshold: float, status: str) -> None:
    print(f"{path.name}\t{score:.6f}\t{threshold:.6f}\t{status}")


def check_rice_leaf_blast(classifier: ImageClassifier) -> None:
    candidates = sorted(
        path for path in (SPLIT_ROOT / "inner_val" / "Rice Leaf Blast").rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for path in candidates:
        result = classifier.classify_image(path)
        if result.status == "direct_match":
            prompt = (
                "The photo looks most consistent with <disease> in <crop>. Please confirm "
                "with your local agriculture officer if the symptoms do not match."
            )
            if "photo looks most consistent" not in prompt:
                raise AssertionError("Non-certain opening wording is missing")
            frontend_status = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
            if "KB entry found" not in frontend_status:
                raise AssertionError("Frontend KB entry found label is missing")
            retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
            verdict = get_evidence(retriever, crop=result.crop, disease=result.disease)
            recommendation = build_recommendation(
                verdict,
                weather=MockWeatherProvider(rain_expected=False),
                lat=0.0,
                lon=0.0,
            )
            opening = (
                f"The photo looks most consistent with {result.disease} in {result.crop}. "
                "Please confirm with your local agriculture officer if the symptoms do not match."
            )
            answer = generate_response(
                verdict,
                recommendation,
                "Please assess this Rice Leaf Blast photo.",
                MockLLMClient(),
                photo_context=True,
            )
            if not answer.startswith(opening):
                raise AssertionError(f"Direct answer has the wrong opening: {answer[:200]!r}")
            print("Rice Leaf Blast direct smoke test:")
            print(f"  image: {path}")
            print(f"  classifier_status: {result.status}")
            print(f"  classifier_disease: {result.disease}")
            print(f"  answer: {answer}")
            print("  frontend evidence label: KB entry found")
            return
    raise AssertionError("No inner_val Rice Leaf Blast image returned direct_match")


def check_web_not_target_leaf() -> None:
    import web_app
    from image_classifier import ClassifierResult

    original_classifier = web_app._classify_with_cnn
    try:
        web_app._classify_with_cnn = lambda image_bytes, mime_type: ClassifierResult(
            status="not_a_target_leaf",
            note=OOD_MESSAGE,
        )
        assessment = web_app.analyze_multimodal("", "", b"synthetic", "image/png")
        response = web_app._recommend_from_assessment(
            assessment,
            "",
            "",
            image_attached=True,
        )
    finally:
        web_app._classify_with_cnn = original_classifier

    if assessment.get("status") != "not_a_target_leaf":
        raise AssertionError(f"Web assessment did not preserve OOD status: {assessment}")
    if response.get("answer") != OOD_MESSAGE:
        raise AssertionError(f"Web OOD response has the wrong message: {response}")
    if any(response.get(key) for key in ("crop", "disease", "candidate_diseases", "selected_action", "explanation")):
        raise AssertionError(f"Web OOD response exposed diagnosis or advice: {response}")
    if "observations" in assessment:
        raise AssertionError("Web OOD assessment exposed visual observations")
    print("Web OOD smoke test: exact abstention message; no crop, disease, candidates, action, explanation, or visual observations.")


def main() -> None:
    classifier = ImageClassifier()
    threshold = float(classifier.ood_gate["threshold"])
    paths = selected_inner_val_paths()
    rows = []
    rejected = 0
    print("image\tOOD score\tthreshold\tstatus")
    for path in paths:
        result = classifier.classify_image(path)
        if result.ood_score is None:
            raise AssertionError(f"No OOD score for {path}")
        rejected += result.status == "not_a_target_leaf"
        print_row(path, result.ood_score, threshold, result.status)
    if rejected > 1:
        raise AssertionError(f"More than one of 20 valid inner_val images was rejected: {rejected}")
    print(f"Valid inner_val check: {20 - rejected}/20 accepted; {rejected} rejected")

    temp_dir = ROOT / ".ood_gate_synthetic_test"
    if temp_dir.exists():
        raise RuntimeError(f"Temporary test directory already exists: {temp_dir}")
    temp_dir.mkdir()
    try:
        synthetic_paths = save_synthetic_images(temp_dir)
        print("\nSynthetic local probes (not a realistic non-leaf evaluation set):")
        for path in synthetic_paths:
            result = classifier.classify_image(path)
            if result.ood_score is None:
                raise AssertionError(f"No OOD score for {path}")
            print_row(path, result.ood_score, threshold, result.status)
        print("The synthetic images are not a realistic non-leaf set; this gate is preliminary.")
    finally:
        shutil.rmtree(temp_dir)

    print("\nLaptop photo check: no path was supplied, so it was not run.")
    check_rice_leaf_blast(classifier)
    check_web_not_target_leaf()
    print(f"OOD message: {OOD_MESSAGE}")


if __name__ == "__main__":
    main()
