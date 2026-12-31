"""Measure v7 pipeline latency on a seeded inner_val sample; never train or tune."""

from __future__ import annotations

import csv
import ctypes
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import image_classifier as classifier_module  # noqa: E402
import tensorflow as tf  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from dose_gate import sanitize  # noqa: E402
from explainability import build_why_this_result  # noqa: E402
from image_classifier import ImageClassifier, LABEL_MAP, OOD_MESSAGE, load_image  # noqa: E402
from llm_responder import (  # noqa: E402
    GeminiClient,
    LLMConfig,
    generate_healthy_response,
    generate_response,
)
from rag_retrieval import HybridRetriever, get_evidence  # noqa: E402
from recommendation_engine import build_recommendation  # noqa: E402
from safety_policy import apply_crop_consistency, crop_mismatch_message  # noqa: E402
from weather_provider import MockWeatherProvider  # noqa: E402


SPLIT_ROOT = ROOT.parent / "New_Data_split_v3" / "inner_val"
KB_PATH = ROOT / "Full_KB_Dataset.csv"
OUTPUT_DIR = ROOT / "experiment_results_v4" / "final_pipeline_v7"
RAW_PATH = OUTPUT_DIR / "latency_final_raw.csv"
SUMMARY_PATH = OUTPUT_DIR / "latency_final_summary.txt"
SEED = 42
IMAGE_COUNT = 50
WARMUP_COUNT = 3
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SCHEMA = (
    "stage",
    "sample_number",
    "status",
    "crop",
    "disease",
    "image_path",
    "elapsed_ms",
    "measurement_status",
    "notes",
)
STAGES = (
    "model_load",
    "image_load_preprocessing",
    "classifier_inference_calibration",
    "ood_gate",
    "safety_policy",
    "grad_cam",
    "kb_retrieval",
    "recommendation",
    "dose_gate",
    "why_this_result",
    "total_end_to_end_without_llm",
    "llm_response_generation",
    "total_end_to_end_with_llm",
)


def _image_paths() -> tuple[list[Path], int]:
    if not SPLIT_ROOT.is_dir():
        raise FileNotFoundError(f"inner_val split not found: {SPLIT_ROOT}")
    paths = sorted(
        path.resolve()
        for path in SPLIT_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(paths) < IMAGE_COUNT:
        raise ValueError(f"Expected at least {IMAGE_COUNT} inner_val images, found {len(paths)}.")
    if any(SPLIT_ROOT.resolve() not in path.parents for path in paths):
        raise RuntimeError("Image enumeration escaped the inner_val split.")
    return random.Random(SEED).sample(paths, IMAGE_COUNT), len(paths)


def _label_for_path(path: Path) -> str:
    label = path.parent.name
    if label not in LABEL_MAP:
        raise ValueError(f"Unrecognized inner_val class directory: {label!r}")
    return label


def _crop_for_label(label: str) -> str:
    return LABEL_MAP[label][0]


def _append(
    rows: list[dict[str, str]],
    stage: str,
    sample_number: str,
    elapsed_ms: float | None,
    *,
    status: str = "",
    crop: str = "",
    disease: str = "",
    image_path: str = "",
    measurement_status: str = "measured",
    notes: str = "",
) -> None:
    rows.append({
        "stage": stage,
        "sample_number": sample_number,
        "status": status,
        "crop": crop,
        "disease": disease,
        "image_path": image_path,
        "elapsed_ms": "" if elapsed_ms is None else f"{elapsed_ms:.6f}",
        "measurement_status": measurement_status,
        "notes": notes,
    })


def _timed(function):
    started = time.perf_counter()
    value = function()
    return value, (time.perf_counter() - started) * 1000.0


def _policy_only(
    classifier: ImageClassifier,
    path: Path,
    image: np.ndarray,
    raw_probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    ood_score: float | None,
):
    original_loader = classifier_module.load_image
    original_ood = classifier._ood_score
    original_predict = classifier.model.predict
    original_calibrate = classifier._calibrate
    try:
        classifier_module.load_image = lambda _path: image
        classifier._ood_score = lambda _image: ood_score
        classifier.model.predict = lambda _batch, verbose=0: raw_probabilities.reshape(1, -1)
        classifier._calibrate = lambda _raw: calibrated_probabilities
        started = time.perf_counter()
        result = classifier.classify_image(str(path), explain=False)
        elapsed = (time.perf_counter() - started) * 1000.0
        return result, elapsed
    finally:
        classifier_module.load_image = original_loader
        classifier._ood_score = original_ood
        classifier.model.predict = original_predict
        classifier._calibrate = original_calibrate


def _record_not_applicable(
    rows: list[dict[str, str]],
    stage: str,
    sample_number: int,
    status: str,
    crop: str,
    disease: str,
    path: Path,
    reason: str,
) -> None:
    _append(
        rows, stage, str(sample_number), None,
        status=status, crop=crop, disease=disease, image_path=str(path),
        measurement_status="not_applicable", notes=reason,
    )


def _process_image(
    path: Path,
    sample_number: int,
    classifier: ImageClassifier,
    gradcam_helper: Any,
    retriever: HybridRetriever,
    raw_rows: list[dict[str, str]] | None,
) -> tuple[dict[str, Any], float]:
    rowset = raw_rows if raw_rows is not None else []
    label = _label_for_path(path)
    declared_crop = _crop_for_label(label)
    total_started = time.perf_counter()

    image, load_ms = _timed(lambda: load_image(str(path)))
    ood_score, ood_ms = _timed(lambda: classifier._ood_score(image))

    def infer_and_calibrate():
        outputs = np.asarray(
            classifier.model.predict(np.expand_dims(image, axis=0), verbose=0)[0],
            dtype=np.float64,
        )
        total = float(outputs.sum())
        if total <= 0:
            raise ValueError("Classifier returned probabilities with zero total.")
        raw = outputs / total
        calibrated = classifier._calibrate(raw)
        return raw, calibrated

    (raw_probabilities, calibrated_probabilities), inference_ms = _timed(infer_and_calibrate)
    result, policy_ms = _policy_only(
        classifier,
        path,
        image,
        raw_probabilities,
        calibrated_probabilities,
        ood_score,
    )
    predicted_crop = result.crop or declared_crop
    predicted_disease = result.disease or (
        LABEL_MAP[result.raw_label][1] if result.raw_label in LABEL_MAP else ""
    )
    status = result.status
    actual_crop = predicted_crop

    def record(stage: str, elapsed: float, disease: str = predicted_disease, notes: str = ""):
        if raw_rows is not None:
            _append(
                rowset,
                stage,
                str(sample_number),
                elapsed,
                status=status,
                crop=actual_crop,
                disease=disease,
                image_path=str(path),
                notes=notes,
            )

    record("image_load_preprocessing", load_ms, notes="TensorFlow file decode and resize to 224x224.")
    record("ood_gate", ood_ms, notes="Production classifier _ood_score; score only, excluding policy branch.")
    record("classifier_inference_calibration", inference_ms, notes="Production model forward, normalization, temperature calibration.")
    record("safety_policy", policy_ms, notes="Production classify_image status/candidate routing with cached forward/OOD outputs.")

    _, gradcam_ms = _timed(
        lambda: gradcam_helper.explain_image(
            classifier.model,
            classifier.class_names,
            str(path),
            T=classifier.temperature,
        )
    )
    record("grad_cam", gradcam_ms, notes="Production explain_gradcam helper, including its decode/resize.")

    status = apply_crop_consistency(status, predicted_crop, declared_crop)
    if status == "crop_mismatch":
        actual_crop = predicted_crop
    if status in {"not_a_target_leaf", "crop_mismatch", "healthy"}:
        disease_query = ""
    elif result.candidate_diseases and result.status in {"needs_confirmation", "uncertain"}:
        disease_query = result.candidate_diseases[0][0]
    else:
        disease_query = predicted_disease

    verdict = None
    recommendation = None
    if status not in {"not_a_target_leaf", "crop_mismatch", "healthy"} and disease_query:
        (verdict, retrieval_ms) = _timed(
            lambda: get_evidence(retriever, crop=predicted_crop, disease=disease_query)
        )
        record("kb_retrieval", retrieval_ms, disease=disease_query, notes="Exact production HybridRetriever/get_evidence lookup.")
        if verdict.status == "verified":
            (recommendation, recommendation_ms) = _timed(
                lambda: build_recommendation(
                    verdict,
                    weather=MockWeatherProvider(rain_expected=False),
                    lat=0.0,
                    lon=0.0,
                )
            )
            record("recommendation", recommendation_ms, disease=disease_query, notes="Production optimizer with mocked no-rain weather.")
            candidate_actions = recommendation.candidate_actions
            def run_dose_gate():
                for action in candidate_actions:
                    feature = "pesticides" if action.action_type == "pesticide" else "physical_biological"
                    sanitize(feature, action.text, action.dosage_status)
            _, dose_ms = _timed(run_dose_gate)
            record("dose_gate", dose_ms, disease=disease_query, notes="Production sanitize on each candidate action.")
        else:
            _record_not_applicable(
                rowset, "recommendation", sample_number, status, actual_crop, disease_query,
                path, "Exact KB evidence was not verified."
            ) if raw_rows is not None else None
            _record_not_applicable(
                rowset, "dose_gate", sample_number, status, actual_crop, disease_query,
                path, "No verified recommendation/candidate actions."
            ) if raw_rows is not None else None
    elif raw_rows is not None:
        reason = (
            "OOD result; downstream advice stages are skipped."
            if status == "not_a_target_leaf"
            else "Crop-consistency gate or healthy result; no disease recommendation stage."
        )
        for stage in ("kb_retrieval", "recommendation", "dose_gate"):
            _record_not_applicable(
                rowset, stage, sample_number, status, actual_crop, disease_query, path, reason
            )

    existing_message = (
        OOD_MESSAGE
        if status == "not_a_target_leaf"
        else crop_mismatch_message(predicted_crop, declared_crop)
        if status == "crop_mismatch"
        else None
    )
    panel_disease = disease_query if status not in {"healthy", "not_a_target_leaf", "crop_mismatch"} else None
    assessment = {
        "status": status,
        "crop": predicted_crop if status not in {"crop_mismatch", "not_a_target_leaf"} else None,
        "disease": panel_disease,
        "candidates": [disease_query] if disease_query else [],
    }
    (_, why_ms) = _timed(
        lambda: build_why_this_result(
            assessment,
            status,
            predicted_crop if status not in {"crop_mismatch", "not_a_target_leaf"} else None,
            panel_disease,
            retriever,
            existing_message=existing_message,
        )
    )
    record("why_this_result", why_ms, disease=panel_disease or "")

    total_ms = (time.perf_counter() - total_started) * 1000.0
    record("total_end_to_end_without_llm", total_ms, notes="Image load through policy, Grad-CAM, crop gate, retrieval/recommendation/dose gate when applicable, and why panel.")
    summary = {
        "path": path,
        "label": label,
        "status": status,
        "crop": predicted_crop,
        "disease": disease_query or predicted_disease,
        "verdict": verdict,
        "recommendation": recommendation,
        "confidence": result.confidence,
        "raw_label": result.raw_label,
        "total_ms": total_ms,
    }
    return summary, total_ms


def _hardware() -> tuple[str, int]:
    cpu = platform.processor() or platform.uname().processor or "unknown CPU"
    memory_bytes = 0
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory_bytes = int(status.ullTotalPhys)
    except (AttributeError, OSError):
        memory_bytes = 0
    gpu_names: list[str] = []
    powershell = os.environ.get("SystemRoot", r"C:\Windows") + r"\System32\WindowsPowerShell\v1.0\powershell.exe"
    try:
        completed = subprocess.run(
            [
                powershell, "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name | Select-Object -First 1)",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            cpu = completed.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        completed = subprocess.run(
            [
                powershell, "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode == 0:
            gpu_names = [name.strip() for name in completed.stdout.split(";") if name.strip()]
    except (OSError, subprocess.TimeoutExpired):
        gpu_names = []
    gpu = "; ".join(gpu_names) if gpu_names else "none reported"
    return f"CPU={cpu}; RAM={memory_bytes / (1024**3):.2f} GiB; GPU={gpu}; OS={platform.platform()}", memory_bytes


def _stats(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    values: dict[str, list[float]] = {}
    for row in rows:
        if row["measurement_status"] != "measured" or not row["elapsed_ms"]:
            continue
        values.setdefault(row["stage"], []).append(float(row["elapsed_ms"]))
    output = []
    for stage in STAGES:
        items = values.get(stage, [])
        if not items:
            continue
        output.append({
            "stage": stage,
            "n": len(items),
            "mean_ms": mean(items),
            "median_ms": median(items),
            "p95_ms": float(np.percentile(np.asarray(items, dtype=np.float64), 95)),
            "max_ms": max(items),
        })
    return output


def _llm_measurements(
    classifier_results: list[dict[str, Any]],
    raw_rows: list[dict[str, str]],
) -> str:
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        for index, item in enumerate(classifier_results, start=1):
            _append(
                raw_rows,
                "llm_response_generation",
                str(index),
                None,
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                measurement_status="not_measured",
                notes="Production Gemini API key unavailable; no mock timing substituted.",
            )
            _append(
                raw_rows,
                "total_end_to_end_with_llm",
                str(index),
                None,
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                measurement_status="not_measured",
                notes="LLM-routed total unavailable because the production API key was unavailable.",
            )
        return (
            "LLM stage and total with LLM not measured: production API key was unavailable "
            "in the process/.env; no mock timing or network call was used."
        )

    client = GeminiClient(LLMConfig(api_key=api_key))
    llm_count = 0
    failed = False
    failure_details = ""
    for index, item in enumerate(classifier_results, start=1):
        if item["status"] == "healthy":
            generate = lambda: generate_healthy_response(
                crop=item["crop"],
                confidence=item["confidence"],
                farmer_question="Please advise about this plant.",
                llm_client=client,
                raw_label=item["raw_label"],
            )
            llm_route = "healthy"
        elif item["verdict"] is not None and item["verdict"].status == "verified":
            generate = lambda: generate_response(
                item["verdict"],
                item["recommendation"],
                f"Please advise on {item['disease']}.",
                client,
                photo_context=True,
            )
            llm_route = "verified_evidence"
        else:
            _append(
                raw_rows,
                "llm_response_generation",
                str(index),
                None,
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                measurement_status="not_applicable",
                notes="The static safety path does not invoke the LLM for this status.",
            )
            _append(
                raw_rows,
                "total_end_to_end_with_llm",
                str(index),
                item["total_ms"],
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                notes="No LLM call is made for this static safety path; equals its no-LLM total.",
            )
            continue
        try:
            _, llm_ms = _timed(generate)
            llm_count += 1
            _append(
                raw_rows,
                "llm_response_generation",
                str(index),
                llm_ms,
                status=llm_route,
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                notes="Production Gemini response; response content not recorded.",
            )
            _append(
                raw_rows,
                "total_end_to_end_with_llm",
                str(index),
                item["total_ms"] + llm_ms,
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                notes="Measured no-LLM pipeline total plus this image's measured production LLM response duration.",
            )
        except Exception as error:
            failed = True
            failure_details = f"sample {index} ({type(error).__name__})"
            _append(
                raw_rows,
                "llm_response_generation",
                str(index),
                None,
                status=llm_route,
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                measurement_status="error",
                notes=f"LLM call failed ({type(error).__name__}); sensitive details omitted; stopped further calls.",
            )
            _append(
                raw_rows,
                "total_end_to_end_with_llm",
                str(index),
                None,
                status=item["status"],
                crop=item["crop"],
                disease=item["disease"],
                image_path=str(item["path"]),
                measurement_status="error",
                notes="Full total cannot include a failed/unmeasured LLM stage.",
            )
            break
    if failed:
        completed = {
            int(row["sample_number"])
            for row in raw_rows
            if row["stage"] == "llm_response_generation"
            and row["measurement_status"] in {"measured", "not_applicable", "error"}
        }
        for index, item in enumerate(classifier_results, start=1):
            if index in completed:
                continue
            for stage in ("llm_response_generation", "total_end_to_end_with_llm"):
                _append(
                    raw_rows,
                    stage,
                    str(index),
                    None,
                    status=item["status"],
                    crop=item["crop"],
                    disease=item["disease"],
                    image_path=str(item["path"]),
                    measurement_status="not_measured",
                    notes="Stopped after a production LLM error; no fallback timing used.",
                )
        return (
            f"LLM measurement incomplete: stopped at {failure_details}; "
            f"{llm_count} responses succeeded; error details omitted."
        )
    return (
        f"Measured {llm_count} production LLM responses for statuses that route through the LLM; "
        "static safety paths are marked not applicable. No prompts, answers, credentials, "
        "or key values were written."
    )


def main() -> None:
    paths, available_image_count = _image_paths()
    cpu_gpu_line, memory_bytes = _hardware()
    load_started = time.perf_counter()
    classifier = ImageClassifier()
    model_load_ms = (time.perf_counter() - load_started) * 1000.0
    retriever = HybridRetriever(str(KB_PATH))
    gradcam_helper = classifier._load_explanation_helper()
    raw_rows: list[dict[str, str]] = []
    _append(
        raw_rows,
        "model_load",
        "one_time",
        model_load_ms,
        notes="Production ImageClassifier model, labels, OOD gate and temperature loaded once.",
    )

    # Three end-to-end warmups use inner_val images but are excluded from raw timings.
    for warmup_number, path in enumerate(paths[:WARMUP_COUNT], start=1):
        _process_image(path, -warmup_number, classifier, gradcam_helper, retriever, None)

    results: list[dict[str, Any]] = []
    for index, path in enumerate(paths, start=1):
        result, _total = _process_image(
            path, index, classifier, gradcam_helper, retriever, raw_rows
        )
        results.append(result)

    llm_note = _llm_measurements(results, raw_rows)
    with RAW_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEMA)
        writer.writeheader()
        writer.writerows(raw_rows)

    stats = _stats(raw_rows)
    lines = [
        "Final v7 pipeline latency — local measurement from inner_val images only",
        f"Sample seed={SEED}; sample size={IMAGE_COUNT}; warm-up runs={WARMUP_COUNT} (excluded from all reported timings).",
        f"Inner_val image files available={available_image_count}; selected images are stored in latency_final_raw.csv.",
        "For crop consistency during this timing run, declared crop is taken from each inner_val class directory (declared crop equals the true crop).",
        "No validation-split images or labels were used.",
        f"Hardware: {cpu_gpu_line}; Python={platform.python_version()}; TensorFlow={tf.__version__}; TensorFlow-visible GPUs={len(tf.config.list_physical_devices('GPU'))}.",
        "",
        "Stage timing summary (ms; p95 uses NumPy linear percentile):",
        "stage | n | mean | median | p95 | max",
        "--- | ---: | ---: | ---: | ---: | ---:",
    ]
    for item in stats:
        lines.append(
            f"{item['stage']} | {item['n']} | {item['mean_ms']:.3f} | "
            f"{item['median_ms']:.3f} | {item['p95_ms']:.3f} | {item['max_ms']:.3f}"
        )
    lines.extend([
        "",
        f"LLM: {llm_note}",
    ])
    lines.extend([
        "",
        "Per-image total_end_to_end_without_llm covers image loading/preprocessing, OOD score, model forward and calibration, production classifier safety-policy routing, Grad-CAM, crop-consistency, exact KB retrieval, recommendation and separate dose-gate sanitization when applicable, and why-panel construction.",
        "Classifier forward/calibration and OOD timings are isolated; safety_policy timing calls production classify_image with the already-measured outputs cached, so inference is not included twice.",
        "Grad-CAM helper timing includes its own image decode/resize, matching the production helper.",
        "Dose-gate timings invoke the production sanitize function over recommendation candidate actions; build_recommendation itself also sanitizes evidence as part of its production path.",
        "For LLM-routed rows, total_end_to_end_with_llm is the measured no-LLM per-image pipeline total plus that image's measured LLM response duration; static routes that do not call the LLM retain their no-LLM total.",
        f"Model load is a one-time measurement: {model_load_ms:.3f} ms. System RAM reported by Windows: {memory_bytes/(1024**3):.2f} GiB.",
        "No API key values, prompts, or generated LLM responses are stored.",
        "Raw measurements: latency_final_raw.csv.",
    ])
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nLatency table")
    print("stage | mean | median | p95 | max (ms)")
    for item in stats:
        print(
            f"{item['stage']} | {item['mean_ms']:.3f} | {item['median_ms']:.3f} | "
            f"{item['p95_ms']:.3f} | {item['max_ms']:.3f}"
        )
    print(f"\nHardware: {cpu_gpu_line}; Python={platform.python_version()}; TensorFlow={tf.__version__}")
    print("Files written:")
    print(RAW_PATH.relative_to(ROOT))
    print(SUMMARY_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
