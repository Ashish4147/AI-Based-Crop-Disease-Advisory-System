"""Measure final-pipeline stages on a seeded sample of frozen validation rows."""

from __future__ import annotations

import csv
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
PREDICTIONS_PATH = (
    ROOT
    / "experiment_results_v4"
    / "final_validation_v5"
    / "final_validation_predictions.csv"
)
RAW_PATH = OUTPUT_DIR / "latency_final_raw.csv"
SUMMARY_PATH = OUTPUT_DIR / "latency_final_summary.txt"
SEED = 20261022
PER_STATUS = 10
STATUS_ORDER = (
    "direct_match",
    "healthy",
    "needs_confirmation",
    "uncertain",
    "not_a_target_leaf",
)

sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from explainability import build_explanation, build_why_this_result
from image_classifier import (
    EXPECTED_CLASS_NAMES,
    LABEL_MAP,
    OOD_MESSAGE,
    ImageClassifier,
    load_image,
)
from llm_responder import GeminiClient, LLMConfig, MockLLMClient, generate_response
from rag_retrieval import HybridRetriever, get_evidence
from recommendation_engine import build_recommendation
from safety_policy import (
    apply_crop_consistency,
    build_unconfirmed_response,
    crop_mismatch_message,
)
from weather_provider import MockWeatherProvider


TIME_PATTERN = re.compile(
    r"^\s*(?P<class_label>[^:;]+?)\s*:\s*(?P<probability>[0-9]+(?:\.[0-9]+)?)\s*$"
)


def _sample_rows() -> tuple[list[dict[str, str]], dict[str, int]]:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Validation predictions CSV missing: {PREDICTIONS_PATH}")
    with PREDICTIONS_PATH.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "true", "top-1", "status", "candidates"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "final_validation_predictions.csv must contain path, true, top-1, status, and candidates."
            )
        rows = list(reader)
    if len(rows) != 7568:
        raise ValueError(f"Expected 7,568 frozen validation rows, found {len(rows)}.")
    counts = {status: sum(row["status"] == status for row in rows) for status in STATUS_ORDER}
    unknown = sorted({row["status"] for row in rows} - set(STATUS_ORDER))
    if unknown:
        raise ValueError(f"Unexpected prediction statuses in validation CSV: {unknown!r}")

    rng = random.Random(SEED)
    sampled: list[dict[str, str]] = []
    for status in STATUS_ORDER:
        eligible = [row for row in rows if row["status"] == status]
        selected = rng.sample(eligible, min(PER_STATUS, len(eligible)))
        sampled.extend(selected)
    return sampled, counts


def _resolve_image_path(path_text: str) -> Path:
    raw_path = Path(path_text)
    if raw_path.is_absolute():
        resolved = raw_path.resolve()
    else:
        resolved = (ROOT.parent / raw_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Sampled validation image is missing: {resolved}")
    return resolved


def _parse_candidates(value: str, row_number: int) -> list[tuple[str, float]]:
    text = str(value or "").strip()
    if not text:
        return []
    parsed: list[tuple[str, float]] = []
    for item in text.split(";"):
        match = TIME_PATTERN.fullmatch(item)
        if match is None:
            raise ValueError(
                "Unparseable candidates value in validation CSV row "
                f"{row_number}: {text!r}; expected 'Class label:probability; Class label:probability'."
            )
        label = match.group("class_label").strip()
        if label not in LABEL_MAP:
            raise ValueError(
                f"Unknown classifier candidate label in validation CSV row {row_number}: {label!r}."
            )
        parsed.append((label, float(match.group("probability"))))
    return parsed


def _app_startup_ms() -> float:
    child_code = (
        "import time; started=time.perf_counter(); import web_app; "
        "print('APP_IMPORT_SECONDS=' + str(time.perf_counter() - started))"
    )
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-B", "-c", child_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if completed.returncode != 0:
        raise RuntimeError(
            "Isolated web_app startup measurement failed "
            f"(exit code {completed.returncode}; stderr withheld)."
        )
    marker = next(
        (
            line.split("=", 1)[1].strip()
            for line in completed.stdout.splitlines()
            if line.startswith("APP_IMPORT_SECONDS=")
        ),
        None,
    )
    if marker is None:
        raise RuntimeError("Isolated web_app startup did not return its timing marker.")
    try:
        import_seconds = float(marker)
    except ValueError as error:
        raise RuntimeError("Invalid app startup timing marker.") from error
    return max(elapsed_ms, import_seconds * 1000.0)


def _add_elapsed(
    raw_rows: list[dict[str, str]],
    stage: str,
    started: float,
    *,
    case_group: str = "",
    sample_number: str = "",
    status: str = "",
    crop: str = "",
    disease: str = "",
    image_path: str = "",
    notes: str = "",
) -> None:
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    raw_rows.append({
        "stage": stage,
        "case_group": case_group,
        "sample_number": sample_number,
        "status": status,
        "crop": crop,
        "disease": disease,
        "image_path": image_path,
        "elapsed_ms": f"{elapsed_ms:.6f}",
        "notes": notes,
    })


def _record_stage(
    raw_rows: list[dict[str, str]],
    stage: str,
    function,
    *,
    sample: dict[str, str],
    sample_number: int,
    crop: str = "",
    disease: str = "",
    notes: str = "",
):
    started = time.perf_counter()
    result = function()
    _add_elapsed(
        raw_rows,
        stage,
        started,
        case_group="validation_sample",
        sample_number=str(sample_number),
        status=sample["status"],
        crop=crop,
        disease=disease,
        image_path=sample["_resolved_path"],
        notes=notes,
    )
    return result


def _measure_llm_calls(
    raw_rows: list[dict[str, str]],
    retriever: HybridRetriever,
    documents: list[Any],
) -> tuple[str, list[dict[str, Any]]]:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    client: Any = GeminiClient(LLMConfig(api_key=api_key)) if api_key else MockLLMClient()
    if not api_key:
        return "SKIPPED: production LLM key is unavailable; no model calls were made.", []

    no_dose_status = [
        document
        for document in documents
        if not str(document.feature_dosage.get("pesticides", "")).strip().casefold().startswith("available")
    ]
    verified_status = [
        document
        for document in documents
        if str(document.feature_dosage.get("pesticides", "")).strip().casefold().startswith("available")
    ]
    if len(no_dose_status) < 5 or not verified_status:
        raise ValueError(
            "Cannot form five dose-gated and five available-dose LLM samples from the production KB."
        )
    cases: list[tuple[str, Any]] = [
        ("dose_gated", document) for document in no_dose_status[:5]
    ]
    for index in range(5):
        cases.append(("dose_verified", verified_status[index % len(verified_status)]))

    results: list[dict[str, Any]] = []
    failures: list[str] = []
    weather = MockWeatherProvider(rain_expected=False)
    for index, (group, document) in enumerate(cases, start=1):
        disease = f"{document.crop} {document.disease}"
        call_started = time.perf_counter()
        try:
            verdict = get_evidence(retriever, crop=document.crop, disease=document.disease)
            if verdict.status != "verified":
                raise RuntimeError("Exact KB evidence was not verified.")
            recommendation = build_recommendation(
                verdict,
                weather=weather,
                lat=0.0,
                lon=0.0,
            )
            assessment = {
                "status": "direct_match",
                "crop": document.crop,
                "disease": document.disease,
                "identification_source": "cnn",
                "confidence": None,
            }
            build_explanation(assessment, verdict, recommendation)
            build_why_this_result(
                assessment,
                "direct_match",
                document.crop,
                document.disease,
                retriever,
            )
            llm_started = time.perf_counter()
            generate_response(
                verdict,
                recommendation,
                f"Please advise on {document.disease}.",
                client,
                photo_context=True,
            )
            llm_elapsed_ms = (time.perf_counter() - llm_started) * 1000.0
            end_to_end_ms = (time.perf_counter() - call_started) * 1000.0
            results.append({
                "call": index,
                "group": group,
                "disease": disease,
                "llm_elapsed_ms": llm_elapsed_ms,
                "end_to_end_ms": end_to_end_ms,
                "status": "success",
            })
            raw_rows.append({
                "stage": "llm_generate_response",
                "case_group": group,
                "sample_number": str(index),
                "status": "success",
                "crop": document.crop,
                "disease": disease,
                "image_path": "",
                "elapsed_ms": f"{llm_elapsed_ms:.6f}",
                "notes": "One production GeminiClient.generate_response invocation; no web search.",
            })
            raw_rows.append({
                "stage": "confirm_click_end_to_end",
                "case_group": group,
                "sample_number": str(index),
                "status": "success",
                "crop": document.crop,
                "disease": disease,
                "image_path": "",
                "elapsed_ms": f"{end_to_end_ms:.6f}",
                "notes": "Local retrieval, recommendation, explanation/why panel, and one production LLM response; simulated no-rain weather; no web search.",
            })
        except Exception as error:
            failure_type = type(error).__name__
            failures.append(f"call {index} ({group}, {disease}): {failure_type}")
            elapsed_ms = (time.perf_counter() - call_started) * 1000.0
            raw_rows.append({
                "stage": "llm_generate_response",
                "case_group": group,
                "sample_number": str(index),
                "status": f"error:{failure_type}",
                "crop": document.crop,
                "disease": disease,
                "image_path": "",
                "elapsed_ms": f"{elapsed_ms:.6f}",
                "notes": "LLM call failed; error detail omitted.",
            })
            break
    if failures:
        return (
            f"INCOMPLETE: stopped after an LLM-path error ({failures[0]}); "
            f"{len(results)} successful calls, {len(cases) - len(results)} remaining calls not made.",
            results,
        )
    if len(results) != 10:
        raise AssertionError(f"Expected 10 successful LLM calls, completed {len(results)}.")
    return (
        "Completed 10 production LLM response invocations: 5 dose-gated and 5 dose-verified "
        f"({len(verified_status)} unique available-dose KB diseases; repeated samples only as required). "
        "No web search/evidence API was used. Retry-level outbound Gemini HTTP attempts were not instrumented.",
        results,
    )


def _percentile_95(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot calculate p95 for an empty measurement set.")
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


def _timing_summary(raw_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in raw_rows:
        try:
            value = float(row["elapsed_ms"])
        except (TypeError, ValueError):
            continue
        if row["status"].startswith("error:"):
            continue
        grouped.setdefault((row["stage"], row["case_group"]), []).append(value)
    return [
        {
            "stage": stage,
            "case_group": group,
            "n": len(values),
            "median_ms": median(values),
            "p95_ms": _percentile_95(values),
        }
        for (stage, group), values in sorted(grouped.items())
    ]


def _summary_text(
    sampled: list[dict[str, str]],
    status_counts: dict[str, int],
    raw_rows: list[dict[str, str]],
    llm_note: str,
    llm_results: list[dict[str, Any]],
    app_startup_ms: float,
) -> str:
    timings = _timing_summary(raw_rows)
    lines = [
        "Final pipeline latency (local measurements; validation rows sampled from frozen CSV)",
        f"Seed: {SEED}; per-status target: {PER_STATUS}; sampled images: {len(sampled)}.",
        "Validation images were sampled only for latency measurement; no validation labels were used to tune policy or thresholds.",
        "Sampling counts available in final_validation_predictions.csv: "
        + ", ".join(f"{status}={status_counts[status]}" for status in STATUS_ORDER)
        + ".",
        "Sampled cases: " + ", ".join(
            f"{status}={sum(row['status'] == status for row in sampled)}"
            for status in STATUS_ORDER
        )
        + ".",
        "",
        "Stage timings (milliseconds; p95 is the 95th percentile; n is measured samples):",
        "stage | case group | n | median ms | p95 ms",
        "--- | --- | ---: | ---: | ---:",
    ]
    for row in timings:
        lines.append(
            f"{row['stage']} | {row['case_group'] or 'one-time'} | {row['n']} | "
            f"{row['median_ms']:.3f} | {row['p95_ms']:.3f}"
        )
    lines.extend([
        "",
        f"App startup (fresh subprocess, web_app import including its one-time model load): {app_startup_ms:.3f} ms.",
        "HYPERBOLIC_TIEBREAK_ENABLED is false; app startup does not train the hyperbolic embedder.",
        "",
        "LLM latency:",
        llm_note,
    ])
    if llm_results:
        for group in ("dose_gated", "dose_verified"):
            values = [item["llm_elapsed_ms"] for item in llm_results if item["group"] == group]
            end_to_end = [item["end_to_end_ms"] for item in llm_results if item["group"] == group]
            if values:
                lines.append(
                    f"- {group}: n={len(values)}, median={median(values):.3f} ms, "
                    f"p95={_percentile_95(values):.3f} ms; confirm-click end-to-end "
                    f"median={median(end_to_end):.3f} ms, p95={_percentile_95(end_to_end):.3f} ms."
                )
        all_llm = [item["llm_elapsed_ms"] for item in llm_results]
        all_end_to_end = [item["end_to_end_ms"] for item in llm_results]
        lines.append(
            f"- all successful calls: n={len(all_llm)}, median={median(all_llm):.3f} ms, "
            f"p95={_percentile_95(all_llm):.3f} ms; confirm-click end-to-end "
            f"median={median(all_end_to_end):.3f} ms, p95={_percentile_95(all_end_to_end):.3f} ms."
        )
    lines.extend([
        "",
        "Confirm-click end-to-end timing comprises exact local KB retrieval, production recommendation, explanation and why panel construction, plus one production LLM response. It uses simulated no-rain weather and excludes external web evidence/search.",
        "Grad-CAM timing uses the production explain_image helper, including that helper's image decode/resize.",
        "LLM response text, prompts, credentials, and API-key values are not written to the raw CSV or summary.",
        "Per-image measurements and stage eligibility notes are in latency_final_raw.csv.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    if RAW_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError("Refusing to overwrite an existing latency output.")

    sampled, status_counts = _sample_rows()
    raw_rows: list[dict[str, str]] = []
    model_load_started = time.perf_counter()
    classifier = ImageClassifier()
    _add_elapsed(
        raw_rows,
        "model_load",
        model_load_started,
        case_group="one_time",
        sample_number="1",
        notes="ImageClassifier initialization; one model instance.",
    )
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))

    for row in sampled:
        row["_resolved_path"] = str(_resolve_image_path(row["path"]))
    preprocessed = [load_image(row["_resolved_path"]) for row in sampled]
    gradcam_helper = classifier._load_explanation_helper()

    # Warm up framework execution before timing the 50 requested per-image samples.
    classifier.model.predict(np.expand_dims(preprocessed[0], axis=0), verbose=0)
    classifier._ood_score(preprocessed[0])
    gradcam_helper.explain_image(
        classifier.model,
        classifier.class_names,
        sampled[0]["_resolved_path"],
        T=classifier.temperature,
    )

    for index, (row, image) in enumerate(zip(sampled, preprocessed), start=1):
        predicted_label = row["top-1"].strip()
        if predicted_label not in LABEL_MAP:
            raise ValueError(f"Unknown top-1 classifier label in sample {index}: {predicted_label!r}")
        predicted_crop, predicted_disease = LABEL_MAP[predicted_label]
        true_label = row["true"].strip()
        if true_label not in LABEL_MAP:
            raise ValueError(f"Unknown true classifier label in sample {index}: {true_label!r}")
        declared_crop = LABEL_MAP[true_label][0]
        parsed_candidates = _parse_candidates(row["candidates"], index)
        if row["status"] in {"needs_confirmation", "uncertain"} and not parsed_candidates:
            raise ValueError(f"Empty candidate list for {row['status']} sample {index}.")

        sample_number = index
        image_path = row["_resolved_path"]
        forward_start = time.perf_counter()
        classifier.model.predict(np.expand_dims(image, axis=0), verbose=0)
        _add_elapsed(
            raw_rows,
            "classifier_forward_per_image",
            forward_start,
            case_group="validation_sample",
            sample_number=str(sample_number),
            status=row["status"],
            crop=predicted_crop,
            disease=predicted_disease,
            image_path=image_path,
        )

        ood_started = time.perf_counter()
        ood_value = classifier._ood_score(image)
        _add_elapsed(
            raw_rows,
            "ood_score",
            ood_started,
            case_group="validation_sample",
            sample_number=str(sample_number),
            status=row["status"],
            crop=predicted_crop,
            disease=predicted_disease,
            image_path=image_path,
            notes="score_present" if ood_value is not None else "OOD gate unavailable",
        )

        gradcam_started = time.perf_counter()
        gradcam_helper.explain_image(
            classifier.model,
            classifier.class_names,
            image_path,
            T=classifier.temperature,
        )
        _add_elapsed(
            raw_rows,
            "grad_cam",
            gradcam_started,
            case_group="validation_sample",
            sample_number=str(sample_number),
            status=row["status"],
            crop=predicted_crop,
            disease=predicted_disease,
            image_path=image_path,
        )

        crop_started = time.perf_counter()
        gated_status = apply_crop_consistency(
            row["status"],
            predicted_crop,
            declared_crop,
        )
        _add_elapsed(
            raw_rows,
            "crop_consistency",
            crop_started,
            case_group="validation_sample",
            sample_number=str(sample_number),
            status=row["status"],
            crop=predicted_crop,
            disease=predicted_disease,
            image_path=image_path,
            notes=f"declared_crop_from_true_label={declared_crop}; result={gated_status}",
        )

        candidate_pairs = [
            (LABEL_MAP[label][1], probability)
            for label, probability in parsed_candidates
            if LABEL_MAP[label][0] == predicted_crop
        ]
        assessment_disease = (
            candidate_pairs[0][0]
            if row["status"] in {"needs_confirmation", "uncertain"} and candidate_pairs
            else predicted_disease
        )
        if gated_status in {"needs_confirmation", "uncertain"} and candidate_pairs:
            _record_stage(
                raw_rows,
                "static_unconfirmed_response",
                lambda crop=predicted_crop, candidates=candidate_pairs, status=gated_status:
                    build_unconfirmed_response(crop, candidates, retriever, status=status),
                sample=row,
                sample_number=sample_number,
                crop=predicted_crop,
                disease=assessment_disease,
            )

        if gated_status == "crop_mismatch":
            mismatch_text = crop_mismatch_message(predicted_crop, declared_crop)
            lookup_crop = None
            lookup_disease = None
        elif gated_status in {"not_a_target_leaf", "healthy"}:
            mismatch_text = OOD_MESSAGE if gated_status == "not_a_target_leaf" else None
            lookup_crop = predicted_crop
            lookup_disease = None
        else:
            mismatch_text = None
            lookup_crop = predicted_crop
            lookup_disease = assessment_disease

        verdict = None
        recommendation = None
        if lookup_crop and lookup_disease and lookup_disease.casefold() != "healthy":
            verdict = _record_stage(
                raw_rows,
                "kb_retrieval",
                lambda crop=lookup_crop, disease=lookup_disease:
                    get_evidence(retriever, crop=crop, disease=disease),
                sample=row,
                sample_number=sample_number,
                crop=lookup_crop,
                disease=lookup_disease,
            )
            if verdict.status == "verified":
                recommendation = _record_stage(
                    raw_rows,
                    "recommendation",
                    lambda evidence=verdict: build_recommendation(
                        evidence,
                        weather=MockWeatherProvider(rain_expected=False),
                        lat=0.0,
                        lon=0.0,
                    ),
                    sample=row,
                    sample_number=sample_number,
                    crop=lookup_crop,
                    disease=lookup_disease,
                    notes="confirmation click path; simulated no-rain weather",
                )

        panel_assessment = {
            "status": gated_status,
            "crop": lookup_crop,
            "disease": lookup_disease,
            "candidates": [assessment_disease] if assessment_disease else [],
        }
        _record_stage(
            raw_rows,
            "why_this_result_panel",
            lambda: build_why_this_result(
                panel_assessment,
                gated_status,
                lookup_crop,
                lookup_disease,
                retriever,
                existing_message=mismatch_text,
            ),
            sample=row,
            sample_number=sample_number,
            crop=lookup_crop or predicted_crop,
            disease=lookup_disease or "",
        )
    app_startup_ms = _app_startup_ms()
    raw_rows.append({
        "stage": "app_startup",
        "case_group": "one_time",
        "sample_number": "1",
        "status": "success",
        "crop": "",
        "disease": "",
        "image_path": "",
        "elapsed_ms": f"{app_startup_ms:.6f}",
        "notes": "Fresh subprocess importing web_app; hyperbolic tie-break disabled.",
    })

    llm_note, llm_results = _measure_llm_calls(raw_rows, retriever, retriever.documents)
    fields = [
        "stage",
        "case_group",
        "sample_number",
        "status",
        "crop",
        "disease",
        "image_path",
        "elapsed_ms",
        "notes",
    ]
    with RAW_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw_rows)

    summary = _summary_text(
        sampled,
        status_counts,
        raw_rows,
        llm_note,
        llm_results,
        app_startup_ms,
    )
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(summary)
    print("Raw timing table")
    print("stage | case group | n | median ms | p95 ms")
    for item in _timing_summary(raw_rows):
        print(
            f"{item['stage']} | {item['case_group'] or 'one-time'} | {item['n']} | "
            f"{item['median_ms']:.3f} | {item['p95_ms']:.3f}"
        )
    print("\nVerdict lines:")
    for line in summary.splitlines():
        if line.startswith(("App startup", "HYPERBOLIC", "Completed exactly", "SKIPPED:", "INCOMPLETE:", "- all successful calls")):
            print(line)
    print(f"\nSummary: {SUMMARY_PATH}")
    print(f"Raw measurements: {RAW_PATH}")


if __name__ == "__main__":
    main()
