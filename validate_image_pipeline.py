"""
Read-only validation harness for the v4 validation sample.

This script deliberately calls the project's existing classifier, broad
candidate resolver/ranker, retriever, evidence verifier, and recommendation
builder.  It only writes the v4 validation artifacts under
experiment_results_v4/.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
SPLIT_ROOT = PROJECT_ROOT.parent / "New_Data_split_v3"
DATASET_ROOT = SPLIT_ROOT / "validation"
SPLIT_MANIFEST_PATH = SPLIT_ROOT / "split_manifest.csv"
OUTPUT_ROOT = PROJECT_ROOT / "experiment_results_v4"
MANIFEST_PATH = OUTPUT_ROOT / "manifest_v4.csv"
RESULTS_PATH = OUTPUT_ROOT / "results_v4.csv"
SUMMARY_PATH = OUTPUT_ROOT / "summary_v4.txt"
SAMPLE_PER_CLASS = 100
SAMPLE_SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}

MANIFEST_FIELDS = [
    "image_path",
    "relative_source_path",
    "class",
    "group_id",
    "split",
    "md5",
    "variant_key",
    "true_crop",
    "true_disease",
    "in_cnn_known_classes",
    "skip",
]
RESULT_FIELDS = [
    "image_path",
    "true_crop",
    "true_disease",
    "cnn_raw_label",
    "cnn_status",
    "cnn_confidence",
    "final_crop",
    "final_disease",
    "final_status",
    "retrieval_score",
    "retrieval_threshold",
    "selected_action_type",
    "rejected_action_types",
    "weather_rain_expected",
    "hyperbolic_run",
]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(label_map: dict) -> list[dict]:
    if not DATASET_ROOT.is_dir():
        raise RuntimeError(f"Dataset folder not found: {DATASET_ROOT}")

    if not SPLIT_MANIFEST_PATH.is_file():
        raise RuntimeError(f"Split manifest not found: {SPLIT_MANIFEST_PATH}")

    with SPLIT_MANIFEST_PATH.open(newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    required = {"relative_source_path", "class", "group_id", "split", "md5", "variant_key"}
    missing = sorted(required - set(source_rows[0])) if source_rows else sorted(required)
    if missing:
        raise RuntimeError(f"Split manifest is missing expected columns: {missing}")

    validation_rows = [row for row in source_rows if row["split"] == "validation"]
    if not validation_rows:
        raise RuntimeError("Split manifest contains no validation rows")

    by_class = {}
    for row in validation_rows:
        by_class.setdefault(row["class"], []).append(row)
    rng = random.Random(SAMPLE_SEED)
    selected_rows = []
    for class_name in sorted(by_class):
        selected_rows.extend(
            rng.sample(by_class[class_name], min(SAMPLE_PER_CLASS, len(by_class[class_name])))
        )
    selected_rows.sort(key=lambda row: (row["class"], row["relative_source_path"]))

    rows = []
    for source_row in selected_rows:
        class_name = source_row["class"]
        if class_name not in label_map:
            raise RuntimeError(f"Validation class is not in LABEL_MAP: {class_name}")
        crop, disease = label_map[class_name]
        class_dir = DATASET_ROOT / class_name
        source_path = source_row["relative_source_path"].replace("\\", "/")
        candidates = [
            class_dir / source_path.replace("/", "__"),
            class_dir / Path(source_path).name,
        ]
        image_path = next((path for path in candidates if path.is_file()), None)
        if image_path is None:
            for candidate in sorted(class_dir.iterdir(), key=lambda p: p.name.lower()):
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
                    digest = hashlib.md5(candidate.read_bytes()).hexdigest()
                    if digest == source_row["md5"]:
                        image_path = candidate
                        break
        if image_path is None:
            raise RuntimeError(
                "Could not resolve validation image from manifest: "
                f"{class_name} / {source_row['relative_source_path']}"
            )
        rows.append(
            {
                "image_path": str(image_path),
                **source_row,
                "true_crop": crop,
                "true_disease": "" if disease == "Healthy" else disease,
                "in_cnn_known_classes": True,
                "skip": False,
            }
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(MANIFEST_PATH, MANIFEST_FIELDS, rows)
    return rows


class RecordingRetriever:
    """Delegates to HybridRetriever while retaining its exact last results."""

    def __init__(self, base):
        self.base = base
        self.documents = base.documents
        self.last_results = []

    def retrieve(self, *args, **kwargs):
        self.last_results = self.base.retrieve(*args, **kwargs)
        return self.last_results

    def retrieve_best_of_candidates(self, *args, **kwargs):
        self.last_results = self.base.retrieve_best_of_candidates(*args, **kwargs)
        return self.last_results


class CachedWeatherProvider:
    """Avoid repeated identical forecast calls while preserving the real API."""

    def __init__(self, base, risk):
        self.base = base
        self.risk = risk
        self.current = None

    def get_rain_risk(self, lat, lon, hours=24, threshold=0.5):
        return self.risk

    def get_current_weather(self, lat, lon):
        if self.current is None:
            self.current = self.base.get_current_weather(lat, lon)
        return self.current


class OfflineNASAPowerClient:
    """Offline validation substitute for the network-only recent-weather call."""

    def __init__(self):
        from nasa_power_client import MockNASAPowerClient

        self._mock = MockNASAPowerClient()

    def get_recent_weather(self, lat, lon, days_back=7):
        return self._mock.get_recent_weather(lat, lon, days_back=days_back)


def pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "N/A (0/0)"
    return f"{100.0 * numerator / denominator:.2f}% ({numerator}/{denominator})"


def disease_matches(row: dict) -> bool:
    return row["final_disease"] == row["true_disease"]


def run_validation(manifest_rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    # Imports happen here so manifest construction can inspect LABEL_MAP before
    # loading TensorFlow/model state.
    import main as pipeline_main
    from hyperbolic_embeddings import HierarchyBuilder, PoincareEmbedder
    from image_classifier import ImageClassifier, LABEL_MAP
    from rag_retrieval import CONFIDENCE_THRESHOLD, HybridRetriever, verify_evidence
    from recommendation_engine import build_recommendation
    from weather_provider import MockWeatherProvider

    load_dotenv(PROJECT_ROOT / ".env")
    lat = float(os.environ.get("FARM_LATITUDE", "0"))
    lon = float(os.environ.get("FARM_LONGITUDE", "0"))

    configured_weather = MockWeatherProvider(
        rain_expected=False,
        detail="Requested offline validation weather",
    )
    weather_fallback_reason = "Weather mocked by run configuration"
    forecast_risk = configured_weather.get_rain_risk(lat, lon)
    weather_name = type(configured_weather).__name__
    weather_client = CachedWeatherProvider(configured_weather, forecast_risk)

    # main.resolve_broad_candidates constructs NASAPowerClient internally.
    # Swap only that runtime dependency so the real resolver and ranker execute
    # with deterministic offline weather; no project source is modified.
    pipeline_main.NASAPowerClient = OfflineNASAPowerClient

    retriever = HybridRetriever(str(PROJECT_ROOT / "Full_KB_Dataset.csv"))
    recording_retriever = RecordingRetriever(retriever)
    classifier = ImageClassifier()

    edges = HierarchyBuilder.build_edges(retriever.documents)
    hyperbolic_embedder = PoincareEmbedder(dim=5)
    hyperbolic_embedder.fit(edges, epochs=200, lr=0.01)

    internal_rows = []
    csv_rows = []
    total_images = sum(not bool(r["skip"]) for r in manifest_rows)
    processed = 0

    for manifest_row in manifest_rows:
        if manifest_row["skip"]:
            continue
        image_path = Path(manifest_row["image_path"])
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        for hyperbolic_run in (True, False):
            # Call the real classifier separately for each pipeline run.
            classifier_result = classifier.classify_image(str(image_path))
            recording_retriever.last_results = []
            retrieval_results = []
            verdict = None
            recommendation = None

            if classifier_result.status == "not_a_target_leaf":
                # OOD is an abstention: keep no crop, disease, retrieval, or action.
                final_status = "not_a_target_leaf"
                final_crop = ""
                final_disease = ""
            elif classifier_result.status == "healthy":
                # main.handle_image_input returns its healthy response before
                # disease retrieval.  The requested final_status vocabulary has
                # no "healthy" value, so a healthy classifier terminal result is
                # represented as verified with an empty disease/action.
                final_status = "verified"
                final_crop = classifier_result.crop
                final_disease = ""
            elif classifier_result.status in {"needs_confirmation", "uncertain", "broad"}:
                # The frozen safety policy withholds all retrieval/recommendation
                # output until the user confirms a disease. Keep the validator's
                # row trace, but do not manufacture a final disease/action for
                # an unconfirmed classifier result.
                final_status = classifier_result.status
                final_crop = classifier_result.crop
                final_disease = ""
            else:
                if classifier_result.status == "direct_match":
                    verdict = pipeline_main.get_evidence(
                        recording_retriever,
                        crop=classifier_result.crop,
                        disease=classifier_result.disease,
                    )
                else:
                    embedder = hyperbolic_embedder if hyperbolic_run else None
                    with contextlib.redirect_stdout(io.StringIO()):
                        ranked = pipeline_main.resolve_broad_candidates(
                            classifier_result.crop,
                            classifier_result.candidate_diseases,
                            recording_retriever,
                            lat,
                            lon,
                            hyperbolic_embedder=embedder,
                        )
                    verdict = pipeline_main.get_evidence(
                        recording_retriever,
                        crop=classifier_result.crop,
                        disease_candidates=ranked,
                    )

                retrieval_results = list(recording_retriever.last_results)
                recommendation = build_recommendation(
                    verdict,
                    weather=weather_client,
                    lat=lat,
                    lon=lon,
                )
                final_status = verdict.status
                final_crop = classifier_result.crop
                final_disease = ""
                if verdict.status == "verified" and verdict.result and verdict.result.document:
                    final_crop = verdict.result.document.crop
                    final_disease = verdict.result.document.disease

            retrieval_score = ""
            if verdict is not None and verdict.result is not None:
                retrieval_score = float(verdict.result.score)

            selected_action_type = ""
            rejected_action_types = []
            rejected_reasons = []
            selected_action_text = ""
            selected_doc = None
            if recommendation is not None and recommendation.status == "recommend":
                if recommendation.selected_action is not None:
                    selected_action_type = recommendation.selected_action.action_type
                    selected_action_text = recommendation.selected_action.text or ""
                    selected_doc = verdict.result.document if verdict and verdict.result else None
                for candidate in recommendation.candidate_actions:
                    if not candidate.feasible:
                        rejected_action_types.append(candidate.action_type)
                        rejected_reasons.append(candidate.infeasible_reason)

            result_row = {
                "image_path": manifest_row["image_path"],
                "true_crop": manifest_row["true_crop"],
                "true_disease": manifest_row["true_disease"],
                "cnn_raw_label": classifier_result.raw_label,
                "cnn_status": classifier_result.status,
                "cnn_confidence": float(classifier_result.confidence),
                "final_crop": final_crop,
                "final_disease": final_disease,
                "final_status": final_status,
                "retrieval_score": retrieval_score,
                "retrieval_threshold": CONFIDENCE_THRESHOLD,
                "selected_action_type": selected_action_type,
                "rejected_action_types": json.dumps(rejected_action_types),
                "weather_rain_expected": bool(forecast_risk.rain_expected),
                "hyperbolic_run": hyperbolic_run,
            }
            csv_rows.append(result_row)
            internal_rows.append(
                {
                    **result_row,
                    "manifest": manifest_row,
                    "verdict": verdict,
                    "retrieval_results": retrieval_results,
                    "recommendation": recommendation,
                    "rejected_reasons": rejected_reasons,
                    "selected_action_text": selected_action_text,
                    "selected_doc": selected_doc,
                }
            )

        processed += 1
        if processed % 100 == 0 or processed == total_images:
            print(f"Processed {processed}/{total_images} images (two pipeline runs each).")

    write_csv(RESULTS_PATH, RESULT_FIELDS, csv_rows)
    summary = make_summary(
        internal_rows,
        manifest_rows,
        verify_evidence,
        weather_name,
        weather_fallback_reason,
    )
    return csv_rows, internal_rows, summary


def make_summary(
    internal_rows,
    manifest_rows,
    verify_evidence,
    weather_name,
    weather_fallback_reason,
    include_per_crop=True,
):
    hyper = [r for r in internal_rows if r["hyperbolic_run"]]
    no_hyper = [r for r in internal_rows if not r["hyperbolic_run"]]
    broad_statuses = {"needs_confirmation", "uncertain", "broad"}
    broad_hyper = [r for r in hyper if r["cnn_status"] in broad_statuses]
    broad_no_hyper = [r for r in no_hyper if r["cnn_status"] in broad_statuses]
    non_skipped = [r for r in manifest_rows if not r["skip"]]
    skipped = [r for r in manifest_rows if r["skip"]]

    # Experiment 3: pairwise sides are grouped by image path.
    def accuracy(rows):
        return sum(disease_matches(r) for r in rows)

    broad_hyper_verified = [r for r in broad_hyper if r["final_status"] == "verified"]
    broad_no_hyper_verified = [r for r in broad_no_hyper if r["final_status"] == "verified"]

    # Experiment 4: use the exact saved RetrievalResult lists.  This does not
    # call retriever.retrieve again.
    threshold_zero = []
    for row in hyper:
        threshold_zero.append(verify_evidence(row["retrieval_results"], threshold=0.0))
    unsupported_claims = sum(
        v.status == "verified"
        and row["final_disease"] != row["true_disease"]
        for row, v in zip(hyper, threshold_zero)
    )
    real_verified = [r for r in hyper if r["final_status"] == "verified"]
    real_verified_correct = sum(disease_matches(r) for r in real_verified)
    abstentions = sum(
        r["final_status"] in {"abstain", "needs_confirmation", "uncertain", "broad", "not_a_target_leaf"}
        for r in hyper
    )

    # Experiment 6: all verified rows are the requested population.  Healthy
    # classifier rows are verified terminal results but have no action by design;
    # action-traceability is therefore reported over actual selected decisions.
    verified_rows = real_verified
    feasible = sum(bool(r["selected_action_text"].strip()) for r in verified_rows)
    rejected_rows = [r for r in verified_rows if r["rejected_reasons"]]
    rejected_reason_counts = Counter(
        reason for row in rejected_rows for reason in row["rejected_reasons"]
    )
    decision_rows = [r for r in verified_rows if r["selected_action_text"].strip()]
    kb_backed = 0
    fabricated = []
    for row in decision_rows:
        doc = row["selected_doc"]
        selected = row["recommendation"].selected_action
        section_key = "pesticides" if selected.action_type == "pesticide" else selected.action_type
        expected_text = doc.sections.get(section_key, "") if doc else ""
        ok = (
            doc is not None
            and doc.crop == row["final_crop"]
            and doc.disease == row["final_disease"]
            and selected.text == expected_text
            and bool(expected_text.strip())
        )
        if ok:
            kb_backed += 1
        else:
            fabricated.append(row["image_path"])

    # Separate plain-CNN check: known true classes and direct/healthy routing only.
    known_rows = [
        r for r in hyper
        if r["manifest"]["in_cnn_known_classes"]
        and r["cnn_status"] in ("direct_match", "healthy")
    ]
    cnn_correct = sum(r["cnn_raw_label"] and disease_matches(r) for r in known_rows)
    # For healthy rows final_disease is empty; for direct rows it is the exact
    # classifier disease because direct matches are verified exact KB entries.

    summary = {
        "total_manifest": len(manifest_rows),
        "non_skipped": len(non_skipped),
        "skipped": len(skipped),
        "hyper": hyper,
        "no_hyper": no_hyper,
        "broad_hyper": broad_hyper,
        "broad_no_hyper": broad_no_hyper,
        "broad_hyper_accuracy": accuracy(broad_hyper),
        "broad_no_hyper_accuracy": accuracy(broad_no_hyper),
        "broad_hyper_verified": len(broad_hyper_verified),
        "broad_no_hyper_verified": len(broad_no_hyper_verified),
        "broad_hyper_relevant": sum(disease_matches(r) for r in broad_hyper_verified),
        "broad_no_hyper_relevant": sum(disease_matches(r) for r in broad_no_hyper_verified),
        "unsupported_claims": unsupported_claims,
        "real_verified_correct": real_verified_correct,
        "real_verified": len(real_verified),
        "abstentions": abstentions,
        "feasible": feasible,
        "verified_rows": len(verified_rows),
        "rejected_rows": len(rejected_rows),
        "rejected_reason_counts": rejected_reason_counts,
        "kb_backed": kb_backed,
        "decision_rows": len(decision_rows),
        "fabricated": fabricated,
        "cnn_correct": cnn_correct,
        "cnn_known_direct_healthy": len(known_rows),
        "weather_name": weather_name,
        "weather_fallback_reason": weather_fallback_reason,
        "true_known_manifest_rows": sum(r["in_cnn_known_classes"] for r in manifest_rows),
    }
    if include_per_crop:
        summary["per_crop"] = {
            crop: make_summary(
                [row for row in internal_rows if row["true_crop"] == crop],
                [row for row in manifest_rows if row["true_crop"] == crop],
                verify_evidence,
                weather_name,
                weather_fallback_reason,
                include_per_crop=False,
            )
            for crop in ("Potato", "Tomato", "Rice")
        }
    return summary


def format_summary(summary: dict, run_config: dict) -> str:
    lines = ["=== IMAGE PIPELINE VALIDATION SUMMARY ===", "", "RUN CONFIG"]
    lines.extend(f"{key}: {value}" for key, value in run_config.items())
    lines.extend(
        [
            f"weather_client: {summary['weather_name']}",
            f"weather_note: {summary['weather_fallback_reason']}",
            "recent_weather_client: OfflineNASAPowerClient -> MockNASAPowerClient",
            f"manifest_rows: {summary['total_manifest']}",
            f"non_skipped_images: {summary['non_skipped']}",
            f"skipped_images: {summary['skipped']}",
            "failures: 0 (the validator stops immediately if an image raises)",
            "",
            "Experiment 3 - Hyperbolic Component Ablation (legacy broad/unconfirmed scope; recommendation withheld by safety policy)",
            "scope | broad_images | disambiguation_hyperbolic | disambiguation_no_hyperbolic | retrieval_hyperbolic | retrieval_no_hyperbolic | relevant_hyperbolic | relevant_no_hyperbolic",
        ]
    )
    scopes = [("Overall", summary)] + [(crop, summary["per_crop"][crop]) for crop in ("Potato", "Tomato", "Rice")]
    for scope, item in scopes:
        lines.append(
            f"{scope} | {len(item['broad_hyper'])} | "
            f"{pct(item['broad_hyper_accuracy'], len(item['broad_hyper']))} | "
            f"{pct(item['broad_no_hyper_accuracy'], len(item['broad_no_hyper']))} | "
            f"{pct(item['broad_hyper_verified'], len(item['broad_hyper']))} | "
            f"{pct(item['broad_no_hyper_verified'], len(item['broad_no_hyper']))} | "
            f"{pct(item['broad_hyper_relevant'], item['broad_hyper_verified'])} | "
            f"{pct(item['broad_no_hyper_relevant'], item['broad_no_hyper_verified'])}"
        )

    lines.extend(
        [
            "",
            "Experiment 4 - Evidence Verification (hyperbolic=True)",
            "scope | unsupported_claim_rate | evidence_supported_answer_rate | abstention_rate",
        ]
    )
    for scope, item in scopes:
        lines.append(
            f"{scope} | {pct(item['unsupported_claims'], item['non_skipped'])} | "
            f"{pct(item['real_verified_correct'], item['real_verified'])} | "
            f"{pct(item['abstentions'], item['non_skipped'])}"
        )

    lines.extend(
        [
            "",
            "Experiment 6 - Weather-Constrained Optimization (hyperbolic=True, final_status=verified)",
            "scope | feasible_recommendations | rejected_candidates | kb_backed_decisions",
        ]
    )
    for scope, item in scopes:
        lines.append(
            f"{scope} | {pct(item['feasible'], item['verified_rows'])} | "
            f"{item['rejected_rows']}/{item['verified_rows']} | "
            f"{pct(item['kb_backed'], item['decision_rows'])}"
        )

    lines.extend(
        [
            "",
            "Additional notes",
            f"fabricated_content_flags: {len(summary['fabricated'])}",
            f"plain_cnn_accuracy: {pct(summary['cnn_correct'], summary['cnn_known_direct_healthy'])}",
            f"created_manifest: {MANIFEST_PATH}",
            f"created_results: {RESULTS_PATH}",
            f"created_summary: {SUMMARY_PATH}",
        ]
    )
    if summary["fabricated"]:
        lines.append("fabricated_content_paths:")
        lines.extend(f"  {path}" for path in summary["fabricated"])
    return "\n".join(lines) + "\n"


def print_summary(summary: dict, run_config: dict) -> None:
    text = format_summary(summary, run_config)
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    print(text, end="")


def main() -> None:
    # Import LABEL_MAP before TensorFlow model construction; this also ensures
    # manifest known-class status comes from the actual project dictionary.
    from image_classifier import (
        CLASSIFIER_CONFIDENCE_THRESHOLD,
        DEFAULT_MODEL_PATH,
        LABEL_MAP,
        PAIR_AMBIGUITY_MARGIN,
    )

    started_at = datetime.now(ZoneInfo("Asia/Calcutta"))
    with (PROJECT_ROOT / "Full_KB_Dataset.csv").open(newline="", encoding="utf-8-sig") as handle:
        kb_rows = sum(1 for _ in csv.DictReader(handle))
    manifest_rows = build_manifest(LABEL_MAP)
    print(f"Wrote {MANIFEST_PATH} ({len(manifest_rows)} rows).")
    _, _, summary = run_validation(manifest_rows)
    run_config = {
        "datetime": started_at.isoformat(timespec="seconds"),
        "model_file": DEFAULT_MODEL_PATH.name,
        "kb_rows": kb_rows,
        "classifier_threshold": CLASSIFIER_CONFIDENCE_THRESHOLD,
        "pair_margin": "neutralized; fixed CONFUSABLE_GROUPS are active",
        "images": summary["non_skipped"],
        "validation_mode": "seed-42 stratified sample, up to 100 per class",
        "sample_seed": SAMPLE_SEED,
        "weather": "MockWeatherProvider and MockNASAPowerClient",
    }
    print_summary(summary, run_config)


if __name__ == "__main__":
    main()
