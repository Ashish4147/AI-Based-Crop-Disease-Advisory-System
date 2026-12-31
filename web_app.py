"""
Multimodal web application for the crop-disease advisory system.

Run with:
    python -m uvicorn web_app:app --reload

The same Gemini model handles text and leaf-image understanding. It is not
allowed to invent treatment facts: any disease selected from the model output
is checked against the existing knowledge base before a recommendation is
returned.
"""

import base64
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from image_classifier import ClassifierResult, ImageClassifier, OOD_MESSAGE
from dose_gate import DOSE_GATE_NOTICE, PHI_LABEL_NOTICE
from llm_responder import (
    GeminiClient,
    LLMConfig,
    MockLLMClient,
    generate_healthy_response,
    generate_response,
    omit_unstated_water_volume,
)
from translation import detect_language, translate_answer_to_tamil, translate_to_english
from nasa_power_client import MockNASAPowerClient, NASAPowerClient
from query_understanding import QARetriever, ambiguous_symptom_crop, understand_query
from rag_retrieval import HybridRetriever, get_evidence, normalize
from recommendation_engine import build_recommendation
from weather_candidate_ranking import rank_candidates
from weather_provider import MockWeatherProvider, OpenWeatherMapProvider
from web_evidence import retrieve_missing_web_evidence
from explainability import build_explanation, build_why_this_result
from safety_policy import (
    HEALTHY_CAVEAT,
    NONE_OF_THESE_BUTTON_TEXT,
    append_healthy_caveat,
    apply_crop_consistency,
    build_unconfirmed_explanation,
    build_unconfirmed_response,
    crop_mismatch_message,
    crop_mismatch_message_tamil,
    UNCONFIRMED_NONE_OF_THESE_MESSAGE,
    order_candidates_by_classifier_confidence,
)
from tamil_glossary import (
    CROP_NAMES_TA,
    FIXED_TAMIL_STRINGS,
    is_valid_tamil_translation,
    tamil_candidate_name,
)


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
load_dotenv(ROOT / ".env")

SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024

# The existing PoincareEmbedder had a gradient bug, and a corrected embedder
# showed no downstream benefit. Keep the path switchable, but disable it by default.
HYPERBOLIC_TIEBREAK_ENABLED = False

# FIX (safety gap): diseases whose ONLY diagnostic symptoms are on the tuber,
# root, or fruit -- these can never be visible in a leaf photo. Gemini must
# not be offered these as valid answers when identifying from an image, or it
# can confidently "see" something that is architecturally impossible to see
# in a leaf. Text-only questions still allow these (farmer can describe tuber/
# fruit symptoms in words).
NOT_LEAF_VISIBLE = {
    ("Potato", "Common Scab"), ("Potato", "Soft Rot"), ("Potato", "Root Rot"),
    ("Tomato", "Blossom End Rot"), ("Tomato", "Root Rot"),
}

app = FastAPI(title="CropCare Multimodal Advisor", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _load_location() -> tuple[Optional[float], Optional[float]]:
    try:
        lat = float(os.environ["FARM_LATITUDE"])
        lon = float(os.environ["FARM_LONGITUDE"])
    except (KeyError, TypeError, ValueError):
        return None, None
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        return None, None
    return lat, lon


def _load_weather_client():
    key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    return OpenWeatherMapProvider(key) if key else MockWeatherProvider(rain_expected=False)


def _load_llm_client():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return MockLLMClient(), False
    return GeminiClient(LLMConfig(api_key=key)), True


def _load_image_classifier() -> Optional[ImageClassifier]:
    """Load the frozen v4 inference CNN once at startup.

    Loading is expensive and the model files are optional in some
    deployments, so this fails soft: if the files are missing or loading
    raises for any reason (missing TF, no matching Keras version, etc.), the
    app falls back to Gemini vision for ALL leaf-image identification, same
    as before this feature existed -- it never blocks startup or the
    /api/chat endpoint.
    """
    model_path = ROOT / "training_v4" / "unified_crop_model_v4_large_infer.keras"
    labels_path = ROOT / "training_v4" / "unified_crop_labels_v4_large.json"
    if not model_path.exists() or not labels_path.exists():
        print("[web_app] Frozen v4 CNN model/labels not found -- "
              "falling back to Gemini vision only for image identification.")
        return None
    try:
        return ImageClassifier()
    except Exception as exc:  # pragma: no cover - defensive startup guard
        print(f"[web_app] WARNING: failed to load trained CNN classifier ({exc}); "
              f"falling back to Gemini vision only for image identification.")
        return None


retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
qa_retriever = QARetriever(str(ROOT / "Crop_QA_Dataset.csv"))
weather_client = _load_weather_client()
llm_client, llm_configured = _load_llm_client()
farm_latitude, farm_longitude = _load_location()

# Reuse the same in-memory hierarchy construction and fit settings as main.py.
# This is built once at web-app startup and never writes to the KB or model.
hyperbolic_embedder = None
hyperbolic_build_seconds = None
if HYPERBOLIC_TIEBREAK_ENABLED:
    try:
        _hyperbolic_started = time.perf_counter()
        from hyperbolic_embeddings import HierarchyBuilder, PoincareEmbedder

        hyperbolic_edges = HierarchyBuilder.build_edges(retriever.documents)
        hyperbolic_embedder = PoincareEmbedder(dim=5)
        hyperbolic_embedder.fit(hyperbolic_edges, epochs=200, lr=0.01)
        hyperbolic_build_seconds = time.perf_counter() - _hyperbolic_started
        print(
            f"[web_app] Hyperbolic embedder ready: {len(hyperbolic_embedder.nodes)} nodes "
            f"in {hyperbolic_build_seconds:.3f}s."
        )
    except Exception as exc:  # pragma: no cover - startup must remain fail-soft
        hyperbolic_build_seconds = time.perf_counter() - locals().get("_hyperbolic_started", time.perf_counter())
        print(
            f"[web_app] WARNING: hyperbolic embedder failed to build after "
            f"{hyperbolic_build_seconds:.3f}s ({type(exc).__name__}: {exc}); "
            "candidate ordering will use the existing fallback."
        )

image_classifier = _load_image_classifier()


def _supported_diseases_text(image_attached: bool = False) -> str:
    by_crop: dict[str, list[str]] = {}
    for document in retriever.documents:
        # FIX: exclude tuber/root/fruit-only diseases from the list offered
        # to Gemini when a leaf image is present -- see NOT_LEAF_VISIBLE above.
        if image_attached and (document.crop, document.disease) in NOT_LEAF_VISIBLE:
            continue
        by_crop.setdefault(document.crop, [])
        if document.disease not in by_crop[document.crop]:
            by_crop[document.crop].append(document.disease)
    return "\n".join(
        f"- {crop}: {', '.join(diseases)}"
        for crop, diseases in sorted(by_crop.items())
    )


SUPPORTED_DISEASES = {
    (normalize(document.crop), normalize(document.disease))
    for document in retriever.documents
}


def _history_text(history_json: str) -> str:
    try:
        history = json.loads(history_json or "[]")
    except json.JSONDecodeError:
        history = []
    if not isinstance(history, list):
        return ""

    lines = []
    for item in history[-6:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).lower()
        content = str(item.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:1200]}")
    return "\n".join(lines)


def _ambiguous_symptom_response(crop: str, language: str) -> dict[str, Any]:
    crop_name = CROP_NAMES_TA.get(crop, crop) if language == "ta" else crop
    answer = (
        FIXED_TAMIL_STRINGS["ambiguous_symptom_answer"].format(crop=crop_name)
        if language == "ta"
        else (
            f"Several diseases or other problems can cause symptoms like this in {crop}. "
            "This symptom alone is not enough to identify the cause. Please upload a clear "
            "close-up photo and tell us which leaves are affected and whether you see spots, "
            "wilting, curling, or insects. Avoid applying pesticide based on this symptom "
            "alone; consult a local agriculture officer or KVK."
        )
    )
    return {
        "answer": answer,
        "status": "uncertain",
        "crop": crop,
        "disease": None,
        "candidate_diseases": [],
        "language": language,
        "translation_safety_passed": True if language == "ta" else None,
        "assessment": {"status": "uncertain", "crop": crop, "disease": None},
        "sources": [],
        "reason": (
            "Several causes can produce the reported symptom; more evidence is needed "
            "before identifying a disease."
        ),
        "explanation": None,
    }


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON even when a model wraps it in a markdown code fence."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}


def _canonical_crop(value: Any) -> Optional[str]:
    value_norm = normalize(str(value or ""))
    for document in retriever.documents:
        if normalize(document.crop) == value_norm:
            return document.crop
    return None


def _canonical_disease(crop: Optional[str], value: Any) -> Optional[str]:
    if not crop:
        return None
    value_norm = normalize(str(value or ""))
    for document in retriever.documents:
        if document.crop == crop and normalize(document.disease) == value_norm:
            return document.disease
    return None


def _canonical_candidates(crop: Optional[str], values: Any) -> list[str]:
    if not crop or not isinstance(values, list):
        return []
    result = []
    for value in values:
        disease = _canonical_disease(crop, value)
        if disease and disease not in result:
            result.append(disease)
    return result


_SUFFIX_BY_MIME = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def _classify_with_cnn(image_bytes: bytes, mime_type: str | None) -> Optional[ClassifierResult]:
    """Run the real trained CNN on the uploaded image.

    `image_classifier.classify_image()` takes a file path, not bytes, so this
    writes to a temp file and cleans it up. Returns None (never raises) if the
    classifier isn't loaded or fails on this particular image -- e.g.
    `tf.image.decode_image` supports JPEG/PNG/GIF/BMP, and WEBP support
    depends on the installed TensorFlow version, so a WEBP upload can fail
    here even though the API otherwise accepts it. Either way, the caller
    falls back to Gemini vision.
    """
    if image_classifier is None:
        return None
    tmp_path = None
    overlay_path = None
    try:
        suffix = _SUFFIX_BY_MIME.get(mime_type or "", ".jpg")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as overlay:
            overlay_path = overlay.name
        result = image_classifier.classify_image(
            tmp_path,
            explain=True,
            overlay_path=overlay_path,
        )
        if overlay_path and Path(overlay_path).is_file() and Path(overlay_path).stat().st_size:
            overlay_bytes = Path(overlay_path).read_bytes()
            result.explanation = result.explanation or {}
            result.explanation["gradcam_overlay"] = (
                "data:image/png;base64," + base64.b64encode(overlay_bytes).decode("ascii")
            )
        return result
    except Exception as exc:
        print(f"[web_app] WARNING: CNN classifier could not process this image ({exc}); "
              f"falling back to Gemini vision for this request.")
        return None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if overlay_path:
            try:
                os.unlink(overlay_path)
            except OSError:
                pass


def analyze_multimodal(question: str, history: str, image_bytes: bytes | None,
                       mime_type: str | None) -> dict[str, Any]:
    """Ask the single multimodal model for structured visual/text understanding.

    The model receives the supported disease list and is explicitly restricted
    to identification only. It never receives pesticide or dosage text here.
    Treatment facts enter later only through verified RAG retrieval.

    Route by disease type before ever asking Gemini: if the real trained CNN
    (89-94% measured validation accuracy) is confident about one of its 10
    known classes, that result is trusted outright and Gemini's own vision
    guess is not even consulted for identification. Gemini vision is only
    used when the CNN is uncertain (`broad` -- low confidence, or the
    inherently 3-way Potato "Fungi" case) or unavailable, or when the true
    disease is one of the other 32 KB diseases the CNN was never trained to
    recognize at all. This never changes how treatment facts are produced --
    those still only ever come from the verified RAG/optimization pipeline
    downstream, regardless of which path identified the disease.
    """
    cnn_result = _classify_with_cnn(image_bytes, mime_type) if image_bytes else None

    if cnn_result is not None and cnn_result.status == "not_a_target_leaf":
        return {
            "status": "not_a_target_leaf",
            "message": OOD_MESSAGE,
            "crop": None,
            "disease": None,
            "candidates": [],
            "candidate_probabilities": {},
            "confidence": None,
            "raw_confidence": None,
            "raw_label": "",
            "top3": [],
            "identification_source": "cnn",
        }

    if cnn_result is not None and cnn_result.status in ("direct_match", "healthy"):
        crop = _canonical_crop(cnn_result.crop)
        disease = (
            _canonical_disease(crop, cnn_result.disease)
            if cnn_result.status == "direct_match" else None
        )
        if crop and (cnn_result.status == "healthy" or disease):
            note = (
                f"Identified by the trained CNN classifier (measured 89-94% validation "
                f"accuracy), not Gemini -- raw label '{cnn_result.raw_label}', "
                f"confidence {cnn_result.confidence:.2f}."
            )
            return {
                "status": "healthy" if cnn_result.status == "healthy" else "identified",
                "crop": crop,
                "disease": disease,
                "candidates": [],
                "confidence": cnn_result.confidence,
                "raw_confidence": cnn_result.raw_confidence,
                "raw_label": cnn_result.raw_label,
                "top3": cnn_result.top3,
                "gradcam_overlay": (cnn_result.explanation or {}).get("gradcam_overlay"),
                "identification_source": "cnn",
            }
        # The CNN's crop/disease name didn't canonicalize against the KB -- a
        # real mismatch between image_classifier.py's LABEL_MAP and
        # Full_KB_Dataset.csv (should never happen if both are in sync). Don't
        # silently trust it; fall through to Gemini and flag this loudly so
        # it gets fixed rather than hidden.
        print(f"[web_app] WARNING: CNN result (crop={cnn_result.crop!r}, "
              f"disease={cnn_result.disease!r}) did not canonicalize against the KB -- "
              f"check image_classifier.py's LABEL_MAP against Full_KB_Dataset.csv. "
              f"Falling back to Gemini for this request.")
    elif cnn_result is not None and cnn_result.status in {"needs_confirmation", "uncertain", "broad"}:
        # The frozen CNN policy is authoritative for an attached image when it
        # cannot provide a direct answer. Do not ask Gemini to collapse a
        # confusable/low-confidence result into one disease.
        crop = _canonical_crop(cnn_result.crop)
        if crop:
            return {
                "status": cnn_result.status,
                "crop": crop,
                "disease": None,
                "candidates": [name for name, _ in cnn_result.candidate_diseases],
                "candidate_probabilities": dict(cnn_result.candidate_probabilities),
                "confidence": cnn_result.confidence,
                "raw_confidence": cnn_result.raw_confidence,
                "raw_label": cnn_result.raw_label,
                "top3": cnn_result.top3,
                "gradcam_overlay": (cnn_result.explanation or {}).get("gradcam_overlay"),
                "identification_source": "cnn",
            }
        print(f"[web_app] WARNING: CNN unconfirmed result crop {cnn_result.crop!r} "
              "did not canonicalize against the KB; falling back to Gemini.")

    image_instruction = (
        "A leaf image is attached. Inspect it carefully, but return `unknown` "
        "or `broad` when the image is unclear. Do not force a confident guess. "
        "Only diagnose diseases whose symptoms can actually appear on a LEAF -- "
        "never claim a tuber, root, or fruit-only condition from a leaf photo "
        "alone (these are excluded from your supported list already)."
        if image_bytes else
        "No image is attached. Use the farmer's words and the conversation only."
    )
    system_prompt = """You are the crop-and-disease identification component of a safe farm assistant.
You must return JSON only and must not give treatment, pesticide, chemical, dosage,
or cure advice. Choose crop and disease names only from the supported list below.
If the evidence is insufficient, use status `broad` or `unknown` instead of guessing.
If the plant appears healthy, use status `healthy`.

Required JSON shape:
{
  "status": "identified" | "broad" | "unknown" | "healthy",
  "crop": "Potato" | "Tomato" | "Rice" | null,
  "disease": "exact supported disease name" | null,
  "candidates": ["exact supported disease names"],
  "confidence": 0.0
}

Supported crop/disease list:
""" + _supported_diseases_text(image_attached=bool(image_bytes))

    user_text = (
        f"Farmer's current message:\n{question.strip() or '(no typed question)'}\n\n"
        f"Previous conversation:\n{history or '(none)'}\n\n"
        f"{image_instruction}\n"
        "Return only the required JSON object."
    )
    parts: list[dict[str, Any]] = [{"text": user_text}]
    if image_bytes:
        parts.append({
            "inline_data": {
                "mime_type": mime_type or "image/jpeg",
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        })

    if not isinstance(llm_client, GeminiClient):
        return {
            "status": "unknown",
            "identification_source": "none",
        }

    raw = llm_client.generate_content(
        system_prompt,
        [{"role": "user", "parts": parts}],
    )
    try:
        response_text = "\n".join(
            part.get("text", "")
            for part in raw["candidates"][0]["content"]["parts"]
            if part.get("text")
        )
    except (KeyError, IndexError, TypeError):
        response_text = ""

    parsed = _extract_json(response_text)
    crop = _canonical_crop(parsed.get("crop"))
    disease = _canonical_disease(crop, parsed.get("disease"))
    candidates = _canonical_candidates(crop, parsed.get("candidates"))
    status = str(parsed.get("status", "unknown")).lower().strip()
    if status not in {"identified", "broad", "unknown", "healthy"}:
        status = "unknown"
    if disease:
        status = "identified"
    if status == "healthy":
        disease = None
    try:
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "status": status,
        "crop": crop,
        "disease": disease,
        "candidates": candidates,
        "confidence": confidence,
        "identification_source": "gemini",
    }


def _equal_candidates(crop: str) -> list[tuple[str, float]]:
    diseases = [d.disease for d in retriever.documents if d.crop == crop]
    if not diseases:
        return []
    weight = 1.0 / len(diseases)
    return [(disease, weight) for disease in diseases]


def _rank_broad_candidates(crop: str, candidates: list[str]) -> list[tuple[str, float]]:
    if not candidates:
        return _equal_candidates(crop)

    fixed_order = [(disease, 1.0 / len(candidates)) for disease in candidates]
    if not HYPERBOLIC_TIEBREAK_ENABLED:
        return fixed_order
    if hyperbolic_embedder is None:
        if farm_latitude is None or farm_longitude is None:
            return fixed_order
        try:
            weather_df = NASAPowerClient().get_recent_weather(farm_latitude, farm_longitude)
            return rank_candidates(
                crop,
                candidates,
                retriever.documents,
                weather_df,
                hyperbolic_embedder=hyperbolic_embedder,
            )
        except Exception as exc:
            print(
                f"[web_app] WARNING: weather candidate ranking failed "
                f"({type(exc).__name__}: {exc}); using existing candidate order."
            )
            return fixed_order

    try:
        if farm_latitude is None or farm_longitude is None:
            # rank_candidates requires recent-weather columns. With no farm
            # coordinates, use the existing offline NASA-Power test provider;
            # this keeps the same weather+hyperbolic combination without I/O.
            weather_df = MockNASAPowerClient().get_recent_weather(0.0, 0.0)
        else:
            weather_df = NASAPowerClient().get_recent_weather(farm_latitude, farm_longitude)
        return rank_candidates(
            crop,
            candidates,
            retriever.documents,
            weather_df,
            hyperbolic_embedder=hyperbolic_embedder,
        )
    except Exception as exc:
        print(
            f"[web_app] WARNING: hyperbolic/weather candidate ranking failed "
            f"({type(exc).__name__}: {exc}); using existing candidate order."
        )
        return fixed_order


def _safe_current_weather():
    if farm_latitude is None or farm_longitude is None:
        return None
    try:
        return weather_client.get_current_weather(farm_latitude, farm_longitude)
    except Exception:
        return None


def _weather_explanation(current_weather) -> dict[str, Any]:
    """Describe whether live weather was actually available for this request."""
    if current_weather is not None and current_weather.source == "openweathermap":
        return {
            "status": "live",
            "source": "OpenWeatherMap",
            "temperature_c": current_weather.temperature_c,
            "humidity_percent": current_weather.humidity_percent,
            "description": current_weather.description,
            "message": "Live temperature and humidity were fetched and supplied to the answer pipeline.",
        }
    if farm_latitude is None or farm_longitude is None:
        return {
            "status": "not_used",
            "source": "none",
            "temperature_c": None,
            "humidity_percent": None,
            "description": "",
            "message": "Live weather was not used because farm latitude and longitude are not configured.",
        }
    if not os.environ.get("OPENWEATHER_API_KEY", "").strip():
        return {
            "status": "mock",
            "source": "mock",
            "temperature_c": None,
            "humidity_percent": None,
            "description": "",
            "message": "Farm coordinates are configured, but no OpenWeather API key is configured; live weather was not used.",
        }
    return {
        "status": "unavailable",
        "source": "openweathermap",
        "temperature_c": None,
        "humidity_percent": None,
        "description": "",
        "message": "Live weather was configured but unavailable for this request.",
    }


def _assessment_for_response(assessment: dict[str, Any]) -> dict[str, Any]:
    """Remove legacy free-text observations and internal overlay data from API assessment."""
    return {
        key: value
        for key, value in assessment.items()
        if key not in {"observations", "gradcam_overlay"}
    }


def _why_panel(
    assessment: dict[str, Any],
    status: str,
    crop: str | None,
    disease: str | None,
    *,
    existing_message: str | None = None,
) -> dict[str, Any]:
    return build_why_this_result(
        assessment,
        status,
        crop,
        disease,
        retriever,
        attention_overlay=(assessment.get("gradcam_overlay") if assessment else None),
        existing_message=existing_message,
    )


def _remove_farmer_question_echo(answer: str) -> str:
    marker = ' (Farmer\'s question: "'
    marker_index = answer.rfind(marker)
    if marker_index >= 0 and answer.endswith('")'):
        return answer[:marker_index].rstrip()
    return answer


def _translate_result_to_tamil(result: dict[str, Any]) -> None:
    """Translate dynamic text item by item, preserving fixed Tamil and safe fallbacks."""
    from dose_table import (
        DOSE_TABLE_NOTICE,
        format_verified_dose_block,
        verified_doses,
    )
    from tamil_glossary import (
        DISEASE_NAMES_TA,
        DOSE_TABLE_TAMIL_STRINGS,
    )

    def translate_item(text: str) -> tuple[str, bool]:
        translated, passed = translate_answer_to_tamil(text, text, llm_client)
        if passed and is_valid_tamil_translation(translated):
            return translated, True
        translated, passed = translate_answer_to_tamil(text, text, llm_client)
        if passed and is_valid_tamil_translation(translated):
            return translated, True
        return text, False

    def localize_names(text: str) -> str:
        replacements = {
            **DISEASE_NAMES_TA,
            **CROP_NAMES_TA,
        }
        for english_name in sorted(replacements, key=len, reverse=True):
            text = re.sub(
                rf"(?<![A-Za-z]){re.escape(english_name)}(?![A-Za-z])",
                replacements[english_name],
                text,
                flags=re.IGNORECASE,
            )
        return text

    def normalize_translated_text(text: str) -> str:
        text = re.sub("சரிபார்க்கப்பட்ட சூழல்", "தகவல் ஆதாரம்", text)
        orphan_unit = re.compile(
            r"ஒரு\s+kg\s+விதைக்கு|per\s+kg\s+seed|per\s+acre",
            re.IGNORECASE,
        )

        def remove_orphan_unit(match: re.Match[str]) -> str:
            if match.group(0).casefold().startswith("ஒரு"):
                return ""
            clause = re.split(r"[,;:\n]", text[:match.start()])[-1]
            if re.search(
                r"\d+(?:[.,]\d+)?(?:\s*(?:kg|g|ml|l))?\s*$",
                clause,
                re.IGNORECASE,
            ):
                return match.group(0)
            return ""

        text = orphan_unit.sub(remove_orphan_unit, text)
        source_lines = []
        source_heading = "மூலம்"
        other_lines = []
        for line in text.splitlines():
            match = re.match(r"\s*(மூலம்|ஆதாரம்)\s*:\s*(.*)", line)
            if match:
                if not source_lines:
                    source_heading = match.group(1)
                if match.group(2).strip():
                    source_lines.append(match.group(2).strip())
            else:
                other_lines.append(line)
        if source_lines:
            other_lines.append(f"{source_heading}: {'; '.join(source_lines)}")
        return localize_names("\n".join(other_lines))

    dose_suffix = ""
    english_answer = str(result.get("answer", ""))
    if DOSE_TABLE_NOTICE in english_answer:
        english_answer, _, _ = english_answer.partition(DOSE_TABLE_NOTICE)
        result["answer"] = english_answer.rstrip()
    assessment = result.get("assessment") or {}
    if (
        result.get("status") == "verified"
        and assessment.get("status") == "identified"
        and result.get("crop")
        and result.get("disease")
        and str(result["disease"]).strip().casefold() != "healthy"
    ):
        dose_rows = verified_doses(str(result["crop"]), str(result["disease"]))
        dose_block = format_verified_dose_block(
            dose_rows,
            timing_advice=str(result.get("timing_advice") or ""),
            tamil=True,
        )
        dose_block = omit_unstated_water_volume(dose_block)
        if dose_block:
            dose_suffix = (
                f"\n\n{DOSE_TABLE_TAMIL_STRINGS['notice']}\n\n{dose_block}"
            )

    panel = (result.get("explanation") or {}).get("why_this_result")
    answer = result.get("_tamil_answer")
    if answer is not None:
        result["answer"] = str(answer)
        all_passed = True
    elif result.get("status") in {"needs_confirmation", "uncertain"}:
        all_passed = True
        for candidate in result.get("candidate_diseases", []):
            features = candidate.get("features") or {}
            for feature_name, content in features.items():
                translated_lines = []
                for line in str(content).splitlines():
                    translated, passed = translate_item(line)
                    translated_lines.append(translated)
                    all_passed = all_passed and passed
                translated_content = "\n".join(translated_lines)
                features[feature_name] = translated_content
                for original_line, translated_line in zip(
                    str(content).splitlines(), translated_lines
                ):
                    if original_line:
                        result["answer"] = result["answer"].replace(
                            original_line, translated_line
                        )
    else:
        all_passed = True
        translated_lines = []
        fixed_lines = {
            HEALTHY_CAVEAT: FIXED_TAMIL_STRINGS["healthy_caveat"],
            DOSE_GATE_NOTICE: FIXED_TAMIL_STRINGS["dose_gate_notice"],
            PHI_LABEL_NOTICE: FIXED_TAMIL_STRINGS["phi_label_notice"],
        }
        for line in str(result.get("answer", "")).splitlines():
            fixed = fixed_lines.get(line.strip())
            if fixed is not None:
                translated_lines.append(fixed)
                continue
            translated, passed = translate_item(line) if line.strip() else (line, True)
            translated_lines.append(translated)
            all_passed = all_passed and passed
        result["answer"] = "\n".join(translated_lines)

    if panel:
        panel_lines = []
        attention = panel.get("model_attention")
        if attention and attention.get("caption_tamil"):
            panel_lines.append(attention["caption_tamil"])
        if panel.get("why_this_answer_tamil"):
            panel_lines.append(panel["why_this_answer_tamil"])
        symptoms = panel.get("known_symptoms") or {}
        if symptoms.get("lines"):
            panel_lines.append(FIXED_TAMIL_STRINGS["known_symptoms_heading"])
            for line in symptoms["lines"]:
                translated, passed = translate_item(str(line))
                panel_lines.append(translated)
                all_passed = all_passed and passed
        panel["tamil_text"] = "\n".join(panel_lines)
        panel["tamil_heading"] = FIXED_TAMIL_STRINGS["why_heading"]

    crop = result.get("crop")
    disease = result.get("disease")
    if crop:
        result["crop_label"] = CROP_NAMES_TA.get(str(crop), str(crop))
    if crop and disease:
        result["disease_label"] = tamil_candidate_name(str(crop), str(disease)).split(" — ", 1)[1]
    if dose_suffix:
        result["answer"] = f"{result.get('answer', '').rstrip()}{dose_suffix}"
    result["answer"] = normalize_translated_text(str(result.get("answer", "")))
    result["translation_safety_passed"] = all_passed
    result.pop("_tamil_answer", None)


def _recommend_from_assessment(assessment: dict[str, Any], question: str,
                               history: str, image_attached: bool,
                               declared_crop: Optional[str] = None,
                               language: str = "en") -> dict[str, Any]:
    """Merge multimodal understanding with the existing deterministic pipeline."""
    if image_attached and assessment.get("status") == "not_a_target_leaf":
        return {
            "answer": OOD_MESSAGE,
            "_tamil_answer": FIXED_TAMIL_STRINGS["not_a_target_leaf"] if language == "ta" else None,
            "status": "not_a_target_leaf",
            "crop": None,
            "disease": None,
            "visual_confidence": None,
            "evidence_confidence": None,
            "kb_evidence_status": "abstained",
            "identification_support": None,
            "assessment": _assessment_for_response(assessment),
            "candidate_diseases": [],
            "sources": [],
            "web_evidence": {},
            "selected_action": None,
            "timing_advice": None,
            "weather": None,
            "reason": "",
            "explanation": {
                "why_this_result": _why_panel(
                    assessment,
                    "not_a_target_leaf",
                    None,
                    None,
                    existing_message=OOD_MESSAGE,
                )
            },
        }

    if image_attached and declared_crop:
        predicted_crop = assessment.get("crop")
        gated_status = apply_crop_consistency(
            str(assessment.get("status") or ""),
            predicted_crop,
            declared_crop,
        )
        if gated_status == "crop_mismatch":
            predicted_crop = str(predicted_crop)
            return {
                "answer": crop_mismatch_message(predicted_crop, declared_crop),
                "_tamil_answer": crop_mismatch_message_tamil(predicted_crop, declared_crop),
                "status": "crop_mismatch",
                "crop": predicted_crop,
                "declared_crop": declared_crop,
                "disease": None,
                "candidate_diseases": [],
                "sources": [],
                "web_evidence": {},
                "selected_action": None,
                "timing_advice": None,
                "weather": None,
                "reason": "The declared crop does not match the image assessment.",
                "assessment": _assessment_for_response(assessment),
                "explanation": {
                    "why_this_result": _why_panel(
                        assessment,
                        "crop_mismatch",
                        predicted_crop,
                        None,
                        existing_message=crop_mismatch_message(predicted_crop, declared_crop),
                    )
                },
                "kb_evidence_status": "abstained",
                "identification_support": None,
            }

    text_context = understand_query(question, retriever.documents, qa_retriever)

    if text_context.status == "general_qa":
        return {
            "answer": text_context.direct_answer or "Please ask a more specific farming question.",
            "status": "general_qa",
            "assessment": _assessment_for_response(assessment),
            "sources": [],
            "confidence": None,
            "explanation": None,
        }
    if text_context.status == "out_of_scope" and not image_attached and assessment.get("crop") is None:
        return {
            "answer": "I support Potato, Tomato, and Rice. Please mention one of these crops or upload a leaf image.",
            "status": "out_of_scope",
            "assessment": _assessment_for_response(assessment),
            "sources": [],
            "confidence": None,
            "explanation": None,
        }

    policy_status = assessment.get("status")
    if image_attached and policy_status in {"needs_confirmation", "uncertain", "broad"}:
        crop = assessment.get("crop")
        candidates = assessment.get("candidates") or []
        ranked = _rank_broad_candidates(crop, candidates) if crop else []
        probabilities = assessment.get("candidate_probabilities") or {}
        if crop and probabilities:
            if HYPERBOLIC_TIEBREAK_ENABLED:
                ordered_names = order_candidates_by_classifier_confidence(
                    candidates,
                    probabilities,
                    [disease for disease, _ in ranked],
                )
            else:
                ordered_names = sorted(
                    candidates,
                    key=lambda disease: (
                        -float(probabilities.get(disease, 0.0)),
                        candidates.index(disease),
                    ),
                )
            ranked_by_name = {disease: (disease, weight) for disease, weight in ranked}
            ranked = [ranked_by_name[name] for name in ordered_names if name in ranked_by_name]
        answer, candidate_data = build_unconfirmed_response(
            crop or "unknown",
            ranked,
            retriever,
            status=policy_status,
            language=language,
        )
        current_weather = _safe_current_weather()
        return {
            "answer": answer,
            "status": "uncertain" if policy_status == "broad" else policy_status,
            "crop": crop,
            "disease": None,
            "visual_confidence": round(float(assessment.get("confidence", 0.0)), 2),
            "evidence_confidence": None,
            "kb_evidence_status": "withheld_until_confirmation",
            "identification_support": None,
            "assessment": _assessment_for_response(assessment),
            "candidate_diseases": candidate_data,
            "candidate_prompt": (
                FIXED_TAMIL_STRINGS["candidate_prompt"]
                if language == "ta"
                else "Confirm a candidate to request advice"
            ),
            "none_of_these_label": (
                FIXED_TAMIL_STRINGS["none_of_these_button"]
                if language == "ta"
                else NONE_OF_THESE_BUTTON_TEXT
            ),
            "sources": [],
            "web_evidence": {},
            "selected_action": None,
            "timing_advice": None,
            "weather": _weather_explanation(current_weather),
            "reason": "The diagnosis requires confirmation.",
            "explanation": {
                **build_unconfirmed_explanation(assessment, ranked, policy_status),
                "why_this_result": _why_panel(
                    assessment,
                    "uncertain" if policy_status == "broad" else policy_status,
                    crop,
                    None,
                ),
            },
        }

    if not image_attached and text_context.status in {"direct_match", "qa_inferred"}:
        crop = text_context.crop
        disease = text_context.disease
    else:
        crop = assessment.get("crop") or text_context.crop
        disease = assessment.get("disease")
        # FIX (regression from tested behavior): only let text override the
        # image's disease when the image was NOT confident (status !=
        # "identified"). Previously text always won on any disagreement, even
        # against a confident correct image -- reversing the earlier-tested
        # principle that a photo is usually more reliable than a farmer's own
        # typed guess. When both are confident and disagree, keep the image's
        # answer but surface the mismatch instead of silently overriding it.
        if text_context.status in {"direct_match", "qa_inferred"} and text_context.crop == crop:
            if assessment.get("status") != "identified":
                disease = text_context.disease
            elif disease and disease != text_context.disease:
                assessment.setdefault("notes", []).append(
                    f"Note: farmer's text mentioned '{text_context.disease}', which differs from "
                    f"the image assessment '{disease}' -- image result kept, but flagging the "
                    f"mismatch rather than silently picking one."
                )

    ranking_info = None
    if crop and disease:
        verdict = get_evidence(retriever, crop=crop, disease=disease)
    elif crop:
        candidates = assessment.get("candidates") or [name for name, _ in text_context.candidate_diseases]
        ranked = _rank_broad_candidates(crop, candidates)
        ranking_info = ranked
        verdict = get_evidence(retriever, crop=crop, disease_candidates=ranked)
    else:
        verdict = get_evidence(retriever, crop="unknown", disease="unknown")

    recommendation = build_recommendation(
        verdict,
        weather=weather_client,
        lat=farm_latitude,
        lon=farm_longitude,
    )
    current_weather = _safe_current_weather()
    explanation = build_explanation(assessment, verdict, recommendation, ranking_info=ranking_info)
    explanation["weather"] = _weather_explanation(current_weather)
    explanation["why_this_result"] = _why_panel(
        assessment,
        "healthy" if assessment.get("status") == "healthy" else verdict.status,
        recommendation.crop or crop,
        recommendation.disease or disease,
    )
    web_evidence = retrieve_missing_web_evidence(llm_client, verdict, question)

    if assessment.get("status") == "healthy":
        answer = append_healthy_caveat(generate_healthy_response(
            crop=crop or "unknown",
            confidence=float(assessment.get("confidence", 0.0)),
            farmer_question=question or "What does this image show?",
            llm_client=llm_client,
            current_weather=current_weather,
        ))
    else:
        answer = generate_response(
            verdict,
            recommendation,
            (
                question or "Please assess this crop image."
                if verdict.result is not None
                else ""
            ),
            llm_client,
            current_weather=current_weather,
            web_evidence=web_evidence,
            photo_context=image_attached,
        )
        if verdict.result is None:
            answer = _remove_farmer_question_echo(answer)

    # Do not expose a retrieval similarity score as evidence confidence. The
    # API reports the classifier confidence separately, and carries web claims
    # with their complete provenance.
    evidence_confidence = None
    sources = recommendation.sources if recommendation.status == "recommend" else []
    web_sources = [
        f"[WEB SOURCE] {claim.source_title} ({claim.source_organization}): {claim.source_url}"
        for claim in getattr(web_evidence, "claims", []) or []
    ]
    selected_action = None
    if recommendation.selected_action:
        selected_action = {
            "type": recommendation.selected_action.action_type,
            "text": recommendation.selected_action.text,
            "score": round(recommendation.selected_action.score, 2),
        }
    return {
        "answer": answer,
        "status": verdict.status,
        "crop": recommendation.crop or crop,
        "disease": recommendation.disease or disease,
        "visual_confidence": round(float(assessment.get("confidence", 0.0)), 2),
        "evidence_confidence": evidence_confidence,
        "kb_evidence_status": verdict.evidence_status,
        "identification_support": verdict.identification_score,
        "assessment": _assessment_for_response(assessment),
        "sources": sources + web_sources,
        "web_evidence": web_evidence.to_dict(),
        "selected_action": selected_action,
        "timing_advice": recommendation.timing_advice,
        "weather": _weather_explanation(current_weather),
        "reason": verdict.reason,
        "explanation": explanation,
    }


def _recommend_confirmed_disease(crop: str, disease: str, question: str, history: str) -> dict[str, Any]:
    """Run the existing direct crop+disease advice path after user confirmation."""
    verdict = get_evidence(retriever, crop=crop, disease=disease)
    if verdict.status != "verified":
        raise RuntimeError("The selected crop and disease are not an exact verified KB entry.")

    recommendation = build_recommendation(
        verdict,
        weather=weather_client,
        lat=farm_latitude,
        lon=farm_longitude,
    )
    current_weather = _safe_current_weather()
    explanation = build_explanation(
        {"status": "identified", "crop": crop, "disease": disease, "confidence": None},
        verdict,
        recommendation,
    )
    explanation["why_this_result"] = _why_panel(
        {"status": "identified", "crop": crop, "disease": disease},
        "direct_match",
        crop,
        disease,
    )
    web_evidence = retrieve_missing_web_evidence(llm_client, verdict, question)
    answer = generate_response(
        verdict,
        recommendation,
        question or f"Please advise on {crop} {disease}.",
        llm_client,
        current_weather=current_weather,
        web_evidence=web_evidence,
        photo_context=True,
    )
    selected_action = None
    if recommendation.selected_action:
        selected_action = {
            "type": recommendation.selected_action.action_type,
            "text": recommendation.selected_action.text,
            "score": round(recommendation.selected_action.score, 2),
        }
    web_sources = [
        f"[WEB SOURCE] {claim.source_title} ({claim.source_organization}): {claim.source_url}"
        for claim in getattr(web_evidence, "claims", []) or []
    ]
    return {
        "answer": answer,
        "status": verdict.status,
        "crop": crop,
        "disease": disease,
        "visual_confidence": None,
        "evidence_confidence": None,
        "kb_evidence_status": verdict.evidence_status,
        "identification_support": verdict.identification_score,
        "assessment": {
            "status": "identified",
            "crop": crop,
            "disease": disease,
            "identification_source": "user_confirmation",
        },
        "candidate_diseases": [],
        "sources": recommendation.sources + web_sources,
        "web_evidence": web_evidence.to_dict(),
        "selected_action": selected_action,
        "timing_advice": recommendation.timing_advice,
        "weather": _weather_explanation(current_weather),
        "reason": "User confirmed the disease candidate; advice uses the exact knowledge-base entry.",
        "explanation": explanation,
    }


@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "llm_configured": llm_configured,
        "cnn_classifier_loaded": image_classifier is not None,
        "weather_forecast_configured": bool(os.environ.get("OPENWEATHER_API_KEY")),
        "farm_location_configured": farm_latitude is not None and farm_longitude is not None,
    }


@app.post("/api/confirm")
async def confirm_disease(
    crop: str = Form(...),
    disease: str = Form(...),
    message: str = Form(""),
    history: str = Form("[]"),
):
    """Minimal candidate-picker endpoint for a user-confirmed disease."""
    canonical_crop = _canonical_crop(crop)
    canonical_disease = _canonical_disease(canonical_crop, disease)
    if not canonical_crop or not canonical_disease:
        raise HTTPException(status_code=400, detail="Choose a disease candidate shown by the advisor.")
    if not llm_configured:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in the local .env file.",
        )

    language = detect_language(message)
    question = translate_to_english(message, llm_client) if language == "ta" else message
    try:
        result = _recommend_confirmed_disease(
            canonical_crop,
            canonical_disease,
            question,
            _history_text(history),
        )
        result["language"] = language
        if language == "ta":
            _translate_result_to_tamil(result)
        else:
            result.pop("_tamil_answer", None)
            result["translation_safety_passed"] = None
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Advisor error: {type(exc).__name__}") from exc


@app.post("/api/not_sure")
async def not_sure(
    message: str = Form(""),
    history: str = Form("[]"),
):
    """Return the static safe response without selecting a disease candidate."""
    del history
    language = detect_language(message)
    answer = (
        FIXED_TAMIL_STRINGS["not_sure"]
        if language == "ta"
        else UNCONFIRMED_NONE_OF_THESE_MESSAGE
    )
    return {
        "answer": answer,
        "status": "not_sure",
        "crop": None,
        "disease": None,
        "candidate_diseases": [],
        "sources": [],
        "language": language,
        "translation_safety_passed": True if language == "ta" else None,
        "explanation": None,
    }


@app.post("/api/chat")
async def chat(
    message: str = Form(""),
    history: str = Form("[]"),
    image: UploadFile | None = File(None),
    crop: str = Form(""),
):
    if not message.strip() and image is None:
        raise HTTPException(status_code=400, detail="Enter a question or upload a leaf image.")

    question = message
    language = detect_language(message)
    declared_crop = _canonical_crop(crop) if str(crop or "").strip() else None
    if str(crop or "").strip() and declared_crop is None:
        raise HTTPException(status_code=400, detail="Choose Potato, Tomato, or Rice as the crop.")

    if image is None:
        symptom_crop = ambiguous_symptom_crop(
            message,
            retriever.documents,
            declared_crop=declared_crop,
        )
        if symptom_crop:
            return _ambiguous_symptom_response(symptom_crop, language)

    if image is None:
        supported_crop_tokens = {
            "potato", "tomato", "rice",
            "உருளைக்கிழங்கு", "தக்காளி", "அரிசி", "நெல்",
        }
        message_lower = message.lower()
        fast_supported_crops = any(token in message_lower for token in {"potato", "tomato", "rice"}) or any(
            token in message for token in {"உருளைக்கிழங்கு", "தக்காளி", "அரிசி", "நெல்"}
        )
        if language == "ta" and not fast_supported_crops:
            return {
                "answer": "I support Potato, Tomato, and Rice. Please mention one of these crops or upload a leaf image.",
                "status": "out_of_scope",
                "crop": None,
                "disease": None,
                "language": language,
                "translation_safety_passed": None,
                "assessment": {"status": "out_of_scope"},
                "sources": [],
                "web_evidence": {},
                "selected_action": None,
                "timing_advice": None,
                "reason": "No supported crop mentioned in the question.",
                "explanation": None,
            }

    if language == "ta":
        question = translate_to_english(message, llm_client)

    image_bytes = None
    mime_type = None
    if image is not None:
        mime_type = image.content_type or ""
        if mime_type not in SUPPORTED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP leaf image.")
        image_bytes = await image.read()
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    if image is None:
        quick_context = understand_query(question, retriever.documents, qa_retriever)
        if quick_context.status == "broad" and quick_context.crop:
            return _ambiguous_symptom_response(quick_context.crop, language)
        if quick_context.status in {"general_qa", "out_of_scope"}:
            answer = quick_context.direct_answer or (
                "I don't have that information in my current knowledge base."
                if quick_context.status == "general_qa"
                else "I support Potato, Tomato, and Rice. Please mention one of these crops or upload a leaf image."
            )
            return {
                "answer": answer,
                "status": quick_context.status,
                "crop": quick_context.crop,
                "disease": quick_context.disease,
                "language": language,
                "translation_safety_passed": None,
                "assessment": {"status": quick_context.status},
                "sources": [],
                "web_evidence": {},
                "selected_action": None,
                "timing_advice": None,
                "reason": quick_context.confidence_note,
                "explanation": None,
            }

    if not llm_configured:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in the local .env file.",
        )

    try:
        assessment = analyze_multimodal(
            question,
            _history_text(history),
            image_bytes,
            mime_type,
        )
        result = _recommend_from_assessment(
            assessment,
            question,
            _history_text(history),
            image_attached=image_bytes is not None,
            declared_crop=declared_crop,
            language=language,
        )
        result["language"] = language
        if language == "ta":
            _translate_result_to_tamil(result)
        else:
            result.pop("_tamil_answer", None)
            result["translation_safety_passed"] = None
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Advisor error: {type(exc).__name__}") from exc
