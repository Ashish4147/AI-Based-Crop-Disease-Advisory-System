"""Build a deterministic, read-only explanation for verified pipeline results."""

from typing import Any

from rag_retrieval import CONFIDENCE_THRESHOLD
from tamil_glossary import CROP_NAMES_TA, DISEASE_NAMES_TA, FIXED_TAMIL_STRINGS


_IDENTIFICATION_SOURCES = {"cnn", "gemini", "text"}
_GRADCAM_CAPTION = (
    "Highlighted area is where the model looked. It shows attention, not proof of the disease."
)


def _json_value(value: Any) -> Any:
    """Convert known scalar values to JSON-friendly Python values without changing content."""
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def _build_identification(assessment: dict[str, Any]) -> dict[str, Any]:
    identification = {}
    source = assessment.get("identification_source")
    if source in _IDENTIFICATION_SOURCES:
        identification["source"] = source
    for field_name in ("crop", "disease", "confidence"):
        if field_name in assessment:
            identification[field_name] = _json_value(assessment[field_name])
    return identification


def _build_ranking(ranking_info: Any) -> dict[str, Any]:
    candidates = []
    for item in ranking_info or []:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue
        candidates.append({
            "disease": _json_value(item[0]),
            "final_weight": _json_value(item[1]),
        })
    return {
        "candidates": candidates,
        "per_signal_breakdown": "unavailable",
    }


def _symptom_lines(retriever: Any, crop: str | None, disease: str | None) -> list[str]:
    """Return at most three exact, whitespace-trimmed KB symptom lines."""
    if not crop or not disease or retriever is None:
        return []
    crop_norm = str(crop).strip().casefold()
    disease_norm = str(disease).strip().casefold()
    for document in getattr(retriever, "documents", []) or []:
        if (
            str(getattr(document, "crop", "")).strip().casefold() == crop_norm
            and str(getattr(document, "disease", "")).strip().casefold() == disease_norm
        ):
            sections = getattr(document, "sections", {}) or {}
            text = str(sections.get("symptoms", "") or "")
            return [line.strip() for line in text.splitlines() if line.strip()][:3]
    return []


def build_why_this_result(
    assessment: dict[str, Any] | None,
    status: str,
    crop: str | None,
    disease: str | None,
    retriever: Any,
    *,
    attention_overlay: str | None = None,
    existing_message: str | None = None,
) -> dict[str, Any]:
    """Build the small, grounded panel shown to the farmer.

    The panel deliberately contains no classifier probabilities, retrieval
    scores, confidence values, or free-text visual observations.
    """
    assessment = assessment or {}
    assessment_status = str(assessment.get("status") or "").strip().lower()
    status_norm = str(status or "").strip().lower()
    panel_status = assessment_status or status_norm

    if status_norm in {"crop_mismatch", "not_a_target_leaf"}:
        why_text = str(existing_message or "").strip()
        if status_norm == "crop_mismatch":
            predicted_crop = CROP_NAMES_TA.get(str(crop or "").strip(), str(crop or "").strip())
            declared_crop = ""
            if existing_message:
                for crop_name in CROP_NAMES_TA:
                    if crop_name.casefold() in existing_message.casefold():
                        declared_crop = CROP_NAMES_TA[crop_name]
                        if crop_name.casefold() != str(crop or "").casefold():
                            break
            tamil_why_text = FIXED_TAMIL_STRINGS["crop_mismatch"].format(
                predicted_crop=predicted_crop,
                declared_crop=declared_crop or "தேர்ந்தெடுத்த பயிர்",
            )
        else:
            tamil_why_text = FIXED_TAMIL_STRINGS["not_a_target_leaf"]
        return {
            "model_attention": None,
            "why_this_answer": why_text,
            "why_this_answer_tamil": tamil_why_text,
            "known_symptoms": None,
        }

    if panel_status == "healthy" or status_norm == "healthy":
        why_text = f"The photo pattern matched a healthy {crop or 'crop'} leaf."
        tamil_why_text = FIXED_TAMIL_STRINGS["why_healthy"].format(
            crop=CROP_NAMES_TA.get(str(crop or "").strip(), str(crop or "பயிர்"))
        )
        symptoms = []
    elif panel_status == "needs_confirmation" or status_norm == "needs_confirmation":
        candidate = disease
        if not candidate:
            candidates = assessment.get("candidates") or []
            candidate = candidates[0] if candidates else None
        if candidate:
            why_text = f"{candidate} and similar diseases look alike in photos, so your confirmation is needed."
            disease_name = DISEASE_NAMES_TA.get(
                str(candidate).strip(),
                DISEASE_NAMES_TA.get(
                    f"{str(crop or '').strip()} {str(candidate).strip()}",
                    str(candidate),
                ),
            )
            tamil_why_text = FIXED_TAMIL_STRINGS["why_needs_confirmation"].format(
                disease=disease_name
            )
        else:
            why_text = "The candidate diseases and similar diseases look alike in photos, so your confirmation is needed."
            tamil_why_text = FIXED_TAMIL_STRINGS["why_needs_confirmation"].format(
                disease=FIXED_TAMIL_STRINGS["candidate_diseases_generic"]
            )
        symptoms = _symptom_lines(retriever, crop, candidate)
    elif panel_status in {"uncertain", "broad", "unknown"} or status_norm in {"uncertain", "broad", "unknown", "abstain"}:
        why_text = "The model is not confident enough to name one disease."
        tamil_why_text = FIXED_TAMIL_STRINGS["why_uncertain"]
        candidates = assessment.get("candidates") or []
        candidate = candidates[0] if candidates else None
        symptoms = _symptom_lines(retriever, crop, candidate)
    else:
        matched_disease = disease or assessment.get("disease") or "this disease"
        why_text = (
            f"The photo pattern matched {matched_disease} strongly, above the safety level for "
            f"{crop or 'this crop'}."
        )
        disease_name = DISEASE_NAMES_TA.get(
            str(matched_disease).strip(),
            DISEASE_NAMES_TA.get(
                f"{str(crop or '').strip()} {str(matched_disease).strip()}",
                str(matched_disease),
            ),
        )
        tamil_why_text = FIXED_TAMIL_STRINGS["why_identified"].format(
            disease=disease_name,
            crop=CROP_NAMES_TA.get(str(crop or "").strip(), str(crop or "பயிர்")),
        )
        symptoms = _symptom_lines(retriever, crop, matched_disease)

    return {
        "model_attention": {
            "image": attention_overlay,
            "caption": _GRADCAM_CAPTION,
            "caption_tamil": FIXED_TAMIL_STRINGS["gradcam_caption"],
        },
        "why_this_answer": why_text,
        "why_this_answer_tamil": tamil_why_text,
        "known_symptoms": (
            {
                "label": (
                    "Typical signs from the knowledge base; compare with the photo. "
                    "They are not visually verified."
                ),
                "lines": symptoms,
            }
            if symptoms else None
        ),
    }


def build_explanation(
    assessment: dict[str, Any],
    verdict: Any,
    recommendation: Any,
    ranking_info: Any = None,
) -> dict:
    """Return a deterministic explanation assembled only from existing objects."""
    explanation = {}

    identification = _build_identification(assessment)
    if identification:
        explanation["identification"] = identification

    retrieval = {
        "threshold": CONFIDENCE_THRESHOLD,
        "status": verdict.status,
    }
    result = verdict.result
    if result is not None:
        if result.document is not None:
            retrieval["matched_crop"] = result.document.crop
            retrieval["matched_disease"] = result.document.disease
        retrieval["score"] = _json_value(result.score)
    explanation["retrieval"] = retrieval

    if ranking_info is not None:
        explanation["ranking"] = _build_ranking(ranking_info)

    decision = {}
    selected = recommendation.selected_action
    if selected is not None:
        decision["selected"] = {
            "action_type": selected.action_type,
            "score": _json_value(selected.score),
            "breakdown": _json_value(selected.score_breakdown),
        }

    rejected = []
    for candidate in recommendation.candidate_actions:
        if not candidate.feasible:
            rejected.append({
                "action_type": candidate.action_type,
                "reason": candidate.infeasible_reason,
            })
    decision["rejected"] = rejected
    explanation["decision"] = decision

    explanation["sources"] = _json_value(recommendation.sources)
    explanation["safety"] = {
        "hallucination_guard": "answer_generated_from_verified_kb_only",
        "abstained": verdict.status == "abstain",
    }
    return _json_value(explanation)
