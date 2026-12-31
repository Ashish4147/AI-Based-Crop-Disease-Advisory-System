"""Shared presentation guards for unconfirmed image diagnoses.

This module deliberately does not call the recommender or the LLM.  It only
formats diagnostic-safe KB evidence for cases where the user must confirm a
candidate before treatment advice is allowed.
"""

from __future__ import annotations

import re
from typing import Any

from tamil_glossary import (
    CROP_NAMES_TA,
    FIXED_TAMIL_STRINGS,
    tamil_candidate_name,
)


HEALTHY_CAVEAT = (
    "Looks healthy in this photo. If you still see spots, wilting or curling, "
    "please consult your local agriculture officer or KVK."
)

# EXPERT REVIEW: fixed non-treatment guidance for unconfirmed diagnoses.
UNCONFIRMED_GENERIC_SAFE_STEPS = (
    "While you confirm the disease: remove and destroy visibly infected leaves, keep your hands and tools clean, and consult your local agriculture officer or KVK before applying any pesticide."
)
UNCONFIRMED_UNCERTAIN_MESSAGE = (
    "The diagnosis is not certain, so treatment advice is withheld until you confirm a candidate."
)
UNCONFIRMED_NEEDS_CONFIRMATION_MESSAGE = (
    "These diseases look very similar in photos, so please confirm which one matches your plant before treatment advice is shown."
)
NONE_OF_THESE_BUTTON_TEXT = "None of these / I am not sure"
CONFIRM_FLOW_ACCURACY_PERCENT = 91
UNCONFIRMED_NONE_OF_THESE_MESSAGE = (
    "While you are not sure: remove and destroy infected leaves and crop stubble, use clean disease-free seed for the next crop, apply fertilizer only as per a soil test, and take a photo of the affected leaves to your nearest KVK or agriculture officer before using any pesticide."
)
UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL = (
    FIXED_TAMIL_STRINGS["not_sure"]
)
CROP_MISMATCH_MESSAGE_TEMPLATE = (
    "The photo looks like a {predicted_crop} leaf, but you selected {declared_crop}. "
    "Please check the crop and upload a clear close-up photo of a single leaf. "
    "If you are unsure, consult your local agriculture officer or KVK."
)
CROP_MISMATCH_MESSAGE_TAMIL_TEMPLATE = (
    FIXED_TAMIL_STRINGS["crop_mismatch"]
)

_SAFE_STEP_MARKERS = (
    "sanit", "clean", "remove", "destroy", "dispose", "monitor", "scout",
    "weed-free", "field sanitation", "air circulation",
)
_UNSAFE_STEP_RE = re.compile(
    r"\b(?:fungicide|pesticide|spray|chemical|dose|dosage|apply|application|"
    r"kg|g/|ml|litre|liter|acre|ha|day|days|week|weeks|month|months|year|years|"
    r"interval|phi|waiting|treat|treatment)\b|\d",
    flags=re.IGNORECASE,
)


def apply_crop_consistency(
    status: str,
    predicted_crop: str | None,
    declared_crop: str | None,
) -> str:
    """Apply the user-declared crop gate after the classifier/OOD status."""
    if status == "not_a_target_leaf":
        return status
    predicted = str(predicted_crop or "").strip().casefold()
    declared = str(declared_crop or "").strip().casefold()
    if predicted and declared and predicted != declared:
        return "crop_mismatch"
    return status


def crop_mismatch_message(predicted_crop: str, declared_crop: str) -> str:
    return CROP_MISMATCH_MESSAGE_TEMPLATE.format(
        predicted_crop=str(predicted_crop or "").strip().lower(),
        declared_crop=str(declared_crop or "").strip().lower(),
    )


def crop_mismatch_message_tamil(predicted_crop: str, declared_crop: str) -> str:
    predicted = CROP_NAMES_TA.get(
        str(predicted_crop or "").strip().title(),
        str(predicted_crop or "").strip().lower(),
    )
    declared = CROP_NAMES_TA.get(
        str(declared_crop or "").strip().title(),
        str(declared_crop or "").strip().lower(),
    )
    return CROP_MISMATCH_MESSAGE_TAMIL_TEMPLATE.format(
        predicted_crop=predicted,
        declared_crop=declared,
    )


def _document_lookup(retriever: Any, crop: str, disease: str) -> Any:
    crop_norm = str(crop or "").strip().casefold()
    disease_norm = str(disease or "").strip().casefold()
    return next(
        (
            document
            for document in retriever.documents
            if str(document.crop).strip().casefold() == crop_norm
            and str(document.disease).strip().casefold() == disease_norm
        ),
        None,
    )


def _first_non_empty_lines(text: str, limit: int) -> list[str]:
    return [line.strip() for line in str(text or "").splitlines() if line.strip()][:limit]


def _confirmation_accuracy_line(tamil: bool) -> str:
    error_percent = 100 - CONFIRM_FLOW_ACCURACY_PERCENT
    if tamil:
        return FIXED_TAMIL_STRINGS["confirm_flow_accuracy_line"].replace(
            "W", str(error_percent)
        ) + " " + FIXED_TAMIL_STRINGS["symptoms_above_instruction"]
    return (
        "In our tests on photos like this, the best match was wrong in about "
        f"{error_percent}% of cases, so please compare the symptoms carefully. "
        "Please compare the symptoms above with your plant."
    )


def _safe_kb_steps(documents: list[Any]) -> list[str]:
    """Return only exact KB lines that are clearly non-treatment safety steps."""
    steps: list[str] = []
    for document in documents:
        for section_name in ("preventive", "physical_biological"):
            text = str(document.sections.get(section_name, "") or "")
            for raw_line in re.split(r"[\r\n]+|(?<=[.!?])\s+", text):
                line = raw_line.strip(" -•\t")
                if (
                    len(line) >= 12
                    and any(marker in line.casefold() for marker in _SAFE_STEP_MARKERS)
                    and not _UNSAFE_STEP_RE.search(line)
                    and line not in steps
                ):
                    steps.append(line)
    return steps


def order_candidates_by_classifier_confidence(
    candidates: list[str],
    calibrated_probabilities: dict[str, float],
    tie_breaker: list[str],
) -> list[str]:
    """Sort by calibrated probability, consulting the supplied ranking only for near-ties."""
    original_order = {name: index for index, name in enumerate(candidates)}
    tie_order = {name: index for index, name in enumerate(tie_breaker)}
    ordered = sorted(
        candidates,
        key=lambda name: (
            -float(calibrated_probabilities.get(name, 0.0)),
            original_order[name],
        ),
    )
    result: list[str] = []
    start = 0
    while start < len(ordered):
        end = start + 1
        lead_probability = float(calibrated_probabilities.get(ordered[start], 0.0))
        while end < len(ordered):
            next_probability = float(calibrated_probabilities.get(ordered[end], 0.0))
            if lead_probability - next_probability >= 0.001:
                break
            end += 1
        near_ties = ordered[start:end]
        near_ties.sort(
            key=lambda name: (
                tie_order.get(name, len(tie_order)),
                original_order[name],
            )
        )
        result.extend(near_ties)
        start = end
    return result


def build_unconfirmed_response(
    crop: str,
    ranked_candidates: list[tuple[str, float]],
    retriever: Any,
    *,
    status: str = "uncertain",
    language: str = "en",
) -> tuple[str, list[dict[str, Any]]]:
    """Build candidate-only text and structured candidate data.

    Only diagnostic ``symptoms`` and ``favourable`` KB sections are exposed.
    Treatment-bearing sections (including pesticides, schedules, PHI, and
    physical/biological actions) are intentionally not used here.
    """
    candidate_data: list[dict[str, Any]] = []
    documents: list[Any] = []
    tamil = language == "ta"
    opening = (
        FIXED_TAMIL_STRINGS["needs_confirmation"]
        if tamil and status == "needs_confirmation"
        else FIXED_TAMIL_STRINGS["uncertain"]
        if tamil
        else UNCONFIRMED_NEEDS_CONFIRMATION_MESSAGE
        if status == "needs_confirmation"
        else UNCONFIRMED_UNCERTAIN_MESSAGE
    )
    lines = [
        opening,
        (
            FIXED_TAMIL_STRINGS["candidate_heading"]
            if tamil
            else "Candidates are ordered by classifier confidence (highest first):"
        ),
    ]

    for item in ranked_candidates:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue
        disease, weight = str(item[0]), float(item[1])
        document = _document_lookup(retriever, crop, disease)
        if document is None:
            continue
        documents.append(document)
        features = {
            key: str(document.sections.get(key, "") or "")
            for key in ("symptoms", "favourable")
            if str(document.sections.get(key, "") or "").strip()
        }
        display_rank = len(candidate_data) + 1
        candidate_tag = (
            FIXED_TAMIL_STRINGS["best_match_tag"]
            if tamil and display_rank == 1
            else FIXED_TAMIL_STRINGS["also_possible_tag"]
            if tamil
            else "Best match (not certain)"
            if display_rank == 1
            else "Also possible"
        )
        candidate_data.append({
            "crop": document.crop,
            "disease": document.disease,
            "label": (
                tamil_candidate_name(document.crop, document.disease)
                if tamil
                else f"{document.crop} {document.disease}"
            ),
            "rank": display_rank,
            "tag": candidate_tag,
            "features": features,
        })
        candidate_label = (
            tamil_candidate_name(document.crop, document.disease)
            if tamil
            else f"{document.crop} — {document.disease}"
        )
        lines.append(f"\n{candidate_tag}: {candidate_label}")
        symptom_lines = _first_non_empty_lines(features.get("symptoms", ""), 3)
        favourable_lines = _first_non_empty_lines(features.get("favourable", ""), 2)
        if status == "uncertain":
            symptom_lines = [
                line for line in symptom_lines
                if not re.search(r"\d|%", line)
            ]
            favourable_lines = [
                line for line in favourable_lines
                if not re.search(r"\d|%", line)
            ]
        if symptom_lines:
            lines.append(
                "   " + (
                    FIXED_TAMIL_STRINGS["symptoms_heading"]
                    if tamil else "Symptoms:"
                )
            )
            lines.extend(f"   - {line}" for line in symptom_lines)
        if favourable_lines:
            lines.append(
                "   " + (
                    FIXED_TAMIL_STRINGS["favourable_conditions_heading"]
                    if tamil else "Favourable conditions:"
                )
            )
            lines.extend(f"   - {line}" for line in favourable_lines)

    rice_disease_set = {
        (candidate["crop"], candidate["disease"])
        for candidate in candidate_data
    }
    if (
        status == "needs_confirmation"
        and len(candidate_data) == 2
        and rice_disease_set == {("Rice", "Brown Spot"), ("Rice", "Leaf Blast")}
    ):
        quick_check = (
            FIXED_TAMIL_STRINGS["rice_brown_spot_leaf_blast_quick_check"].format(
                none_of_these_button=FIXED_TAMIL_STRINGS["none_of_these_button"]
            )
            if tamil
            else (
                "Quick check: if the spots are pointed at both ends with a grey centre, "
                "it is more likely Leaf Blast. If they are small round or oval spots like "
                "sesame seeds with a dark brown edge, it is more likely Brown Spot. If you "
                "cannot tell, choose 'None of these / I am not sure'."
            )
        )
        lines.append(f"\n{quick_check}")

    if status == "needs_confirmation" and candidate_data:
        lines.append(f"\n{_confirmation_accuracy_line(tamil)}")

    if not candidate_data:
        lines.append(
            "\n" + (
                FIXED_TAMIL_STRINGS["no_verified_candidate"]
                if tamil else
                "No verified candidate document was available for display."
            )
        )

    lines.append(
        f"\n{FIXED_TAMIL_STRINGS['safe_steps'] if tamil else UNCONFIRMED_GENERIC_SAFE_STEPS}"
    )

    choice_line = (
        FIXED_TAMIL_STRINGS["choose_candidate"]
        if tamil
        else (
            "Choose one candidate to request disease-specific advice, or choose "
            f"'{NONE_OF_THESE_BUTTON_TEXT}'."
        )
    )
    lines.append(f"\n{choice_line}")
    return "\n".join(lines), candidate_data


def build_unconfirmed_explanation(
    assessment: dict[str, Any],
    ranked_candidates: list[tuple[str, float]],
    status: str,
) -> dict[str, Any]:
    explanation = {
        "identification": {
            "source": assessment.get("identification_source", "cnn"),
            "crop": assessment.get("crop"),
            "confidence": assessment.get("confidence"),
        },
        "ranking": {
            "candidates": [
                {"disease": disease}
                for disease, weight in ranked_candidates
            ],
            "ordering_method": "classifier_confidence",
        },
        "retrieval": {"status": status, "matched_crop": assessment.get("crop")},
        "decision": {"selected": None, "rejected": []},
        "sources": [],
        "safety": {
            "hallucination_guard": "treatment_withheld_until_user_confirmation",
            "abstained": True,
        },
    }
    return explanation


def append_healthy_caveat(answer: str) -> str:
    answer = str(answer or "").strip()
    if HEALTHY_CAVEAT in answer:
        return answer
    return f"{answer}\n\n{HEALTHY_CAVEAT}" if answer else HEALTHY_CAVEAT
