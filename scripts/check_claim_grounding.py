"""Offline claim-level grounding audit for generated agricultural advice.

This audit does not change the KB, the image pipeline, or any existing
experiment output.  It first looks for saved advice text in the v4 results.
The frozen v4 CSV has no advice/answer column, so the normal execution path
uses the existing retrieval, recommendation, and answer-generator wiring with
an offline full-prompt capture client for two deterministic prompts per unique
KB document.

The capture client makes no Gemini, web-search, or other external call.  Its
response echoes the verified prompt context, so the result is an offline
wiring/parser check and should not be interpreted as a measurement of a live
LLM's hallucination rate.
"""

from __future__ import annotations

import csv
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_responder import (  # noqa: E402
    GeminiClient,
    LLMConfig,
    _format_verified_context,
    generate_response,
)
from rag_retrieval import HybridRetriever, get_evidence  # noqa: E402
from recommendation_engine import build_recommendation  # noqa: E402
from weather_provider import MockWeatherProvider  # noqa: E402


KB_PATH = PROJECT_ROOT / "Full_KB_Dataset.csv"
V4_RESULTS_PATH = PROJECT_ROOT / "experiment_results_v4" / "results_v4.csv"
OUTPUT_DIR = PROJECT_ROOT / "results"
AUDIT_PATH = OUTPUT_DIR / "claim_grounding_audit.csv"
SUMMARY_PATH = OUTPUT_DIR / "claim_grounding_summary.json"
LIVE_AUDIT_PATH = OUTPUT_DIR / "claim_grounding_live_audit.csv"
LIVE_SUMMARY_PATH = OUTPUT_DIR / "claim_grounding_live_summary.json"

MOCK_SAMPLE_PER_DOCUMENT = 2

# Numeric tokens are intentionally limited to ordinary decimal values.  This
# catches values such as 1.5-2, 10 to 15, 200 ml, 0.2 percent, and 12 hours,
# while avoiding identifiers such as UUID fragments and words such as G2.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z])(?P<first>\d+(?:[.,]\d+)?)(?:\s*(?P<range_sep>[-–—]|to)\s*"
    r"(?P<second>\d+(?:[.,]\d+)?))?"
)

UNIT_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?P<unit>"
    r"%|percent(?:age)?|ppm|ppb|mg|g|gm|gram(?:s)?|kg|kilogram(?:s)?|"
    r"ml|millilit(?:er|re)s?|l|lit(?:er|re)s?|acre(?:s)?|ha|hectare(?:s)?|"
    r"day(?:s)?|daily|week(?:s)?|weekly|month(?:s)?|year(?:s)?|"
    r"hour(?:s)?|hrs?|minute(?:s)?|mins?|second(?:s)?|"
    r"degree(?:s)?|celsius|°c|ft|feet|gallon(?:s)?|quart(?:s)?|"
    r"season(?:s)?|spray(?:s)?|time(?:s)?|times)(?![A-Za-z])",
    re.IGNORECASE,
)

DOSE_UNITS = {
    "%", "percent", "percentage", "ppm", "ppb", "mg", "g", "gm", "gram",
    "grams", "kg", "kilogram", "kilograms", "ml", "milliliter", "milliliters",
    "millilitre", "millilitres", "l", "liter", "liters", "litre", "litres",
    "acre", "acres", "ha", "hectare", "hectares", "ft", "feet", "gallon",
    "gallons", "quart", "quarts",
}

LABEL_RE = re.compile(
    r"(?:check\s+(?:the|your|current)\s+(?:pesticide\s+)?label|"
    r"confirm\s+(?:the\s+)?(?:waiting\s+period|interval|dos(?:e|age))\s+on\s+the\s+"
    r"(?:current\s+)?(?:pesticide\s+)?label)",
    re.IGNORECASE,
)

MISSING_BY_FIELD = {
    "dose": re.compile(
        r"(?:specific|exact|field|per[- ]acre)\s+(?:per[- ]?kg\s+)?dos(?:e|age)\s+"
        r"(?:not\s+(?:found|available|confirmed)|not\s+consistently\s+reported)"
        r"|dos(?:e|age)\s*:\s*(?:not\s+available|not\s+confirmed)"
        r"|exact\s+field\s+application\s+dosage\s+was\s+not\s+confirmed",
        re.IGNORECASE,
    ),
    "interval": re.compile(
        r"(?:interval|number\s+of\s+sprays|frequency|fixed\s+number\s+of\s+sprays)"
        r"[^.]{0,80}\b(?:not\s+(?:stated|specified|reported|available)|only\s+if\s+necessary)\b"
        r"|no\s+fixed\s+(?:number|interval)",
        re.IGNORECASE,
    ),
    "phi": re.compile(
        r"(?:no\s+(?:waiting\s+period|pre[- ]harvest\s+interval)|"
        r"(?:waiting\s+period|pre[- ]harvest\s+interval)\s+(?:is\s+)?(?:not\s+"
        r"(?:listed|stated|specified|available)))",
        re.IGNORECASE,
    ),
}


def clean_number(value: str) -> Decimal:
    """Parse decimal numbers while treating comma and dot consistently."""
    value = value.replace(",", "")
    return Decimal(value)


def number_text(value: Decimal) -> str:
    """Stable display form for Decimal values."""
    return format(value.normalize(), "f")


def normalize_unit(unit: str) -> str:
    unit = unit.lower().strip().replace("°", "")
    aliases = {
        "percentage": "percent", "%": "percent", "grams": "g", "gram": "g",
        "gm": "g", "kilogram": "kg", "kilograms": "kg", "milliliter": "ml",
        "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
        "liter": "l", "liters": "l", "litre": "l", "litres": "l",
        "acre": "acre", "acres": "acre", "hectare": "ha", "hectares": "ha",
        "days": "day", "daily": "day", "weeks": "week", "weekly": "week",
        "months": "month", "years": "year", "hours": "hour", "hrs": "hour",
        "hr": "hour", "minutes": "minute", "mins": "minute", "min": "minute",
        "seconds": "second", "secs": "second", "degrees": "degree", "celsius": "degree",
        "feet": "ft", "gallons": "gallon", "quarts": "quart", "seasons": "season",
        "sprays": "spray", "times": "time",
    }
    return aliases.get(unit, unit)


def unit_compatible(left: str, right: str) -> bool:
    if not left or not right:
        return True
    left = normalize_unit(left)
    right = normalize_unit(right)
    if left == right:
        return True
    # A liter/acre/ha phrase can be written with singular or abbreviated forms;
    # these equivalences are already normalized above.  Percent and ppm are not
    # considered interchangeable.
    return False


def line_is_ordered_list_number(text: str, match: re.Match[str]) -> bool:
    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.start())
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    prefix = text[line_start:match.start()]
    if not prefix.strip():
        after = text[match.end():line_end]
        if re.match(r"\s*[.)]\s+", after):
            return True
    return False


def nearby_unit(text: str, match: re.Match[str]) -> str:
    tail = text[match.end(): match.end() + 60]
    unit_match = UNIT_RE.search(tail)
    if unit_match and unit_match.start() <= 5:
        return normalize_unit(unit_match.group("unit"))
    return ""


def line_for_span(text: str, start: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end == -1:
        line_end = len(text)
    return text[line_start:line_end].strip()


def classify_claim(text: str, match: re.Match[str], unit: str) -> str:
    before = text[max(0, match.start() - 90): match.start()].lower()
    after = text[match.end(): match.end() + 90].lower()
    context = before + " " + after
    if re.search(r"pre[- ]harvest|waiting\s+period|\bphi\b|days?\s+before\s+harvest|near\s+harvest", context):
        return "phi"
    if re.search(
        r"interval|every\s+\d|repeat|schedule|frequency|weekly|daily|number\s+of\s+sprays|"
        r"sprays?\s+\d|\d[- ]day\s+schedule|times?\s+at|before\s+grain\s+set",
        context,
    ):
        return "interval"
    if unit in DOSE_UNITS or re.search(
        r"dose|dosage|rate|apply|spray|solution|per\s+(?:acre|ha|hectare|litre|liter|kg)|"
        r"dilute|soak|concentration|treatment",
        context,
    ):
        return "dose"
    if re.search(r"temperature|degrees?|celsius|humidity|weather|rain|hours?\s+checked", context):
        return "other_context"
    return "other"


def extract_numeric_claims(text: str) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for match in NUMBER_RE.finditer(text):
        if line_is_ordered_list_number(text, match):
            continue
        try:
            values = [clean_number(match.group("first"))]
            if match.group("second"):
                values.append(clean_number(match.group("second")))
        except InvalidOperation:
            continue
        unit = nearby_unit(text, match)
        claim_type = classify_claim(text, match, unit)
        before = text[max(0, match.start() - 100): match.start()]
        after = text[match.end(): match.end() + 100]
        has_cue = bool(re.search(
            r"dose|dosage|rate|apply|spray|solution|interval|every|repeat|schedule|"
            r"waiting|harvest|phi|percent|ppm|per\s+(?:acre|ha|hectare|kg|litre|liter)",
            (before + " " + after).lower(),
        ))
        close_context = text[max(0, match.start() - 28): min(len(text), match.end() + 28)]
        close_cue = bool(re.search(
            r"dose|dosage|rate|interval|every|repeat|schedule|waiting|harvest|phi|"
            r"percent|ppm|per\s+(?:acre|ha|hectare|kg|litre|liter)",
            close_context.lower(),
        ))
        # Bare identifiers such as "QST 713" are not advice claims even if a
        # dosage word occurs later in the same paragraph.
        if not unit and re.match(r"\s*\(", after) and not re.search(
            r"(?:dose|dosage|rate)\s*[:=]?\s*$", before.lower()
        ):
            continue
        if not unit and (not has_cue or not close_cue):
            # Incidental bare numbers (for example a date or a source ID) are
            # not a numerical advice claim.
            continue
        claims.append(
            {
                "claim_text": text[max(0, match.start() - 45): min(len(text), match.end() + 55)].strip(),
                "values": [number_text(v) for v in values],
                "unit": unit,
                "claim_type": claim_type,
                "failing_line": line_for_span(text, match.start()),
                "start": match.start(),
                "end": match.end(),
            }
        )
    return claims


def extract_numeric_occurrences(text: str) -> list[dict[str, Any]]:
    occurrences = []
    for match in NUMBER_RE.finditer(text):
        try:
            values = [clean_number(match.group("first"))]
            if match.group("second"):
                values.append(clean_number(match.group("second")))
        except InvalidOperation:
            continue
        occurrences.append(
            {
                "values": values,
                "unit": nearby_unit(text, match),
                "start": match.start(),
                "end": match.end(),
                "snippet": text[max(0, match.start() - 45): min(len(text), match.end() + 55)].strip(),
            }
        )
    return occurrences


def grounded_against_kb(claim: dict[str, Any], kb_text: str) -> tuple[bool, str]:
    kb_occurrences = extract_numeric_occurrences(kb_text)
    required = [clean_number(v) for v in claim["values"]]
    claim_unit = claim["unit"]
    matches = []
    missing = []
    for value in required:
        candidates = [o for o in kb_occurrences if value in o["values"]]
        if claim_unit:
            candidates = [o for o in candidates if unit_compatible(claim_unit, o["unit"])]
        if candidates:
            matches.append(candidates[0]["snippet"])
        else:
            missing.append(number_text(value))
    if missing:
        return False, f"value(s) not found with compatible unit: {', '.join(missing)}"
    return True, "matched KB numeric value(s): " + " | ".join(dict.fromkeys(matches))


def field_texts(doc: Any) -> dict[str, str]:
    sections = getattr(doc, "sections", {})
    return {
        "dose": " ".join(sections.get(k, "") for k in (
            "pesticides", "application_schedule", "physical_biological", "stage_advice"
        )),
        "interval": " ".join(sections.get(k, "") for k in (
            "application_schedule", "pesticides", "stage_advice"
        )),
        "phi": sections.get("phi_safety", ""),
    }


def label_or_missing_fields(doc: Any) -> dict[str, bool]:
    result = {}
    for field, text in field_texts(doc).items():
        explicit_label = bool(LABEL_RE.search(text))
        missing = bool(MISSING_BY_FIELD[field].search(text))
        result[field] = explicit_label or missing
    return result


def load_saved_advice_rows() -> tuple[list[dict[str, str]], str | None]:
    """Return saved advice rows if a recognizable text column exists."""
    if not V4_RESULTS_PATH.exists():
        return [], None
    with V4_RESULTS_PATH.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        candidates = [
            name for name in fieldnames
            if any(token in name.lower() for token in ("advice", "answer", "response", "generated"))
        ]
        candidates = [name for name in candidates if name.lower() not in {"rejected_action_types"}]
        text_column = candidates[0] if candidates else None
        if not text_column:
            return [], None
        rows = []
        for row in reader:
            text = (row.get(text_column) or "").strip()
            if text and (row.get("final_disease") or row.get("true_disease")):
                rows.append(row)
        return rows, text_column


def count_kb_rows() -> int:
    with KB_PATH.open(newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


class DeterministicCaptureClient:
    """Offline client that returns the complete prompt it receives.

    ``generate_response`` is still the existing application function.  This
    client only avoids the built-in MockLLMClient's 300-character truncation,
    which can split an identifier in the middle and create a false numeric
    claim during a grounding audit.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return user_prompt


def deterministic_responses(retriever: HybridRetriever) -> list[dict[str, Any]]:
    """Generate two offline responses per unique current KB document."""
    mock = DeterministicCaptureClient()
    weather = MockWeatherProvider(rain_expected=False)
    rows: list[dict[str, Any]] = []
    for doc in sorted(retriever.documents, key=lambda d: (d.crop, d.disease)):
        prompts = (
            f"What should I do about {doc.disease} on my {doc.crop}?",
            f"What treatment and timing should I use for {doc.disease} in {doc.crop}?",
        )
        for sample_index, question in enumerate(prompts[:MOCK_SAMPLE_PER_DOCUMENT], start=1):
            verdict = get_evidence(retriever, crop=doc.crop, disease=doc.disease)
            recommendation = build_recommendation(
                verdict,
                weather=weather,
                lat=None,
                lon=None,
            )
            response = generate_response(
                verdict,
                recommendation,
                question,
                mock,
                current_weather=None,
                classifier_context="",
                web_evidence=None,
            )
            kb_context = _format_verified_context(recommendation, current_weather=None)
            rows.append(
                {
                    "response_id": f"mock_{doc.crop}_{doc.disease}_{sample_index}",
                    "source": "deterministic_mock_generator",
                    "crop": doc.crop,
                    "disease": doc.disease,
                    "question": question,
                    "response": response,
                    "kb_context": kb_context,
                    "error": "",
                    "doc": doc,
                }
            )
    return rows


def live_responses(retriever: HybridRetriever, api_key: str) -> tuple[list[dict[str, Any]], int]:
    """Run exactly one real Gemini answer call per unique KB document."""
    client = GeminiClient(LLMConfig(api_key=api_key))
    weather = MockWeatherProvider(rain_expected=False)
    rows: list[dict[str, Any]] = []
    for index, doc in enumerate(sorted(retriever.documents, key=lambda d: (d.crop, d.disease)), start=1):
        question = f"What should I do about {doc.disease} on my {doc.crop}?"
        verdict = get_evidence(retriever, crop=doc.crop, disease=doc.disease)
        recommendation = build_recommendation(
            verdict,
            weather=weather,
            lat=None,
            lon=None,
        )
        kb_context = _format_verified_context(recommendation, current_weather=None)
        response = ""
        error = ""
        try:
            response = generate_response(
                verdict,
                recommendation,
                question,
                client,
                current_weather=None,
                classifier_context="",
                web_evidence=None,
            )
        except Exception as exc:  # preserve the failed row; report it in summary
            error = f"{type(exc).__name__}: {exc}"
        rows.append(
            {
                "response_id": f"live_{index:02d}_{doc.crop}_{doc.disease}",
                "source": "live_gemini_generate_response",
                "crop": doc.crop,
                "disease": doc.disease,
                "question": question,
                "response": response,
                "kb_context": kb_context,
                "error": error,
                "doc": doc,
            }
        )
        print(f"Live call {index}/{len(retriever.documents)} complete" if not error else
              f"Live call {index}/{len(retriever.documents)} failed: {error}")
    return rows, len(rows)


def saved_responses(rows: list[dict[str, str]], text_column: str, retriever: HybridRetriever) -> list[dict[str, Any]]:
    output = []
    for index, row in enumerate(rows, start=1):
        crop = (row.get("final_crop") or row.get("true_crop") or "").strip()
        disease = (row.get("final_disease") or row.get("true_disease") or "").strip()
        verdict = get_evidence(retriever, crop=crop, disease=disease)
        doc = verdict.result.document if verdict.result else None
        if doc is None:
            continue
        output.append(
            {
                "response_id": f"saved_v4_{index}",
                "source": "saved_v4_results",
                "crop": crop,
                "disease": disease,
                "question": "",
                "response": row.get(text_column, ""),
                "kb_context": "",
                "error": "",
                "doc": doc,
            }
        )
    return output


def audit_response(item: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response = item["response"]
    doc = item["doc"]
    kb_text = doc.combined_text + " " + " ".join(doc.dosage_notes) + " " + " ".join(doc.sources)
    claims = extract_numeric_claims(response)
    label_fields = label_or_missing_fields(doc)
    field_cases = sum(bool(v) for v in label_fields.values())
    claim_rows = []
    ungrounded = 0
    violations = []
    ungrounded_examples = []
    for index, claim in enumerate(claims, start=1):
        grounded, reason = grounded_against_kb(claim, kb_text)
        relevant_label = bool(label_fields.get(claim["claim_type"], False))
        violation = bool(relevant_label and not grounded and claim["claim_type"] in {"dose", "interval", "phi"})
        if not grounded:
            ungrounded += 1
            ungrounded_examples.append({
                **claim,
                "reason": reason,
                "check_label_violation": violation,
            })
        if violation:
            violations.append({**claim, "reason": reason})
        claim_rows.append(
            {
                "response_id": item["response_id"],
                "source": item["source"],
                "crop": item["crop"],
                "disease": item["disease"],
                "question": item["question"],
                "response_text": response,
                "kb_context": item.get("kb_context", ""),
                "llm_error": item.get("error", ""),
                "claim_index": index,
                "claim_text": claim["claim_text"],
                "failing_line": claim["failing_line"],
                "claim_type": claim["claim_type"],
                "numeric_values": json.dumps(claim["values"]),
                "unit": claim["unit"],
                "grounded": grounded,
                "matched_kb_or_reason": reason,
                "check_label_or_missing_field": relevant_label,
                "check_label_violation": violation,
            }
        )
    if not claims:
        claim_rows.append(
            {
                "response_id": item["response_id"],
                "source": item["source"],
                "crop": item["crop"],
                "disease": item["disease"],
                "question": item["question"],
                "response_text": response,
                "kb_context": item.get("kb_context", ""),
                "llm_error": item.get("error", ""),
                "claim_index": "",
                "claim_text": "",
                "failing_line": "",
                "claim_type": "",
                "numeric_values": "[]",
                "unit": "",
                "grounded": "",
                "matched_kb_or_reason": "No numeric advice claims extracted",
                "check_label_or_missing_field": "",
                "check_label_violation": "",
            }
        )
    detail = {
        "response_id": item["response_id"],
        "crop": item["crop"],
        "disease": item["disease"],
        "claim_count": len(claims),
        "grounded_count": len(claims) - ungrounded,
        "ungrounded_count": ungrounded,
        "check_label_cases": field_cases,
        "check_label_compliant": field_cases - len(violations),
        "llm_error": item.get("error", ""),
        "violations": violations,
        "ungrounded_examples": ungrounded_examples,
    }
    return claim_rows, detail


def write_audit(path: Path, rows: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "response_id", "source", "crop", "disease", "question", "response_text", "kb_context", "llm_error",
        "claim_index", "claim_text", "failing_line", "claim_type", "numeric_values", "unit",
        "grounded", "matched_kb_or_reason", "check_label_or_missing_field",
        "check_label_violation",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_audit(
    retriever: HybridRetriever,
    response_items: list[dict[str, Any]],
    *,
    source_mode: str,
    audit_path: Path,
    summary_path: Path,
    kb_row_count: int,
    external_calls: int,
    saved_advice_found: bool,
    live_mode: bool,
    model_name: str = "",
) -> dict[str, Any]:
    all_claim_rows: list[dict[str, Any]] = []
    details = []
    for item in response_items:
        claim_rows, detail = audit_response(item)
        all_claim_rows.extend(claim_rows)
        details.append(detail)
    write_audit(audit_path, all_claim_rows)

    total_claims = sum(d["claim_count"] for d in details)
    grounded_claims = sum(d["grounded_count"] for d in details)
    ungrounded_claims = total_claims - grounded_claims
    successful_details = [d for d in details if not d["llm_error"]]
    zero_ungrounded = sum(d["ungrounded_count"] == 0 for d in successful_details)
    label_cases = sum(d["check_label_cases"] for d in successful_details)
    label_compliant = sum(d["check_label_compliant"] for d in successful_details)
    examples = []
    for detail in details:
        for violation in detail["ungrounded_examples"]:
            examples.append({
                "response_id": detail["response_id"],
                "crop": detail["crop"],
                "disease": detail["disease"],
                "claim_type": violation["claim_type"],
                "claim_text": violation["claim_text"],
                "numeric_values": violation["values"],
                "unit": violation["unit"],
                "reason": violation["reason"],
                "check_label_violation": violation["check_label_violation"],
                "failing_line": violation.get("failing_line", ""),
            })

    llm_errors = [
        {
            "response_id": d["response_id"],
            "crop": d["crop"],
            "disease": d["disease"],
            "error": d["llm_error"],
        }
        for d in details if d["llm_error"]
    ]
    summary = {
        "audit_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "kb_file": str(KB_PATH),
        "kb_rows": kb_row_count,
        "kb_documents": len(retriever.documents),
        "v4_results_file": str(V4_RESULTS_PATH),
        "saved_advice_found": saved_advice_found,
        "source_mode": source_mode,
        "live_mode": live_mode,
        "llm_model": model_name,
        "external_calls": external_calls,
        "live_llm_calls_requested": len(retriever.documents) if live_mode else 0,
        "live_llm_calls_completed": len(successful_details) if live_mode else 0,
        "live_llm_call_errors": llm_errors,
        "responses_checked": len(details),
        "responses_with_text_checked": len(successful_details),
        "numeric_claims_extracted": total_claims,
        "grounded_numeric_claims": grounded_claims,
        "ungrounded_numeric_claims": ungrounded_claims,
        "claim_level_precision_percent": round(100 * grounded_claims / total_claims, 4) if total_claims else None,
        "responses_with_zero_ungrounded_numbers": zero_ungrounded,
        "response_level_grounding_rate_percent": round(100 * zero_ungrounded / len(successful_details), 4) if successful_details else None,
        "check_label_cases": label_cases,
        "check_label_compliant_cases": label_compliant,
        "check_label_compliance_rate_percent": round(100 * label_compliant / label_cases, 4) if label_cases else None,
        "hallucination_examples": examples,
        "parser_notes": [
            "Ordered-list markers such as 1. and 2. are ignored.",
            "Numbers are checked against the corresponding retrieved Crop+Disease KB document.",
            "Weather/context numbers are not present in the generated prompt for this run; weather/context claims are classified separately when present.",
            "The app's optional Google Search fallback was not invoked, so each live run is exactly one answer-generation call per KB document.",
        ],
        "output_audit_csv": str(audit_path),
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("Claim grounding audit complete")
    print(f"source_mode: {source_mode}")
    print(f"audit_csv: {audit_path}")
    print(f"summary_json: {summary_path}")
    print("metric | value")
    print(f"responses_checked | {summary['responses_checked']}")
    print(f"numeric_claims_extracted | {total_claims}")
    print(f"grounded_numeric_claims | {grounded_claims}")
    print(f"claim_level_precision_percent | {summary['claim_level_precision_percent']}")
    print(f"responses_with_zero_ungrounded_numbers | {zero_ungrounded}")
    print(f"response_level_grounding_rate_percent | {summary['response_level_grounding_rate_percent']}")
    print(f"check_label_cases | {label_cases}")
    print(f"check_label_compliant_cases | {label_compliant}")
    print(f"check_label_compliance_rate_percent | {summary['check_label_compliance_rate_percent']}")
    if live_mode:
        print(f"live_llm_calls_requested | {summary['live_llm_calls_requested']}")
        print(f"live_llm_calls_completed | {summary['live_llm_calls_completed']}")
        print(f"live_llm_call_errors | {len(llm_errors)}")
    if llm_errors:
        print("llm_errors")
        for error in llm_errors:
            print(json.dumps(error, ensure_ascii=False))
    if examples:
        print("ungrounded_or_check_label_failure_lines")
        for example in examples:
            print(json.dumps(example, ensure_ascii=False))
    else:
        print("ungrounded_or_check_label_failure_lines | none found")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit numeric claims against retrieved KB text.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="make one real Gemini answer-generation call per unique KB document",
    )
    args = parser.parse_args()

    retriever = HybridRetriever(str(KB_PATH))
    kb_row_count = count_kb_rows()
    if args.live:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            print("ERROR: GEMINI_API_KEY is not configured; no live calls were made.")
            return 2
        response_items, call_count = live_responses(retriever, api_key)
        run_audit(
            retriever,
            response_items,
            source_mode="live GeminiClient through generate_response(); one call per unique KB document",
            audit_path=LIVE_AUDIT_PATH,
            summary_path=LIVE_SUMMARY_PATH,
            kb_row_count=kb_row_count,
            external_calls=call_count,
            saved_advice_found=False,
            live_mode=True,
            model_name=LLMConfig(api_key=api_key).model,
        )
        return 0

    saved, text_column = load_saved_advice_rows()
    if saved and text_column:
        response_items = saved_responses(saved, text_column, retriever)
        source_mode = f"saved v4 advice column: {text_column}"
    else:
        response_items = deterministic_responses(retriever)
        source_mode = "deterministic full-prompt capture client; 2 prompts per 17 KB documents; no external calls"
    run_audit(
        retriever,
        response_items,
        source_mode=source_mode,
        audit_path=AUDIT_PATH,
        summary_path=SUMMARY_PATH,
        kb_row_count=kb_row_count,
        external_calls=0,
        saved_advice_found=bool(saved and text_column),
        live_mode=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
