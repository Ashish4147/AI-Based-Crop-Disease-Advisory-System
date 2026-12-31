"""
llm_responder.py
-------------------
Final pipeline stage: turns your verified (or partially-verified) evidence into
a natural, farmer-friendly answer using Google Gemini's free API.

THE RULE THIS FILE ENFORCES (read before changing prompts)
The LLM is NEVER allowed to invent a disease name, chemical name, or dosage
number that didn't come from your KB. Its only jobs are:
  - Band 1 (verified): rephrase your ALREADY-VERIFIED evidence into a
    friendly paragraph. No new facts allowed at all.
  - Band 2 (weak match): the crop is in your KB, but nothing matched
    confidently. The LLM may give general, safe, non-chemical guidance
    (things like "monitor the plant, remove affected leaves, ensure good
    drainage") and must clearly say this isn't a confirmed diagnosis. It is
    explicitly forbidden from naming a specific pesticide or dosage here --
    that's the whole point of keeping this band separate from Band 1.
  - Band 3 (out of scope): crop isn't in the KB at all. Straight redirect,
    no LLM needed.
This is enforced two ways: the system prompts below spell out the rule in
plain language, AND generate_response() picks which band to run based on
your existing verdict/recommendation objects -- so Band 2 physically never
receives the specific KB pesticide text to begin with (it's excluded from
what's sent to the model, not just told not to use it).

SETUP
1. Go to https://aistudio.google.com/apikey, sign in with a Google account,
   click "Create API key" -- no credit card needed.
2. Set it as an environment variable (don't hardcode it in your code):
   Windows (PowerShell):  $env:GEMINI_API_KEY = "your-key-here"
   Then run your script in the SAME terminal window.
"""

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional
import requests

from dose_gate import DOSE_GATE_NOTICE, validate_answer
from rag_retrieval import EvidenceVerdict
from recommendation_engine import Recommendation
from weather_provider import CurrentWeather


BAND1_SYSTEM_PROMPT = """You are helping explain a verified crop-disease treatment
recommendation to a farmer in plain, simple language. You are given ALREADY-VERIFIED
information below. Rephrase it naturally and warmly, but do NOT add any disease name,
chemical name, dosage number, or fact that is not explicitly present in the information
given to you. If something wasn't given to you, don't mention it. If the farmer asks
multiple questions, answer each part. If they ask about a pesticide, chemical, or spray,
include the complete verified pesticide option and dosage-verification status when that
information is present. Do not rank a product as "best" or "cheapest" unless the verified
information supports that comparison; if price or a product comparison is not provided,
say so plainly. Keep it concise, practical, and easy for a non-expert to follow.
Never describe a product or treatment option as "verified", "approved", or
"registered"; say it is "listed in the records" instead. Do not state that dosage
information is inconsistently or incompletely reported; the application provides
dosage guidance separately. Do not start with a greeting.
Do not add a photo-opening sentence; the application adds that separately when needed.
Do not state that a photo confirms the diagnosis or say that the crop is affected by
the disease.
Do not mention internal classifier routing, raw labels, confidence scores, retrieval
scores, model filenames, or evidence-status fields. Treat `[KB VERIFIED]` and
`[WEB VERIFIED]` blocks as separate evidence sources; never turn an unverified or
missing field into a factual claim. If a `[WEB CONFLICT]` block appears, do not
resolve or merge the conflicting claims; state that expert review is required.
The application displays source information separately below the answer."""

BAND2_SYSTEM_PROMPT = """You are helping a farmer with a question about a crop
disease. Our verified database does NOT have a confident match for their specific
situation. You may give general, safe, non-chemical guidance only (e.g. monitoring
the plant, removing affected leaves, improving drainage/airflow, avoiding overwatering,
general sanitation). You must NOT name any specific pesticide, chemical, or dosage --
we have no verified data to support one. Clearly and gently tell the farmer this is
general guidance, not a confirmed diagnosis, and that they should show the plant to a
local agricultural officer or extension worker before applying any treatment. If the
farmer asks multiple questions, answer each part within these safety limits. Do not
mention internal classifier routing, raw labels, confidence scores, retrieval scores,
model filenames, or evidence-status fields."""

HEALTHY_SYSTEM_PROMPT = """You are helping explain a crop photo result to a farmer.
The verified classifier result says the plant appears healthy. Answer the farmer's
question using only the information provided below. Do not invent a disease, chemical,
dosage, treatment, or additional crop fact. Clearly say that the photo was classified
as healthy and that no treatment is recommended based on this result. You may mention
the provided current weather, but do not claim that weather proves the plant is healthy.
Do not mention classifier confidence, raw labels, routing categories, internal model
names, or evidence-status fields."""


@dataclass
class LLMConfig:
    api_key: str
    # Flash-Lite variants get meaningfully higher free-tier rate limits than
    # regular Flash models -- Google's own docs (ai.google.dev/gemini-api/docs/
    # rate-limits, checked Sept 2026) confirm Lite models get several times
    # the token quota of standard Flash models at every usage tier. Switched
    # from gemini-3.6-flash after repeatedly hitting HTTP 429 during normal
    # testing. This project's LLM calls (rephrasing already-verified KB facts,
    # not open-ended reasoning) don't need a full Flash model's extra capability.
    # Check your actual live limit any time at https://aistudio.google.com/rate-limit
    # -- Google no longer publishes a fixed public number, it's tied to your
    # project's usage tier and can change.
    model: str = "gemini-3.5-flash-lite"


class GeminiClient:
    URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    MAX_ATTEMPTS = 3
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise ValueError("GeminiClient needs a non-empty api_key. See SETUP notes at the top of this file.")
        self.config = config

    def generate_content(self, system_prompt: str, contents: list[dict],
                         tools: Optional[list[dict]] = None,
                         google_search: bool = False) -> dict:
        """Call Gemini and return the raw generateContent response.

        The normal responder only needs generated text, while the LangChain
        adapter also needs Gemini function-call parts. Keeping the shared HTTP
        and retry logic here avoids creating a second Gemini client.
        """
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
        }
        tool_config = []
        if tools:
            tool_config.append({"function_declarations": tools})
        if google_search:
            # Gemini's built-in Google Search grounding tool. Its grounded
            # response includes groundingMetadata with search queries and URLs.
            tool_config.append({"google_search": {}})
        if tool_config:
            payload["tools"] = tool_config
        return self._post_json(payload)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        data = self.generate_content(
            system_prompt,
            [{"parts": [{"text": user_prompt}]}],
        )
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected Gemini response shape: {data}")

    def _post_json(self, payload: dict) -> dict:
        url = self.URL_TEMPLATE.format(model=self.config.model)
        headers = {
            "x-goog-api-key": self.config.api_key,
            "Content-Type": "application/json",
        }
        for attempt in range(self.MAX_ATTEMPTS):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=20)
            except requests.RequestException as e:
                if attempt == self.MAX_ATTEMPTS - 1:
                    raise RuntimeError(
                        f"Could not reach Gemini API (network issue: {type(e).__name__})."
                    ) from e
                print("Gemini is temporarily unreachable; retrying...")
                time.sleep(2 ** (attempt + 1))
                continue

            if resp.status_code == 200:
                break

            if resp.status_code in self.RETRYABLE_STATUS_CODES and attempt < self.MAX_ATTEMPTS - 1:
                print("Gemini is temporarily busy; retrying...")
                time.sleep(self._retry_delay(resp, attempt))
                continue

            if resp.status_code == 400:
                try:
                    detail = resp.json().get("error", {}).get("message", "")
                except (ValueError, AttributeError):
                    detail = ""
                suffix = f" Details: {detail}" if detail else ""
                raise RuntimeError(
                    "Gemini rejected the request (bad API key or malformed input)."
                    + suffix
                )
            if resp.status_code in self.RETRYABLE_STATUS_CODES:
                raise RuntimeError(
                    f"Gemini is temporarily unavailable (HTTP {resp.status_code}). "
                    "Please wait a moment and run the request again."
                )
            raise RuntimeError(f"Gemini API error: HTTP {resp.status_code}.")

        else:
            raise RuntimeError("Gemini did not return a response. Please try again.")

        return resp.json()

    @staticmethod
    def _retry_delay(response, attempt):
        """Honor a short Retry-After value without making the CLI wait too long."""
        retry_after = response.headers.get("Retry-After")
        try:
            return max(1.0, min(float(retry_after), 10.0))
        except (TypeError, ValueError):
            return float(2 ** (attempt + 1))


class MockLLMClient:
    """For offline testing -- doesn't call any real API."""
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return f"[MOCK LLM RESPONSE -- would call Gemini here]\nPrompt received:\n{user_prompt[:300]}..."


# ---------------------------------------------------------------------------
# Band selection + prompt building
# ---------------------------------------------------------------------------

def generate_response(
    verdict: EvidenceVerdict,
    recommendation: Recommendation,
    farmer_question: str,
    llm_client,
    current_weather: Optional[CurrentWeather] = None,
    classifier_context: str = "",
    web_evidence: Any = None,
    photo_context: bool = False,
) -> str:
    """Routes to the correct band and returns the final farmer-facing text.
    `recommendation` should come from recommendation_engine.build_recommendation(verdict, ...)."""

    # --- Band 3: crop entirely out of scope -- no LLM call needed ---
    if verdict.result is None:
        return _label_unverified(
            "I don't have verified information for this crop in my system yet. "
            "Please consult your local agricultural extension officer for advice on this. "
            f"(Farmer's question: \"{farmer_question}\")"
        )

    # --- Band 1: verified evidence exists ---
    if verdict.status == "verified":
        context = _format_verified_context(recommendation, current_weather)
        if web_evidence is not None and getattr(web_evidence, "status", "") == "web_verified":
            context += "\n\n" + _format_web_context(web_evidence)
        if classifier_context:
            context = (
                "Classifier context (for traceability; use the verified disease below):\n"
                f"{classifier_context}\n\n{context}"
            )
        user_prompt = f"Farmer's question: \"{farmer_question}\"\n\nVerified information:\n{context}"
        answer = llm_client.generate(BAND1_SYSTEM_PROMPT, user_prompt)
        answer = _validate_llm_answer(answer)
        if photo_context and recommendation.crop and recommendation.disease:
            opening = (
                f"The photo looks most consistent with {recommendation.disease} in "
                f"{recommendation.crop}. Please confirm with your local agriculture officer "
                "if the symptoms do not match."
            )
            answer_body = str(answer or "").strip()
            opening_pattern = r"\s+".join(
                re.escape(word) for word in opening.split()
            )
            answer_body = re.sub(
                rf"^(?:{opening_pattern}(?:\s+|$))+",
                "",
                answer_body,
                count=1,
                flags=re.IGNORECASE,
            ).strip()
            answer = f"{opening}\n\n{answer_body}".strip()
        final_answer = _label_verified(answer, web_evidence, recommendation)
        if (
            recommendation.crop
            and recommendation.disease
            and recommendation.disease.strip().casefold() != "healthy"
        ):
            from dose_table import (
                DOSE_TABLE_NOTICE,
                format_verified_dose_block,
                verified_doses,
            )

            dose_rows = verified_doses(recommendation.crop, recommendation.disease)
            dose_block = format_verified_dose_block(
                dose_rows,
                timing_advice=getattr(recommendation, "timing_advice", ""),
            )
            dose_block = omit_unstated_water_volume(dose_block)
            if dose_block:
                final_answer = (
                    f"{final_answer}\n\n{DOSE_TABLE_NOTICE}\n\n{dose_block}"
                )
        return final_answer

    # --- Band 2: crop is in scope, but match was too weak to trust ---
    user_prompt = (
        f"Farmer's question: \"{farmer_question}\"\n\n"
        f"Crop: {verdict.result.document.crop if verdict.result.document else 'unknown'}\n"
        f"Note: no confident disease match was found -- do not name a specific disease, "
        f"chemical, or dosage in your answer."
    )
    if classifier_context:
        user_prompt += f"\nClassifier context: {classifier_context}"
    weather_context = _format_current_weather(current_weather)
    if weather_context:
        user_prompt += f"\n{weather_context}"
    return _label_unverified(llm_client.generate(BAND2_SYSTEM_PROMPT, user_prompt))


def generate_healthy_response(
    crop: str,
    confidence: float,
    farmer_question: str,
    llm_client,
    current_weather: Optional[CurrentWeather] = None,
    raw_label: str = "",
) -> str:
    lines = [
        f"Crop: {crop}",
        "Plant status: The photo result indicates that the plant appears healthy.",
        "Treatment recommendation: No treatment needed based on this photo result.",
    ]
    weather_context = _format_current_weather(current_weather)
    if weather_context:
        lines.append(weather_context)
    user_prompt = (
        f"Farmer's question: \"{farmer_question}\"\n\nVerified information:\n"
        + "\n".join(lines)
    )
    return llm_client.generate(HEALTHY_SYSTEM_PROMPT, user_prompt)


def _format_current_weather(current_weather: Optional[CurrentWeather]) -> str:
    if current_weather is None or current_weather.temperature_c is None:
        return ""
    parts = [
        f"Current temperature at the configured farm location: {current_weather.temperature_c:.1f} degrees C"
    ]
    if current_weather.humidity_percent is not None:
        parts.append(f"humidity {current_weather.humidity_percent:.0f}%")
    if current_weather.description:
        parts.append(f"conditions: {current_weather.description}")
    return "Current weather (live provider data): " + ", ".join(parts)


def _format_verified_context(rec: Recommendation, current_weather: Optional[CurrentWeather] = None) -> str:
    lines = ["[KB VERIFIED] Local evidence", f"Crop: {rec.crop}", f"Disease: {rec.disease}"]
    if rec.selected_action:
        lines.append(f"RECOMMENDED ACTION (selected after checking weather feasibility and dosage "
                      f"verification): [{rec.selected_action.action_type}] {rec.selected_action.text}")
        if rec.selected_action.action_type == "pesticide":
            lines.append(f"Dosage verified for this action: {rec.dosage_verified}")
    other_candidates = [c for c in rec.candidate_actions if c is not rec.selected_action]
    for c in other_candidates:
        if not c.feasible:
            lines.append(f"NOT RECOMMENDED RIGHT NOW [{c.action_type}]: {c.infeasible_reason} "
                         f"(the action itself: {c.text})")
        else:
            lines.append(f"Alternative option [{c.action_type}], also available: {c.text}")
    if rec.safe_actions:
        lines.append("Ongoing preventive practice (do this regardless): " + " | ".join(rec.safe_actions))
    for feature, text in getattr(rec, "additional_context", []):
        lines.append(f"Additional verified local KB information [{feature}]: {text}")
    if rec.timing_advice:
        lines.append(f"Timing advice: {rec.timing_advice}")
    if getattr(rec, "dose_gate_notice", False):
        lines.append(DOSE_GATE_NOTICE)
    weather_context = _format_current_weather(current_weather)
    if weather_context:
        lines.append(weather_context)
    return "\n".join(lines)


def _format_web_context(web_evidence: Any) -> str:
    lines = ["[WEB VERIFIED] Claims accepted from Gemini Google Search grounding:"]
    for claim in getattr(web_evidence, "claims", []) or []:
        lines.append(
            f"- {claim.field} ({claim.crop}/{claim.disease}): {claim.claim} | "
            f"source title: {claim.source_title} | "
            f"organization: {claim.source_organization} | domain: {claim.source_domain} | "
            f"source status: {claim.source_status} | claim status: {claim.claim_status} | "
            f"URL: {claim.source_url} | "
            f"retrieval method: {claim.retrieval_method} | retrieved: {claim.retrieved_at}"
        )
    if getattr(web_evidence, "conflicts", None):
        lines.append("[WEB CONFLICT] " + web_evidence.conflict_statement())
    return "\n".join(lines)


def omit_unstated_water_volume(dose_block: str) -> str:
    """Remove an empty or explicitly unstated water-volume field from dose lines."""
    return re.sub(
        r"\s+(?:in|இல்)\s*(?:not\s+stated[^()]*)?\s*(?=\()",
        "",
        str(dose_block or ""),
        flags=re.IGNORECASE,
    )


_DOSE_TERM_RE = re.compile(r"\b(?:dose|doses|dosage|dosages)\b", re.IGNORECASE)
_INCOMPLETE_DOSE_REPORTING_RE = re.compile(
    r"\b(?:not|never|rarely|inconsisten\w*|unreliab\w*|unclear|limited|"
    r"not\s+always)\b.{0,45}\b(?:report\w*|available|document\w*|provided|"
    r"listed|mentioned|specified)\b|"
    r"\b(?:report\w*|available|document\w*|provided|listed|mentioned|specified)\b"
    r".{0,45}\b(?:inconsisten\w*|unreliab\w*|not\s+consistently|not\s+always)\b",
    re.IGNORECASE,
)
_LLM_GREETING_RE = re.compile(
    r"^\s*(?:(?:hello|hi)(?:\s+there|\s*,?\s+farmer)?|dear\s+farmer)"
    r"\s*[,!?.:;\-\u2014]*\s*",
    re.IGNORECASE,
)


def _validate_llm_answer(answer: str) -> str:
    """Remove unsupported dose-reporting claims and normalize LLM wording."""
    text = str(answer or "").strip()
    while True:
        without_greeting = _LLM_GREETING_RE.sub("", text, count=1)
        if without_greeting == text:
            break
        text = without_greeting

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    kept_sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
        and not (
            _DOSE_TERM_RE.search(sentence)
            and _INCOMPLETE_DOSE_REPORTING_RE.search(sentence)
        )
    ]
    text = " ".join(kept_sentences)
    return re.sub(
        r"\b(?:verified|approved|registered)\b",
        "listed in the records",
        text,
        flags=re.IGNORECASE,
    )


def _label_verified(answer: str, web_evidence: Any = None, recommendation: Any = None) -> str:
    clean_answer = _validate_llm_answer(
        answer.replace("[KB VERIFIED]", "").replace("KB VERIFIED", "")
    )
    allowed_text = ""
    if recommendation is not None:
        allowed_text = _format_verified_context(recommendation)
    if web_evidence is not None and getattr(web_evidence, "status", "") == "web_verified":
        allowed_text += "\n" + _format_web_context(web_evidence)
    if getattr(recommendation, "dose_gate_notice", False):
        allowed_text += "\n" + DOSE_GATE_NOTICE
    clean_answer = validate_answer(clean_answer, allowed_text)
    sections = [clean_answer]
    if web_evidence is not None and getattr(web_evidence, "status", "") == "web_verified":
        sections.append(_format_web_context(web_evidence))
        from web_evidence import format_authorized_sources
        authorized_sources = format_authorized_sources(web_evidence)
        if authorized_sources:
            sections.append(authorized_sources)
    else:
        local_lines = ["Source: Local Agricultural Knowledge Base"]
        seen_sources = set()
        for source_group in getattr(recommendation, "sources", []) or []:
            for source in str(source_group).split(";"):
                source = source.strip()
                if source and source not in seen_sources:
                    seen_sources.add(source)
                    local_lines.append(f"- {source}")
        sections.append("\n".join(local_lines))
    unavailable = ""
    if web_evidence is not None:
        unavailable = web_evidence.unavailable_statement()
    if unavailable:
        sections.append("[UNVERIFIED / UNAVAILABLE]\n" + unavailable)
    if web_evidence is not None and web_evidence.conflict_statement():
        sections.append("[UNVERIFIED / UNAVAILABLE]\n" + web_evidence.conflict_statement())
    return "\n\n".join(sections)


def _label_unverified(answer: str) -> str:
    return "[UNVERIFIED / UNAVAILABLE]\n" + answer


# ---------------------------------------------------------------------------
# Demo / self-test (uses the live Gemini API)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from rag_retrieval import HybridRetriever, get_evidence
    from recommendation_engine import build_recommendation
    from weather_provider import MockWeatherProvider

    retriever = HybridRetriever("Full_KB_Dataset.csv")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("Missing GEMINI_API_KEY. Set it before running the live Gemini demo.")
    mock_llm = GeminiClient(LLMConfig(api_key=os.environ["GEMINI_API_KEY"]))

    print("=== Band 1: verified match ===")
    v1 = get_evidence(retriever, crop="Rice", disease="Brown Spot")
    rec1 = build_recommendation(v1, weather=MockWeatherProvider(rain_expected=False), lat=0, lon=0)
    print(generate_response(v1, rec1, "My rice leaves have brown spots, what do I do?", mock_llm))

    print("\n=== Band 2: weak match (unknown disease) ===")
    v2 = get_evidence(retriever, crop="Tomato", disease="Mystery Wilt")
    rec2 = build_recommendation(v2)
    print(generate_response(v2, rec2, "My tomato plant is wilting, what disease is this?", mock_llm))

    print("\n=== Band 3: crop out of scope ===")
    v3 = get_evidence(retriever, crop="Wheat", disease="Rust")
    rec3 = build_recommendation(v3)
    print(generate_response(v3, rec3, "My wheat has rust spots", mock_llm))
