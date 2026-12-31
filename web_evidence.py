"""Controlled Gemini Google Search fallback for missing KB fields.

The local Crop+Disease document remains the authority for everything it
contains. This module is called only after deterministic KB verification and
only for fields the farmer requested that are genuinely absent or explicitly
unverified in that exact document.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse
import json
import logging
import re
from typing import Any, Optional

from llm_responder import GeminiClient


RETRIEVAL_METHOD = "gemini_google_search"
DOSAGE_UNAVAILABLE_TEXT = (
    "Verified dosage information was not found in the available authoritative sources."
)
logger = logging.getLogger(__name__)


# Explicit allowlist: generic .gov/.edu/.org domains are intentionally not
# accepted. A source must match one of these known agricultural organizations.
AUTHORIZED_SOURCES = {
    "ICAR / Indian agricultural research institutions": {
        "domains": ("icar.gov.in", "iari.res.in"),
        "organization": "ICAR / Indian agricultural research institution",
        "priority": 1,
    },
    "TNAU and recognized agricultural universities": {
        "domains": ("tnau.ac.in",),
        "organization": "Tamil Nadu Agricultural University (TNAU)",
        "priority": 2,
    },
    "IRRI and international agricultural research institutions": {
        "domains": ("irri.org", "cgiar.org", "fao.org", "cabi.org"),
        "organization": "International agricultural research institution",
        "priority": 3,
    },
    "Government agriculture departments": {
        "domains": (
            "agriwelfare.gov.in", "agricoop.gov.in", "ppqs.gov.in",
            "agri.tn.gov.in", "krishi.maharashtra.gov.in",
        ),
        "organization": "Government agriculture department",
        "priority": 4,
    },
    "USDA and equivalent government agricultural agencies": {
        "domains": ("usda.gov", "ars.usda.gov", "nifa.usda.gov", "aphis.usda.gov"),
        "organization": "USDA / government agricultural agency",
        "priority": 5,
    },
    "University agricultural extension services": {
        "domains": (
            "ucanr.edu", "extension.umn.edu", "cornell.edu", "clemson.edu",
            "tamu.edu", "psu.edu", "msu.edu", "extension.org",
        ),
        "organization": "University agricultural extension service",
        "priority": 6,
    },
    "Recognized agricultural research institutes": {
        "domains": ("apsnet.org",),
        "organization": "Recognized agricultural research institute",
        "priority": 7,
    },
}


@dataclass
class WebClaim:
    claim: str
    field: str
    crop: str
    disease: str
    source_title: str
    source_url: str
    source_organization: str
    source_domain: str = ""
    source_status: str = "AUTHORIZED"
    claim_status: str = "VERIFIED"
    retrieval_method: str = RETRIEVAL_METHOD
    verification_status: str = "WEB_VERIFIED"
    retrieved_at: str = ""
    citation: dict[str, Any] = field(default_factory=dict)
    treatment: str = ""
    dosage: str = ""
    dosage_context: dict[str, Any] = field(default_factory=dict)


@dataclass
class WebEvidence:
    status: str  # "not_needed", "web_verified", or "unavailable"
    crop: str
    disease: str
    requested_fields: list[str] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    claims: list[WebClaim] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    reason: str = ""
    retrieved_at: str = ""
    evidence_status: str = "UNVERIFIED"
    source_records: list[dict[str, Any]] = field(default_factory=list)
    rejected_claims: list[dict[str, str]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def unavailable_fields(self) -> list[str]:
        verified_fields = {
            claim.field for claim in self.claims if claim.claim_status == "VERIFIED"
        }
        return [item for item in self.missing_fields if item not in verified_fields]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["unavailable_fields"] = self.unavailable_fields
        result["status_code"] = self.status_code
        result["metrics"] = {
            "fallback_used": self.status != "not_needed",
            "sources_returned": len(self.source_records),
            "authorized_sources": sum(
                source.get("source_status") == "AUTHORIZED"
                for source in self.source_records
            ),
            "rejected_sources": sum(
                source.get("source_status") == "UNAUTHORIZED"
                for source in self.source_records
            ),
            "claims_verified": len(self.claims),
            "claims_rejected": len(self.rejected_claims),
            "queries_abstained": self.status == "unavailable",
        }
        return result

    @property
    def status_code(self) -> str:
        if self.status == "web_verified":
            return "WEB_VERIFIED"
        if self.status == "not_needed" and self.evidence_status == "KB_VERIFIED":
            return "KB_VERIFIED"
        if self.status == "unavailable":
            return "VERIFIED_INFORMATION_UNAVAILABLE"
        return "UNVERIFIED"

    def unavailable_statement(self) -> str:
        if "dosage" in self.unavailable_fields:
            return DOSAGE_UNAVAILABLE_TEXT
        if self.unavailable_fields:
            fields = ", ".join(self.unavailable_fields)
            return f"Verified information for {fields} was not found in the available sources."
        return ""

    def conflict_statement(self) -> str:
        if not self.conflicts:
            return ""
        fields = ", ".join(sorted({item.get("field", "") for item in self.conflicts}))
        return f"Conflicting web claims for {fields} were not silently merged; expert review is required."


def requested_fields(question: str) -> list[str]:
    """Extract only the information categories explicitly requested by the farmer."""
    text = (question or "").lower()
    fields: list[str] = []

    if any(term in text for term in (
        "dosage", "dose", "how much", "application rate", "rate per", "ml/", "g/",
        "grams", "litre", "liter", "acre", "hectare", "per kg", "per kilogram",
    )):
        fields.append("dosage")
    if any(term in text for term in (
        "pesticide", "fungicide", "insecticide", "chemical", "spray", "what should i apply",
    )):
        fields.append("pesticides")
    if any(term in text for term in ("symptom", "sign", "look like", "identify")):
        fields.append("symptoms")
    if any(term in text for term in (
        "prevent", "prevention", "avoid", "rotation", "resistant variety", "resistance",
    )):
        fields.append("preventive")
    if any(term in text for term in (
        "treat", "treatment", "cure", "manage", "management", "what should i do",
    )):
        fields.append("treatment")
    if any(term in text for term in (
        "waiting period", "pre-harvest", "pre harvest", "phi", "days before harvest",
        "before harvest",
    )):
        fields.append("phi_safety")
    if any(term in text for term in (
        "application schedule", "spray schedule", "how often", "spray interval",
        "application interval", "number of sprays", "maximum number of sprays",
    )):
        fields.append("application_schedule")
    if any(term in text for term in (
        "stage advice", "stage-specific", "stage specific", "growth stage", "at planting",
        "nursery stage",
    )):
        fields.append("stage_advice")
    if any(term in text for term in ("pathogen", "caused by", "cause of")):
        fields.append("cause")

    return list(dict.fromkeys(fields))


def missing_kb_fields(document, question: str) -> tuple[list[str], list[str]]:
    """Return (requested, missing) using only the exact Crop+Disease document."""
    requested = requested_fields(question)
    missing: list[str] = []
    for item in requested:
        if item == "dosage":
            dosage_statuses = (
                document.feature_dosage.get("pesticides", ""),
                document.feature_dosage.get("application_schedule", ""),
            )
            if not any(str(status).strip().lower().startswith("available") for status in dosage_statuses):
                missing.append(item)
        elif item == "treatment":
            if not (document.sections.get("physical_biological") or document.sections.get("pesticides")):
                missing.append(item)
        elif not document.sections.get(item, "").strip():
            missing.append(item)
    return requested, missing


def validate_authorized_source(url: str, title: str = "") -> dict[str, Any]:
    """Validate a grounded URL against the centralized explicit allowlist."""
    parsed = urlparse(url)
    domain = (parsed.hostname or "").lower().rstrip(".")
    for category, config in AUTHORIZED_SOURCES.items():
        for allowed_domain in config["domains"]:
            if domain == allowed_domain or domain.endswith("." + allowed_domain):
                return {
                    "authorized": True,
                    "source_status": "AUTHORIZED",
                    "source_domain": domain,
                    "source_category": category,
                    "source_organization": config["organization"],
                    "priority": config["priority"],
                    "source_title": title.strip(),
                    "source_url": _normal_url(url),
                }
    return {
        "authorized": False,
        "source_status": "UNAUTHORIZED",
        "source_domain": domain,
        "source_category": "",
        "source_organization": "",
        "priority": None,
        "source_title": title.strip(),
        "source_url": _normal_url(url),
    }


def _authority_for_source(url: str, title: str) -> tuple[bool, str]:
    """Backward-compatible small wrapper around the centralized policy."""
    result = validate_authorized_source(url, title)
    return bool(result["authorized"]), str(result["source_organization"])


def _normal_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def _grounded_sources(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect grounded URLs, their titles, and grounding chunk indices."""
    sources: dict[str, dict[str, Any]] = {}
    candidates = raw.get("candidates", []) if isinstance(raw, dict) else []
    candidate = candidates[0] if candidates else {}
    metadata = candidate.get("groundingMetadata", {}) or {}

    for index, chunk in enumerate(metadata.get("groundingChunks", []) or []):
        web = chunk.get("web", {}) if isinstance(chunk, dict) else {}
        url = _normal_url(web.get("uri", ""))
        if url:
            sources[url] = {
                "title": str(web.get("title", "")),
                "url": url,
                "grounding_chunk_indices": [index],
            }

    content = candidate.get("content", {}) or {}
    for part in content.get("parts", []) or []:
        for annotation in part.get("annotations", []) or []:
            if annotation.get("type") not in (None, "url_citation"):
                continue
            url = _normal_url(annotation.get("url", "") or annotation.get("uri", ""))
            if url:
                record = sources.setdefault(url, {
                    "title": str(annotation.get("title", "")),
                    "url": url,
                    "grounding_chunk_indices": [],
                })
                if not record.get("title"):
                    record["title"] = str(annotation.get("title", ""))

    return sources


def _text_matches_claim(text: str, claim: str) -> bool:
    normalized_text = " ".join((text or "").lower().split())
    normalized_claim = " ".join((claim or "").lower().split())
    return bool(normalized_claim) and normalized_claim in normalized_text


def _claim_has_grounding_support(raw: dict[str, Any], claim: str, source: dict[str, Any]) -> bool:
    """Require the accepted claim to be linked to its grounded source.

    Gemini supplies groundingSupports for generated segments and annotations
    for cited text. The application checks those links itself; it does not
    trust a model-provided ``authorized`` or ``supported_by_source`` flag.
    """
    candidates = raw.get("candidates", []) if isinstance(raw, dict) else []
    candidate = candidates[0] if candidates else {}
    metadata = candidate.get("groundingMetadata", {}) or {}
    source_indices = set(source.get("grounding_chunk_indices", []))

    for support in metadata.get("groundingSupports", []) or []:
        if not isinstance(support, dict):
            continue
        support_indices = set(support.get("groundingChunkIndices", []) or [])
        segment = support.get("segment", {}) or {}
        segment_text = str(segment.get("text", ""))
        if source_indices.intersection(support_indices) and _text_matches_claim(segment_text, claim):
            return True

    content = candidate.get("content", {}) or {}
    for part in content.get("parts", []) or []:
        part_text = str(part.get("text", ""))
        for annotation in part.get("annotations", []) or []:
            annotation_url = _normal_url(annotation.get("url", "") or annotation.get("uri", ""))
            if annotation_url != source.get("url"):
                continue
            start = annotation.get("start_index")
            end = annotation.get("end_index")
            cited_text = part_text
            if isinstance(start, int) and isinstance(end, int):
                cited_text = part_text[start:end]
            if _text_matches_claim(cited_text, claim):
                return True
    return False


def _grounded_queries(raw: dict[str, Any]) -> list[str]:
    candidates = raw.get("candidates", []) if isinstance(raw, dict) else []
    metadata = (candidates[0] if candidates else {}).get("groundingMetadata", {}) or {}
    return [str(item) for item in metadata.get("webSearchQueries", []) if str(item).strip()]


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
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


def _same_label(left: Any, right: Any) -> bool:
    def clean(value: Any) -> str:
        return " ".join(str(value or "").replace("_", " ").replace("-", " ").lower().split())
    return bool(clean(left)) and clean(left) == clean(right)


def validate_crop_disease_match(
    claim_crop: Any, claim_disease: Any, crop: str, disease: str
) -> bool:
    """Require exact Crop+Disease identity before accepting any web claim."""
    return _same_label(claim_crop, crop) and _same_label(claim_disease, disease)


def validate_dosage_evidence(item: dict[str, Any], crop: str, disease: str, document) -> tuple[bool, str]:
    """Apply the additional same-product/formulation/context dosage checks."""
    context = item.get("dosage_context", {})
    if not isinstance(context, dict):
        context = {}
    product = str(
        context.get("chemical_or_product") or item.get("treatment") or ""
    ).strip()
    dosage = str(item.get("dosage", "")).strip()
    application_context = str(context.get("application_context", "")).strip()
    formulation = str(context.get("formulation", "") or item.get("formulation", "")).strip()
    local_pesticides = str(document.sections.get("pesticides", "")).lower()

    if not validate_crop_disease_match(
        item.get("crop") or context.get("crop"),
        item.get("disease") or context.get("disease"),
        crop,
        disease,
    ):
        return False, "crop/disease mismatch"
    if not product or product.lower() not in local_pesticides:
        return False, "chemical/product is not established by the exact local KB pesticide record"
    if not dosage:
        return False, "source did not provide an explicit dosage"
    if not application_context:
        return False, "application context is missing"
    if formulation and formulation.lower() not in local_pesticides:
        return False, "formulation is not established by the exact local KB pesticide record"
    return True, ""


def verify_web_claim(
    item: dict[str, Any],
    source: dict[str, Any],
    raw: dict[str, Any],
    crop: str,
    disease: str,
    missing_fields: set[str],
    document,
    retrieved_at: str,
) -> tuple[Optional[WebClaim], str]:
    """Independently validate one model-proposed claim and its citation."""
    field_name = str(item.get("field") or item.get("claim_type") or "").strip().lower()
    if field_name == "pesticide":
        field_name = "pesticides"
    claim_text = str(item.get("claim", "")).strip()
    source_url = _normal_url(str(item.get("source_url", "")))
    if field_name not in missing_fields:
        return None, "field was not requested as missing"
    if not claim_text or not source_url:
        return None, "claim or source URL is missing"
    if not validate_crop_disease_match(item.get("crop"), item.get("disease"), crop, disease):
        return None, "claim Crop+Disease does not match the identified Crop+Disease"
    if _normal_url(str(source.get("url", ""))) != source_url:
        return None, "claim URL is not the grounded source URL"
    authorization = validate_authorized_source(source_url, str(source.get("title", "")))
    if not authorization["authorized"]:
        return None, "source is not in the authorized-source allowlist"
    if not _claim_has_grounding_support(raw, claim_text, source):
        return None, "claim is not linked to a Gemini grounding support or URL annotation"

    treatment = str(item.get("treatment", "")).strip()
    dosage = str(item.get("dosage", "")).strip()
    dosage_context = item.get("dosage_context", {})
    if not isinstance(dosage_context, dict):
        dosage_context = {}
    if field_name in {"pesticides", "treatment", "dosage"} and not (
        treatment or dosage_context.get("chemical_or_product")
    ):
        return None, "treatment/product is missing from the claim"
    if field_name == "dosage":
        dosage_ok, reason = validate_dosage_evidence(item, crop, disease, document)
        if not dosage_ok:
            return None, reason

    return WebClaim(
        claim=claim_text,
        field=field_name,
        crop=crop,
        disease=disease,
        source_title=str(source.get("title", "")).strip() or str(item.get("source_title", "")).strip(),
        source_url=source_url,
        source_organization=authorization["source_organization"],
        source_domain=authorization["source_domain"],
        source_status=authorization["source_status"],
        claim_status="VERIFIED",
        retrieval_method=RETRIEVAL_METHOD,
        verification_status="WEB_VERIFIED",
        retrieved_at=retrieved_at,
        citation={
            "grounding_chunk_indices": list(source.get("grounding_chunk_indices", [])),
            "grounding_support_verified": True,
        },
        treatment=treatment,
        dosage=dosage,
        dosage_context=dosage_context,
    ), ""


def format_authorized_sources(web_evidence: WebEvidence) -> str:
    """Format only the direct pages that supported accepted web claims."""
    unique: list[WebClaim] = []
    seen: set[str] = set()
    for claim in web_evidence.claims:
        if claim.source_url in seen or claim.source_status != "AUTHORIZED":
            continue
        seen.add(claim.source_url)
        unique.append(claim)
    if not unique:
        return ""
    lines = ["Authorized Sources:"]
    for index, claim in enumerate(unique, start=1):
        lines.append(f"{index}. {claim.source_organization} — {claim.source_title}")
        lines.append(f"   {claim.source_url}")
    return "\n".join(lines)


def _source_records(grounded_sources: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for source in grounded_sources.values():
        validation = validate_authorized_source(
            str(source.get("url", "")), str(source.get("title", ""))
        )
        records.append({
            "source_title": str(source.get("title", "")),
            "source_url": str(source.get("url", "")),
            "source_domain": validation["source_domain"],
            "source_organization": validation["source_organization"],
            "source_status": validation["source_status"],
            "source_category": validation["source_category"],
            "priority": validation["priority"],
            "citation": {
                "grounding_chunk_indices": list(source.get("grounding_chunk_indices", [])),
            },
        })
    return records


def _find_conflicts(claims: list[WebClaim]) -> list[dict[str, Any]]:
    conflicts = []
    by_field: dict[str, list[WebClaim]] = {}
    for claim in claims:
        by_field.setdefault(claim.field, []).append(claim)
    for field_name, field_claims in by_field.items():
        if len(field_claims) < 2:
            continue
        distinct = {" ".join(claim.claim.lower().split()) for claim in field_claims}
        if len(distinct) > 1:
            conflicts.append({
                "field": field_name,
                "claims": [claim.claim for claim in field_claims],
                "sources": [claim.source_url for claim in field_claims],
                "status": "REVIEW_REQUIRED",
            })
    return conflicts


def _fallback_prompt(crop: str, disease: str, missing: list[str], document) -> tuple[str, str]:
    requested = ", ".join(missing)
    pesticide_text = document.sections.get("pesticides", "")
    query = (
        f"{crop} {disease} {requested} authoritative agricultural source "
        "ICAR TNAU IRRI government agriculture university extension"
    )
    if "dosage" in missing:
        query += " exact product or chemical formulation application rate and context; do not infer dosage"

    system = """You are an evidence extraction component, not a diagnostician or adviser.
The application has already identified the exact crop and disease. Do not change them,
add another disease, or give general agricultural advice. Use Google Search grounding
and return JSON only. Use only an authoritative agricultural, government, research,
or university-extension source. Every returned claim must be directly supported by a
grounded source citation. If support is absent, put the field in unavailable_fields.

For dosage claims, return a claim ONLY if the grounded source explicitly supports the
    same crop, the same disease, the same chemical/product, formulation when specified,
    and the same application context. Do not calculate, convert, infer, or recommend a
    dosage. The chemical/product must be already named in the local KB pesticide text.

Required JSON shape:
{
  "claims": [
    {
      "field": "dosage|pesticides|symptoms|preventive|treatment",
      "crop": "exact identified crop",
      "disease": "exact identified disease",
      "claim": "verbatim-supported factual claim, paraphrased conservatively",
      "treatment": "exact treatment/product if relevant, otherwise empty",
      "dosage": "explicit dosage from the source if relevant, otherwise empty",
      "formulation": "exact formulation if relevant, otherwise empty",
      "source_title": "exact grounded source title",
      "source_url": "exact grounded source URL",
      "source_organization": "source organization",
      "dosage_context": {
        "crop": "exact crop",
        "disease": "exact disease",
        "chemical_or_product": "exact product or chemical, or empty",
        "application_context": "exact context, or empty",
        "formulation": "exact formulation, or empty"
      }
    }
  ],
  "unavailable_fields": ["field names with no supported claim"]
}
"""
    user = (
        f"Exact crop: {crop}\nExact disease: {disease}\n"
        f"Required missing information: {requested}\n"
        f"Local KB pesticide text (use only to check product identity): {pesticide_text or '(none)'}\n"
        f"Search query that must be used or improved without broadening scope: {query}\n"
        "Return only the JSON object."
    )
    return system, user


def _log_web_result(evidence: WebEvidence) -> WebEvidence:
    logger.info(
        "Gemini web fallback result crop=%s disease=%s status=%s queries=%s "
        "sources_returned=%s authorized_sources=%s rejected_sources=%s "
        "accepted_claims=%s rejected_claims=%s final_status=%s",
        evidence.crop,
        evidence.disease,
        evidence.status,
        evidence.search_queries,
        evidence.source_records,
        [item for item in evidence.source_records if item.get("source_status") == "AUTHORIZED"],
        [item for item in evidence.source_records if item.get("source_status") == "UNAUTHORIZED"],
        [claim.to_dict() if hasattr(claim, "to_dict") else asdict(claim) for claim in evidence.claims],
        evidence.rejected_claims,
        evidence.status_code,
    )
    return evidence


def retrieve_missing_web_evidence(llm_client, verdict, farmer_question: str) -> WebEvidence:
    """Search only for explicitly requested fields missing from a verified KB document."""
    document = verdict.result.document if verdict and verdict.result else None
    crop = document.crop if document else ""
    disease = document.disease if document else ""
    if verdict is None or verdict.status != "verified" or document is None:
        return WebEvidence(
            status="not_needed", crop=crop, disease=disease,
            reason="Web fallback requires an already verified exact Crop+Disease combination.",
        )

    requested, missing = missing_kb_fields(document, farmer_question)
    now = datetime.now(timezone.utc).isoformat()
    if not missing:
        return WebEvidence(
            status="not_needed", crop=crop, disease=disease,
            requested_fields=requested, reason="Requested information is available in the local KB.",
            retrieved_at=now, evidence_status="KB_VERIFIED",
        )

    if not isinstance(llm_client, GeminiClient):
        return _log_web_result(WebEvidence(
            status="unavailable", crop=crop, disease=disease,
            requested_fields=requested, missing_fields=missing,
            reason="Gemini Google Search fallback is not configured.", retrieved_at=now,
        ))

    system, user = _fallback_prompt(crop, disease, missing, document)
    logger.info(
        "Gemini web fallback request crop=%s disease=%s missing=%s query=%s",
        crop, disease, missing, user.split("Search query that must be used or improved without broadening scope: ", 1)[-1].split("\n", 1)[0],
    )
    try:
        raw = llm_client.generate_content(
            system,
            [{"role": "user", "parts": [{"text": user}]}],
            google_search=True,
        )
    except Exception as exc:
        return _log_web_result(WebEvidence(
            status="unavailable", crop=crop, disease=disease,
            requested_fields=requested, missing_fields=missing,
            reason=f"Gemini Google Search fallback failed: {type(exc).__name__}.",
            search_queries=[], retrieved_at=now,
        ))

    candidates = raw.get("candidates", []) if isinstance(raw, dict) else []
    parts = ((candidates[0] if candidates else {}).get("content", {}) or {}).get("parts", []) or []
    response_text = "\n".join(str(part.get("text", "")) for part in parts if part.get("text"))
    parsed = _parse_json(response_text)
    grounded_sources = _grounded_sources(raw)
    source_records = _source_records(grounded_sources)
    claims: list[WebClaim] = []
    rejected_claims: list[dict[str, str]] = []
    valid_fields = set(missing)
    raw_claims = parsed.get("claims", []) if isinstance(parsed.get("claims", []), list) else []
    for item in raw_claims:
        if not isinstance(item, dict):
            rejected_claims.append({"claim": "", "source_url": "", "reason": "claim is not an object"})
            continue
        source_url = _normal_url(str(item.get("source_url", "")))
        source = grounded_sources.get(source_url)
        if source is None:
            source = next(
                (value for key, value in grounded_sources.items()
                 if _normal_url(key) == source_url),
                None,
            )
        if source is None:
            rejected_claims.append({
                "claim": str(item.get("claim", "")),
                "source_url": source_url,
                "reason": "source URL was not present in Gemini grounding metadata",
            })
            continue
        claim, reason = verify_web_claim(
            item, source, raw, crop, disease, valid_fields, document, now
        )
        if claim is None:
            rejected_claims.append({
                "claim": str(item.get("claim", "")),
                "source_url": source_url,
                "reason": reason,
            })
            continue
        claims.append(claim)

    conflicts = _find_conflicts(claims)
    dosage_conflict_fields = {item["field"] for item in conflicts if item["field"] == "dosage"}
    if dosage_conflict_fields:
        for claim in claims:
            if claim.field in dosage_conflict_fields:
                rejected_claims.append({
                    "claim": claim.claim,
                    "source_url": claim.source_url,
                    "reason": "conflicting dosage claims were not merged",
                })
        claims = [claim for claim in claims if claim.field not in dosage_conflict_fields]

    if not claims:
        return _log_web_result(WebEvidence(
            status="unavailable", crop=crop, disease=disease,
            requested_fields=requested, missing_fields=missing,
            search_queries=_grounded_queries(raw),
            reason="No claim passed source authorization, Crop+Disease, grounding-support, and dosage checks.",
            retrieved_at=now, source_records=source_records,
            rejected_claims=rejected_claims, conflicts=conflicts,
        ))

    return _log_web_result(WebEvidence(
        status="web_verified", crop=crop, disease=disease,
        requested_fields=requested, missing_fields=missing, claims=claims,
        search_queries=_grounded_queries(raw),
        reason="Claims accepted only after independent source, Crop+Disease, grounding-support, and dosage checks.",
        retrieved_at=now, evidence_status="WEB_VERIFIED",
        source_records=source_records, rejected_claims=rejected_claims,
        conflicts=conflicts,
    ))
