"""Remove unverified numeric dose and PHI text from KB evidence."""

from __future__ import annotations

import re


DOSE_GATE_NOTICE = (
    "Dose and spray interval: as per the product label. Please confirm with your "
    "local agriculture officer or KVK."
)
PHI_LABEL_NOTICE = "Check the product label for the waiting period before harvest."

_GATED_FEATURES = frozenset({
    "pesticides",
    "physical_biological",
    "stage_advice",
    "application_schedule",
    "preventive",
    "phi_safety",
})
_PRODUCT_FEATURES = frozenset({"pesticides", "physical_biological"})
_FORMULATION_CODES = r"(?:sc|wp|wg|sl|ec|od|df|fs|sp|w/w|ew|dc)"
_NUMBER_PART = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUMBER = rf"{_NUMBER_PART}(?:(?:\s*[-–]\s*|\s+to\s+){_NUMBER_PART})?"
_PERCENT_RE = re.compile(rf"(?<![A-Za-z]){_NUMBER}\s*(?:%|percent\b)", re.IGNORECASE)
_GRAMS_PER_LITRE_RE = re.compile(rf"(?<![A-Za-z]){_NUMBER}\s*g\s*/\s*l\b", re.IGNORECASE)
_DOSE_RE = re.compile(
    rf"(?<![A-Za-z]){_NUMBER}\s*(?:[-–]\s*)?"
    r"(?:fl\s+oz|ml|g(?:m|ram(?:s)?)?|kg|lit(?:re|er)?s?|l|"
    r"/(?:ha|acre|ac)|per\s+(?:litre|liter|acre|ha|kg)|"
    r"days?(?:\s+before\s+harvest)?|quarts?|gallons?|pints?|"
    r"ounces?|oz|lbs?|feet|ft|ppm)\b"
    r"(?:\s+per\s+1,000\s+ft\b)?",
    re.IGNORECASE,
)
_RATE_PAREN_RE = re.compile(
    r"\s*\((?P<label>dosage|usage|application\s+rate|rate)\s*:?\s*"
    r"(?P<body>[^()]*)\)",
    re.IGNORECASE,
)
_ACTION_MARKER_RE = re.compile(
    r"\b(?:applied|apply|sprayed|spray|used|use)\b", re.IGNORECASE
)
_LEADING_ACTION_RE = re.compile(r"^\s*(?:spray|apply|use)\s+", re.IGNORECASE)


def _is_formulation_match(text: str, match: re.Match[str]) -> bool:
    """Do not classify concentrations such as ``250g/l SC`` as a dose."""
    tail = text[match.end():]
    return bool(
        re.match(rf"\s*/\s*l\s+{_FORMULATION_CODES}\b", tail, re.IGNORECASE)
        or re.match(r"\s*/\s*l\s*\+", tail, re.IGNORECASE)
    )


def _dose_matches(text: str) -> list[re.Match[str]]:
    return [
        match for match in _DOSE_RE.finditer(text)
        if not _is_formulation_match(text, match)
    ]


def contains_dose_like(text: str) -> bool:
    return bool(_dose_matches(str(text or "")))


def _remove_rate_parentheses(line: str) -> str:
    def replace(match: re.Match[str]) -> str:
        body = match.group("body")
        # Keep the intentional non-numeric wording from the cleaned Target Spot row.
        if re.search(r"\bas\s+given\s+by\s+product(?:\s+label)?\b", body, re.IGNORECASE):
            return match.group(0)
        return ""

    return _RATE_PAREN_RE.sub(replace, line)


def _strip_dose_fragments(line: str) -> str:
    cleaned = _remove_rate_parentheses(line)
    for match in reversed(_dose_matches(cleaned)):
        cleaned = cleaned[:match.start()] + cleaned[match.end():]
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip(" \t-;,:")


def _strip_concentration_fragments(line: str) -> str:
    cleaned = _PERCENT_RE.sub("", line)
    cleaned = _GRAMS_PER_LITRE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    return cleaned.strip(" \t-;,:")


def _product_name_from_action(line: str) -> str:
    """Keep the product/action name when a gated product line contains a rate."""
    cleaned = _remove_rate_parentheses(line).strip()
    matches = _dose_matches(cleaned)
    if not matches:
        return cleaned

    first = matches[0]
    prefix = cleaned[:first.start()].strip(" \t-;,:")
    marker = _ACTION_MARKER_RE.search(prefix)
    if marker:
        prefix = prefix[:marker.start()].strip(" \t-;,:")
    prefix = _LEADING_ACTION_RE.sub("", prefix).strip(" \t-;,:")

    # Prefer the named agent/product in prose such as "agent X applied at 10 g/L".
    named = re.search(
        r"(?:agent|product|using)\s+([A-Za-z][A-Za-z0-9 .&+()\-/]*)\s+"
        r"(?:is\s+)?(?:applied|sprayed|used)\b",
        cleaned,
        re.IGNORECASE,
    )
    if named:
        prefix = named.group(1).strip(" \t-;,:")

    return prefix


def sanitize(feature: str, text: str, dosage_verified: str) -> str:
    """Sanitize one KB section before it becomes application evidence.

    Rows whose status starts with ``Available`` are returned byte-for-byte
    unchanged. Other rows lose numeric dose/interval text. PHI and application
    schedule rows use a fixed label-safety line because their whole row is
    dosage/safety evidence.
    """
    original = str(text or "")
    if str(dosage_verified or "").strip().lower().startswith("available"):
        return original

    normalized_feature = str(feature or "").strip().lower()
    if normalized_feature == "phi_safety" or normalized_feature == "application_schedule":
        return PHI_LABEL_NOTICE
    if not original or normalized_feature not in _GATED_FEATURES:
        return original

    output: list[str] = []
    for line in original.splitlines():
        if normalized_feature in _PRODUCT_FEATURES:
            cleaned = _product_name_from_action(line)
        elif contains_dose_like(line):
            cleaned = _strip_dose_fragments(line)
        else:
            cleaned = line
        if normalized_feature in _GATED_FEATURES:
            cleaned = _strip_concentration_fragments(cleaned)
        if cleaned.strip():
            output.append(cleaned)
    return "\n".join(output)


def _allowed_match(match: re.Match[str], allowed_text: str) -> bool:
    return match.group(0).casefold() in str(allowed_text or "").casefold()


def validate_answer(answer_text: str, allowed_text: str) -> str:
    """Drop unauthorized dose sentences from generated verified answers.

    A caller marks a gated response by including ``DOSE_GATE_NOTICE`` in the
    allowed evidence. Formulation percentages are intentionally outside the
    dose pattern and therefore remain untouched.
    """
    answer = str(answer_text or "")
    allowed = str(allowed_text or "")
    gated = DOSE_GATE_NOTICE.casefold() in allowed.casefold()
    pieces = re.split(r"(?<=[.!?])\s+|\n+", answer)
    kept: list[str] = []
    for piece in pieces:
        if not piece.strip():
            continue
        matches = _dose_matches(piece)
        if matches and any(not _allowed_match(match, allowed) for match in matches):
            continue
        kept.append(piece.strip())

    cleaned = "\n".join(kept).strip()
    if gated and DOSE_GATE_NOTICE.casefold() not in cleaned.casefold():
        cleaned = f"{cleaned}\n\n{DOSE_GATE_NOTICE}".strip()
    return cleaned
