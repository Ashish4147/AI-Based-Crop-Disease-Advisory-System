"""
recommendation_engine.py
--------------------------
Pipeline stages: Candidate Actions -> Constrained Optimization -> Explainable Recommendation

INPUT : an EvidenceVerdict from rag_retrieval.py (already verified, not abstained)
        + optionally a weather forecast (rain risk) for timing advice.
OUTPUT: a Recommendation object that's ready to show a farmer, with the reasoning
        spelled out (this is the "Explainable" part).

WHAT "CONSTRAINED OPTIMIZATION" MEANS HERE (read this before changing the logic)
This is a small, honest, discrete optimization -- not a fabricated claim, but
also not pretending to be bigger than it is:
  CANDIDATES: up to 2 real actions from the KB for this disease --
    the physical/biological action and the pesticide action (when both exist).
  CONSTRAINT (can eliminate a candidate): the pesticide action is only FEASIBLE
    if rain isn't expected soon (spraying before rain wastes it). If rain is
    coming, the pesticide candidate is marked infeasible and removed from
    consideration -- the optimizer is FORCED onto the physical/biological
    candidate, if one exists.
  OBJECTIVE (ranks the remaining feasible candidates): higher score for
    verified-per-category dosage information (using feature_dosage on the KB
    document, which is accurate per action type -- NOT the old aggregated
    dosage_notes list, which mixed categories together imprecisely), and a
    small safety bonus for non-chemical actions when scores are close.
  SELECTION: pick the highest-scoring FEASIBLE candidate as the "selected
    action" -- but ALL candidates are still shown to the farmer for
    transparency (Explainable Recommendation), just with the choice and
    reasoning made explicit.

DESIGN DECISION ON CHEMICAL-LEVEL PRECISION (unchanged from before)
Full_KB_Dataset.csv records Dosage_Verified at the (disease, feature-category)
level -- e.g. one verification status for the whole "pesticides" text block,
which is often a list of chemicals (e.g. "Carbendazim, Thiram, Captan,
Propiconazole, or Azoxystrobin"). That means we still CANNOT honestly claim
"Chemical X is verified but Chemical Y isn't" within that list -- the data
doesn't support that level of detail, so the pesticide action is scored and
selected as ONE candidate (not split into per-chemical sub-candidates).
"""

from dataclasses import dataclass, field
from typing import Optional

from dose_gate import sanitize
from rag_retrieval import EvidenceVerdict
from weather_provider import WeatherProvider, RainRisk

SAFETY_BONUS_NON_CHEMICAL = 0.15  # small tie-break preference for lower-risk actions
DOSAGE_VERIFIED_BONUS = 0.5
DOSAGE_LOW_CONFIDENCE_PENALTY = -0.3
ADDITIONAL_CONTEXT_FEATURES = ("cause", "application_schedule", "stage_advice", "phi_safety")


@dataclass
class CandidateAction:
    action_type: str          # "physical_biological" or "pesticide"
    text: str
    feasible: bool = True
    infeasible_reason: str = ""
    score: float = 0.0
    score_breakdown: list = field(default_factory=list)
    dosage_status: str = ""    # raw Dosage_Verified value for THIS action specifically


@dataclass
class Recommendation:
    status: str                       # "recommend" or "abstain"
    crop: str = ""
    disease: str = ""
    safe_actions: list = field(default_factory=list)     # always-do-now, no constraints needed (preventive text)
    pesticide_option: Optional[str] = None                 # verbatim KB text, or None (kept for backward compatibility)
    dosage_verified: bool = False
    rain_risk: Optional[RainRisk] = None
    timing_advice: str = ""
    candidate_actions: list = field(default_factory=list)   # list[CandidateAction] -- ALL candidates considered
    selected_action: Optional[CandidateAction] = None         # the one the optimizer picked
    explanation: list = field(default_factory=list)        # ordered list of plain-English reasons
    sources: list = field(default_factory=list)
    additional_context: list = field(default_factory=list)  # new verified KB feature sections
    dose_gate_notice: bool = False


def _score_candidate(action_type: str, dosage_status: str) -> tuple:
    score = 1.0
    breakdown = [f"base score 1.0 for having a real KB entry"]

    status_l = (dosage_status or "").strip().lower()
    if status_l.startswith("available"):
        score += DOSAGE_VERIFIED_BONUS
        breakdown.append(f"+{DOSAGE_VERIFIED_BONUS} dosage verified for this specific action")
    elif "low confidence" in status_l:
        score += DOSAGE_LOW_CONFIDENCE_PENALTY
        breakdown.append(f"{DOSAGE_LOW_CONFIDENCE_PENALTY} dosage flagged low-confidence")

    if action_type == "physical_biological":
        score += SAFETY_BONUS_NON_CHEMICAL
        breakdown.append(f"+{SAFETY_BONUS_NON_CHEMICAL} non-chemical safety tie-break bonus")

    return score, breakdown


def optimize_candidate_actions(doc, rain_risk: Optional[RainRisk]) -> tuple:
    """Builds the candidate set, applies the weather feasibility constraint,
    scores each feasible candidate, and selects the best one.
    Returns (candidates: list[CandidateAction], selected: Optional[CandidateAction])."""
    candidates = []

    if "physical_biological" in doc.sections:
        dosage_status = doc.feature_dosage.get("physical_biological", "")
        score, breakdown = _score_candidate("physical_biological", dosage_status)
        candidates.append(CandidateAction(
            action_type="physical_biological",
            text=sanitize("physical_biological", doc.sections["physical_biological"], dosage_status),
            feasible=True,  # never weather-blocked -- cultural/biological actions don't wash off
            score=score, score_breakdown=breakdown, dosage_status=dosage_status,
        ))

    if "pesticides" in doc.sections:
        dosage_status = doc.feature_dosage.get("pesticides", "")
        score, breakdown = _score_candidate("pesticide", dosage_status)
        feasible = True
        infeasible_reason = ""
        if rain_risk is not None and rain_risk.rain_expected:
            feasible = False
            infeasible_reason = (
                f"CONSTRAINT VIOLATED: rain expected within {rain_risk.hours_checked}h "
                f"({rain_risk.detail}) -- spraying now would wash off before it works."
            )
        candidates.append(CandidateAction(
            action_type="pesticide",
            text=sanitize("pesticides", doc.sections["pesticides"], dosage_status),
            feasible=feasible, infeasible_reason=infeasible_reason,
            score=score, score_breakdown=breakdown, dosage_status=dosage_status,
        ))

    feasible_candidates = [c for c in candidates if c.feasible]
    selected = max(feasible_candidates, key=lambda c: c.score) if feasible_candidates else None
    return candidates, selected


def build_recommendation(
    verdict: EvidenceVerdict,
    weather: Optional[WeatherProvider] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    rain_hours: int = 24,
    rain_threshold: float = 0.5,
) -> Recommendation:
    """Turns a verified (or abstained) EvidenceVerdict into a final, explainable
    recommendation. Pass a WeatherProvider + lat/lon to get spray-timing advice
    AND to let the weather constraint affect which candidate action is selected;
    omit them to skip weather checking entirely (e.g. if you don't have
    coordinates for this farmer yet -- the pesticide candidate is then always
    treated as feasible, since we can't check the constraint without weather data)."""

    # --- Case 1: upstream evidence stage already abstained. Don't override it. ---
    if verdict.status == "abstain":
        return Recommendation(
            status="abstain",
            explanation=[f"No recommendation made: {verdict.reason}"],
        )

    doc = verdict.result.document
    explanation = [f"Matched knowledge base entry for {doc.crop} / {doc.disease} "
                    f"({verdict.reason})"]

    # --- Weather check FIRST -- needed before optimization, since it's a constraint input ---
    rain_risk = None
    if weather is not None and lat is not None and lon is not None:
        try:
            rain_risk = weather.get_rain_risk(lat, lon, hours=rain_hours, threshold=rain_threshold)
            explanation.append(f"Weather check ({rain_risk.source}): {rain_risk.detail}")
        except RuntimeError as e:
            explanation.append(f"Weather check failed, proceeding without the weather constraint: {e}")

    # --- Constrained optimization over candidate actions ---
    candidates, selected = optimize_candidate_actions(doc, rain_risk)

    explanation.append(f"Candidate actions considered: {len(candidates)} "
                        f"({', '.join(c.action_type for c in candidates)})")
    for c in candidates:
        if not c.feasible:
            explanation.append(f"  - REJECTED '{c.action_type}': {c.infeasible_reason}")
    if selected:
        explanation.append(
            f"SELECTED '{selected.action_type}' (score {selected.score:.2f}: "
            f"{'; '.join(selected.score_breakdown)}) as the best feasible action."
        )
    else:
        explanation.append("No feasible candidate action found (e.g. only a pesticide option exists, "
                            "and rain makes it infeasible right now).")

    # --- Preventive text: still always shown, it's ongoing good practice, not a competing action ---
    safe_actions = []
    if "preventive" in doc.sections:
        safe_actions.append(sanitize(
            "preventive",
            doc.sections["preventive"],
            doc.feature_dosage.get("preventive", ""),
        ))

    additional_context = [
        (
            feature,
            sanitize(feature, doc.sections[feature], doc.feature_dosage.get(feature, "")),
        )
        for feature in ADDITIONAL_CONTEXT_FEATURES
        if doc.sections.get(feature)
    ]

    pesticide_candidate = next((c for c in candidates if c.action_type == "pesticide"), None)
    pesticide_text = pesticide_candidate.text if pesticide_candidate else None
    dosage_verified = bool(pesticide_candidate and pesticide_candidate.dosage_status.strip().lower().startswith("available"))
    dose_gate_notice = any(
        doc.sections.get(feature)
        and not doc.feature_dosage.get(feature, "").strip().lower().startswith("available")
        for feature in ("pesticides", "application_schedule")
    )

    timing_advice = ""
    if pesticide_candidate is not None:
        if not pesticide_candidate.feasible:
            timing_advice = ("DELAY spraying -- " + pesticide_candidate.infeasible_reason +
                              " Do the physical/biological action now instead if one is available.")
        elif rain_risk is not None:
            timing_advice = f"OK to spray now -- no significant rain expected in the next {rain_risk.hours_checked}h."
        explanation.append(timing_advice) if timing_advice else None

    return Recommendation(
        status="recommend",
        crop=doc.crop,
        disease=doc.disease,
        safe_actions=safe_actions,
        pesticide_option=pesticide_text,
        dosage_verified=dosage_verified,
        rain_risk=rain_risk,
        timing_advice=timing_advice,
        candidate_actions=candidates,
        selected_action=selected,
        explanation=explanation,
        sources=doc.sources,
        additional_context=additional_context,
        dose_gate_notice=dose_gate_notice,
    )


def print_recommendation(rec: Recommendation):
    print("=" * 70)
    if rec.status == "abstain":
        print("NO RECOMMENDATION (abstained)")
        for line in rec.explanation:
            print(f"  - {line}")
        print()
        return

    print(f"RECOMMENDATION for {rec.crop} / {rec.disease}")
    print("-" * 70)
    print("Why (explanation trail, including the optimization decision):")
    for line in rec.explanation:
        print(f"  - {line}")
    print()
    if rec.candidate_actions:
        print("Candidate actions considered:")
        for c in rec.candidate_actions:
            marker = "★ SELECTED" if rec.selected_action is c else ("✗ infeasible" if not c.feasible else "  considered")
            print(f"  [{marker}] {c.action_type} (score {c.score:.2f}): {c.text[:150]}")
        print()
    if rec.safe_actions:
        print("Ongoing preventive practices (always applicable):")
        for a in rec.safe_actions:
            print(f"  * {a}")
        print()
    if rec.timing_advice:
        print(f"Timing advice: {rec.timing_advice}")
        print()
    print(f"Sources: {'; '.join(rec.sources) if rec.sources else 'none recorded'}")
    print()
