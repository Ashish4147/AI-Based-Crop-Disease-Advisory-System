"""
weather_candidate_ranking.py
-------------------------------
Stage in the pipeline: Confidence/Subclass Check
(rebuilt from scratch -- the original file was lost, see chat history)

PROBLEM THIS SOLVES
Sometimes the classifier only returns a broad category, e.g. Potato "Fungi",
which actually covers 3 different diseases (Early Blight, Late Blight, Black
Scurf) with different favourable weather. This script uses REAL recent
weather (from NASA POWER) to rank which specific disease is most likely,
producing weighted candidates like:
    [("Early Blight", 0.55), ("Late Blight", 0.30), ("Black Scurf", 0.15)]
...which is exactly the format rag_retrieval.py's get_evidence() already
expects (see test_retrieval_demo.py Case 3).

HOW THE SCORING WORKS (READ THIS -- it's a heuristic, not a scientific model)
Your KB's "favourable" text is free-form English, not clean numbers -- e.g.
"Cool, wet weather with temperatures between 8-15 degrees Celsius" has an
explicit number range, but "Warm, humid weather with prolonged leaf wetness"
does not. So this script:
  1. First looks for explicit numeric ranges in the text (e.g. "8-15 degrees
     Celsius", "89-100 percent") and scores real weather against those directly.
  2. If no explicit numbers exist, falls back to keyword bands (warm/cool/hot/
     cold for temperature, humid/dry for humidity, wet/moist for rain) --
     these bands are reasonable approximations, NOT verified thresholds. If
     you want to publish this, get an agronomist to sanity-check the bands
     in KEYWORD_BANDS below.
  3. Diseases with NO weather-related clause at all get a flat neutral score
     rather than being penalized for missing data.
Scores are normalized to sum to 1.0 across the candidates you pass in.

DEMO CROP LOCATIONS (for testing only -- NOT for production)
Based on current government production data, one representative district per
crop's top-producing state:
    Potato : Agra, Uttar Pradesh        (27.1767, 78.0081)
    Tomato : Madanapalle, Andhra Pradesh (13.5500, 78.5000)
    Rice   : Gorakhpur, Uttar Pradesh    (26.7606, 83.3732)
In the real system, ALWAYS use the actual farmer's GPS coordinates instead --
these are only here so this script has something realistic to test against.
"""

import re
from dataclasses import dataclass

DEMO_LOCATIONS = {
    "Potato": (27.1767, 78.0081),   # Agra, UP
    "Tomato": (13.5500, 78.5000),   # Madanapalle, AP
    "Rice": (26.7606, 83.3732),     # Gorakhpur, UP
}

# Keyword -> (low, high) approximate band. Documented assumption, see docstring above.
TEMP_BANDS = {
    "hot": (30, 45), "warm": (24, 34), "cool": (12, 22), "cold": (0, 12),
}
HUMIDITY_BANDS = {
    "humid": (70, 100), "high humidity": (75, 100), "dry": (0, 40),
}
RAIN_KEYWORDS = ("wet", "moist", "rain", "rainy")

WEATHER_KEYWORDS = (
    "warm", "cool", "cold", "hot", "humid", "dry", "wet", "moist", "rain",
    "temperature", "degrees", "humidity", "percent", "%"
)


@dataclass
class ClauseSignal:
    kind: str          # "temp_range", "humidity_range", "temp_keyword", "humidity_keyword", "rain_keyword"
    low: float = None
    high: float = None


def _weather_relevant_clauses(text: str) -> list[str]:
    clauses = [c.strip() for c in re.split(r"[;.]", text) if c.strip()]
    return [c for c in clauses if any(k in c.lower() for k in WEATHER_KEYWORDS)]


def _extract_signals(clause: str) -> list[ClauseSignal]:
    signals = []
    lower = clause.lower()

    temp_range = re.search(r"(\d+)\s*[-to]+\s*(\d+)\s*degrees?\s*celsius", lower)
    if temp_range:
        signals.append(ClauseSignal("temp_range", float(temp_range.group(1)), float(temp_range.group(2))))

    humidity_range = re.search(r"(\d+)\s*[-to]+\s*(\d+)\s*percent", lower)
    if humidity_range and "humid" in lower:
        signals.append(ClauseSignal("humidity_range", float(humidity_range.group(1)), float(humidity_range.group(2))))

    if not temp_range:
        for kw, (lo, hi) in TEMP_BANDS.items():
            if kw in lower:
                signals.append(ClauseSignal("temp_keyword", lo, hi))
                break  # only strongest/first match per clause

    if not humidity_range:
        for kw, (lo, hi) in HUMIDITY_BANDS.items():
            if kw in lower:
                signals.append(ClauseSignal("humidity_keyword", lo, hi))
                break

    if any(kw in lower for kw in RAIN_KEYWORDS):
        signals.append(ClauseSignal("rain_keyword"))

    return signals


def _score_range(value: float, low: float, high: float) -> float:
    """1.0 if value is inside [low, high], decaying linearly outside it (down to 0 at 10 units away)."""
    if value is None:
        return 0.5  # no reading available -- neutral, don't penalize
    if low <= value <= high:
        return 1.0
    distance = (low - value) if value < low else (value - high)
    return max(0.0, 1.0 - distance / 10.0)


def score_disease_against_weather(favourable_text: str, avg_temp: float, avg_rh: float, total_rain: float) -> float:
    """Returns a 0.0-1.0 raw match score for one disease's favourable-condition
    text against actual recent weather."""
    if not favourable_text:
        return 0.3  # nothing recorded -- low-confidence neutral, not zero

    clauses = _weather_relevant_clauses(favourable_text)
    if not clauses:
        return 0.3  # disease's favourable text has no weather info at all (e.g. soil/seed-based only)

    clause_scores = []
    for clause in clauses:
        signals = _extract_signals(clause)
        if not signals:
            continue
        for sig in signals:
            if sig.kind in ("temp_range", "temp_keyword"):
                clause_scores.append(_score_range(avg_temp, sig.low, sig.high))
            elif sig.kind in ("humidity_range", "humidity_keyword"):
                clause_scores.append(_score_range(avg_rh, sig.low, sig.high))
            elif sig.kind == "rain_keyword":
                clause_scores.append(1.0 if total_rain > 5.0 else 0.4)

    if not clause_scores:
        return 0.3
    return sum(clause_scores) / len(clause_scores)


def rank_candidates(crop: str, candidate_diseases: list, kb_documents: list, weather_df,
                     hyperbolic_embedder=None, hyperbolic_weight: float = 0.25) -> list:
    """
    crop: e.g. "Potato"
    candidate_diseases: list of disease names to rank, e.g. ["Early Blight", "Late Blight", "Black Scurf"]
    kb_documents: retriever.documents from rag_retrieval.HybridRetriever
    weather_df: DataFrame from NASAPowerClient/MockNASAPowerClient.get_recent_weather()
    hyperbolic_embedder: optional PoincareEmbedder (see hyperbolic_embeddings.py), trained on
        this KB's Crop->Disease->Feature hierarchy. When given, its hierarchical-typicality
        signal is combined with the weather signal below -- this is the "Hyperbolic RAG"
        piece of the architecture, kept as an ADDITIONAL signal, not a replacement for the
        real weather evidence (which remains the dominant, higher-weighted signal).
    hyperbolic_weight: how much of the final score comes from hierarchy vs weather
        (0.25 hyperbolic / 0.75 weather by default -- weather is real-time evidence about
        THIS specific case; hierarchy is a general structural prior, so it should not dominate).

    Returns: [(disease_name, normalized_weight), ...] sorted descending --
    directly usable as rag_retrieval.get_evidence(..., disease_candidates=result)
    """
    avg_temp = weather_df["T2M"].mean()
    avg_rh = weather_df["RH2M"].mean()
    total_rain = weather_df["PRECTOTCORR"].sum()

    hyperbolic_scores = {}
    if hyperbolic_embedder is not None:
        from hyperbolic_embeddings import rank_diseases_by_hierarchy
        hyperbolic_scores = dict(rank_diseases_by_hierarchy(hyperbolic_embedder, crop, candidate_diseases))

    raw_scores = []
    for disease in candidate_diseases:
        doc = next((d for d in kb_documents if d.crop == crop and d.disease == disease), None)
        favourable_text = doc.sections.get("favourable", "") if doc else ""
        weather_score = score_disease_against_weather(favourable_text, avg_temp, avg_rh, total_rain)

        if hyperbolic_embedder is not None:
            hyper_score = hyperbolic_scores.get(disease, 0.0)
            combined = (1 - hyperbolic_weight) * weather_score + hyperbolic_weight * hyper_score
        else:
            combined = weather_score

        raw_scores.append((disease, combined))

    total = sum(s for _, s in raw_scores) or 1.0
    ranked = sorted(((name, s / total) for name, s in raw_scores), key=lambda x: x[1], reverse=True)
    return ranked


# ---------------------------------------------------------------------------
# Demo / self-test (uses MockNASAPowerClient -- no internet needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from rag_retrieval import HybridRetriever
    from nasa_power_client import MockNASAPowerClient

    retriever = HybridRetriever("Full_KB_Dataset.csv")

    print("--- Test 1: warm & humid weather (should favour Early Blight over Late Blight) ---")
    warm_humid = MockNASAPowerClient(t2m=29.0, rh2m=85.0, prectotcorr=3.0)
    weather_df = warm_humid.get_recent_weather(*DEMO_LOCATIONS["Potato"])
    ranked = rank_candidates("Potato", ["Early Blight", "Late Blight", "Black Scurf"], retriever.documents, weather_df)
    for disease, weight in ranked:
        print(f"  {disease}: {weight:.2f}")

    print("\n--- Test 2: cool & wet weather (should favour Late Blight instead) ---")
    cool_wet = MockNASAPowerClient(t2m=11.0, rh2m=90.0, prectotcorr=12.0)
    weather_df2 = cool_wet.get_recent_weather(*DEMO_LOCATIONS["Potato"])
    ranked2 = rank_candidates("Potato", ["Early Blight", "Late Blight", "Black Scurf"], retriever.documents, weather_df2)
    for disease, weight in ranked2:
        print(f"  {disease}: {weight:.2f}")

    print("\nTo use REAL weather instead: replace MockNASAPowerClient(...) with")
    print("NASAPowerClient() -- no API key needed, but requires internet access.")
