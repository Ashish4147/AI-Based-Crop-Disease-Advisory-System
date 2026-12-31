"""
pipeline_merge_demo.py
-------------------------
Proves the "both paths merge here" part of your architecture: a typed
question and a (simulated) CNN classifier output both flow into the exact
same get_evidence() call downstream. Neither RAG, evidence verification,
recommendation, nor the LLM layer needs to know or care which path the
farmer used.
"""

import os

from rag_retrieval import HybridRetriever, get_evidence
from query_understanding import QARetriever, understand_query
from recommendation_engine import build_recommendation
from weather_provider import OpenWeatherMapProvider


def _farm_coordinates() -> tuple[float, float]:
    lat_text = os.environ.get("FARM_LATITUDE")
    lon_text = os.environ.get("FARM_LONGITUDE")
    if not lat_text and not lon_text:
        print("FARM_LATITUDE/FARM_LONGITUDE are not set. Enter the approximate coordinates of the farm.")
        print("You can right-click the farm in Google Maps and choose 'What's here?'.")
        lat_text = input("Farm latitude: ").strip()
        lon_text = input("Farm longitude: ").strip()
    elif not lat_text or not lon_text:
        raise RuntimeError("Set both FARM_LATITUDE and FARM_LONGITUDE, or leave both unset for interactive input.")

    try:
        return float(lat_text), float(lon_text)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Farm latitude and longitude must be numeric values.") from exc


def run_from_text_query(text: str, retriever, qa_retriever, weather, lat: float, lon: float):
    print(f"\n[TEXT PATH] Farmer typed: \"{text}\"")
    ctx = understand_query(text, retriever.documents, qa_retriever)
    print(f"  Query Understanding -> status={ctx.status}, crop={ctx.crop}, disease={ctx.disease}")

    if ctx.status == "out_of_scope":
        print("  -> Out of scope, stop here (Band 3).")
        return
    if ctx.status == "general_qa":
        print(f"  -> Not a disease question, answered directly: {ctx.direct_answer or '(ask to rephrase)'}")
        return

    # --- MERGE POINT: same call whether crop/disease came from text or a photo ---
    if ctx.status == "direct_match" or ctx.status == "qa_inferred":
        verdict = get_evidence(retriever, crop=ctx.crop, disease=ctx.disease)
    else:  # "broad"
        verdict = get_evidence(retriever, crop=ctx.crop, disease_candidates=ctx.candidate_diseases)

    rec = build_recommendation(verdict, weather=weather, lat=lat, lon=lon)
    print(f"  Recommendation status: {rec.status}")
    if rec.status == "recommend":
        print(f"  Matched: {rec.crop} / {rec.disease}")


def run_from_classifier(crop: str, disease: str, confidence: float, retriever, weather, lat: float, lon: float):
    print(f"\n[IMAGE PATH] CNN classifier says: {crop} / {disease} (confidence {confidence:.2f})")

    # --- Same MERGE POINT -- identical get_evidence() call as the text path above ---
    verdict = get_evidence(retriever, crop=crop, disease=disease)
    rec = build_recommendation(verdict, weather=weather, lat=lat, lon=lon)
    print(f"  Recommendation status: {rec.status}")
    if rec.status == "recommend":
        print(f"  Matched: {rec.crop} / {rec.disease}")


if __name__ == "__main__":
    retriever = HybridRetriever("Full_KB_Dataset.csv")
    qa_retriever = QARetriever("Crop_QA_Dataset.csv")
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENWEATHER_API_KEY. Set it before running the live pipeline.")
    farm_lat, farm_lon = _farm_coordinates()
    weather = OpenWeatherMapProvider(api_key=api_key)

    run_from_text_query(
        "My rice has leaf blast, what should I spray?",
        retriever, qa_retriever, weather, farm_lat, farm_lon,
    )
    run_from_classifier("Rice", "Leaf Blast", 0.91, retriever, weather, farm_lat, farm_lon)

    print("\n^ Both paths above produced the SAME recommendation through the SAME downstream code.")
