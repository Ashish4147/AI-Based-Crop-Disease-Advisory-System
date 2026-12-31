"""
test_recommendation_demo.py
------------------------------
Full pipeline test: RAG evidence retrieval -> Constrained Optimization ->
Explainable Recommendation, including weather-based spray timing.

Uses the live OpenWeatherMap forecast for the configured farm location.

HOW TO RUN
    python test_recommendation_demo.py

OPTIONAL ENVIRONMENT VARIABLES (PowerShell)
    $env:OPENWEATHER_API_KEY = "your-key"
    $env:FARM_LATITUDE = "your-field-latitude"
    $env:FARM_LONGITUDE = "your-field-longitude"

If FARM_LATITUDE/FARM_LONGITUDE are omitted, the script asks for them when it starts.
The forecast is live, so the scenarios report the actual current forecast
rather than forcing separate clear/rain mock outcomes.
"""

import os

from rag_retrieval import HybridRetriever, get_evidence
from recommendation_engine import build_recommendation, print_recommendation
from weather_provider import OpenWeatherMapProvider


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing {name}. Set it in this PowerShell session before running "
            "the live weather demo."
        )
    return value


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


if __name__ == "__main__":
    retriever = HybridRetriever("Full_KB_Dataset.csv")
    weather = OpenWeatherMapProvider(api_key=_required_env("OPENWEATHER_API_KEY"))
    farm_lat, farm_lon = _farm_coordinates()

    # --- Scenario 1: live forecast for a verified disease ---
    verdict = get_evidence(retriever, crop="Rice", disease="Brown Spot")
    rec = build_recommendation(verdict, weather=weather, lat=farm_lat, lon=farm_lon)
    print(f"SCENARIO 1: Rice Brown Spot, live forecast at ({farm_lat}, {farm_lon})")
    print_recommendation(rec)

    # --- Scenario 2: repeat the same live forecast to show timing behavior ---
    rec2 = build_recommendation(verdict, weather=weather, lat=farm_lat, lon=farm_lon)
    print("SCENARIO 2: Rice Brown Spot, same live forecast")
    print_recommendation(rec2)

    # --- Scenario 3: broad category with the same live forecast ---
    verdict3 = get_evidence(
        retriever, crop="Potato",
        disease_candidates=[("Early Blight", 0.55), ("Late Blight", 0.30), ("Black Scurf", 0.15)],
    )
    rec3 = build_recommendation(verdict3, weather=weather, lat=farm_lat, lon=farm_lon)
    print("SCENARIO 3: Potato broad 'Fungi' category, live forecast")
    print_recommendation(rec3)

    # --- Scenario 4: upstream abstain (unknown disease) should pass through untouched ---
    verdict4 = get_evidence(retriever, crop="Tomato", disease="Mystery Wilt")
    rec4 = build_recommendation(verdict4, weather=weather, lat=farm_lat, lon=farm_lon)
    print("SCENARIO 4: Tomato Mystery Wilt (should abstain)")
    print_recommendation(rec4)
