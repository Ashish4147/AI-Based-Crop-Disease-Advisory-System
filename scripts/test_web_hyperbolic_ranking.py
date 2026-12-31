"""Offline fixed-list checks for the web candidate-ordering integration."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import web_app
from nasa_power_client import MockNASAPowerClient
from safety_policy import UNCONFIRMED_GENERIC_SAFE_STEPS, build_unconfirmed_response


GROUP = ["Septoria", "Early Blight", "Target Spot", "Verticillium Wilt"]
OTHER = ["Early Blight", "Late Blight", "Mosaic Virus"]


def names(ranked):
    return [name for name, _ in ranked]


def print_orders(label, candidates, weather_client=None):
    old_order = list(candidates)
    print(f"{label}")
    print(f"  old fixed order: {old_order}")
    original_flag = web_app.HYPERBOLIC_TIEBREAK_ENABLED
    original_embedder = web_app.hyperbolic_embedder
    original_rank = web_app.rank_candidates
    original_latitude = web_app.farm_latitude
    original_longitude = web_app.farm_longitude
    try:
        web_app.farm_latitude = None
        web_app.farm_longitude = None
        web_app.HYPERBOLIC_TIEBREAK_ENABLED = False
        web_app.hyperbolic_embedder = None
        disabled = web_app._rank_broad_candidates("Tomato", candidates)
        if names(disabled) != old_order:
            raise AssertionError(f"Disabled path changed fixed candidate order: {names(disabled)}")
        print(f"  flag False, no hyperbolic startup/ranking: {names(disabled)}")

        calls = {}

        def fake_rank(crop, candidate_diseases, kb_documents, weather_df, hyperbolic_embedder=None, hyperbolic_weight=0.25):
            calls["embedder"] = hyperbolic_embedder
            calls["crop"] = crop
            return [
                (disease, 1.0 / len(candidate_diseases))
                for disease in reversed(candidate_diseases)
            ]

        web_app.HYPERBOLIC_TIEBREAK_ENABLED = True
        web_app.hyperbolic_embedder = object()
        web_app.rank_candidates = fake_rank
        enabled = web_app._rank_broad_candidates("Tomato", candidates)
        if names(enabled) != list(reversed(old_order)):
            raise AssertionError(f"Enabled path did not use hyperbolic ranking hook: {names(enabled)}")
        if calls.get("embedder") is not web_app.hyperbolic_embedder:
            raise AssertionError("Enabled path did not pass the configured hyperbolic embedder")
        print(f"  flag True, hyperbolic hook: {names(enabled)}")
    finally:
        web_app.rank_candidates = original_rank
        web_app.HYPERBOLIC_TIEBREAK_ENABLED = original_flag
        web_app.hyperbolic_embedder = original_embedder
        web_app.farm_latitude = original_latitude
        web_app.farm_longitude = original_longitude


def test_probability_only_order_when_disabled():
    original_flag = web_app.HYPERBOLIC_TIEBREAK_ENABLED
    original_embedder = web_app.hyperbolic_embedder
    try:
        web_app.HYPERBOLIC_TIEBREAK_ENABLED = False
        web_app.hyperbolic_embedder = None
        assessment = {
            "status": "needs_confirmation",
            "crop": "Tomato",
            "confidence": 0.5,
            "candidates": GROUP,
            "candidate_probabilities": {
                "Septoria": 0.5000,
                "Early Blight": 0.5005,
                "Target Spot": 0.1000,
                "Verticillium Wilt": 0.0500,
            },
            "identification_source": "cnn",
            "observations": [],
        }
        response = web_app._recommend_from_assessment(assessment, "", "[]", image_attached=True)
        ordered = [item["disease"] for item in response["candidate_diseases"]]
        expected = ["Early Blight", "Septoria", "Target Spot", "Verticillium Wilt"]
        if ordered != expected:
            raise AssertionError(f"Disabled path did not use calibrated probability order: {ordered}")
        print(f"  flag False calibrated-probability order: {ordered}")
    finally:
        web_app.HYPERBOLIC_TIEBREAK_ENABLED = original_flag
        web_app.hyperbolic_embedder = original_embedder


def main():
    if web_app.HYPERBOLIC_TIEBREAK_ENABLED:
        raise AssertionError("The web app default hyperbolic tie-breaker flag must be False")
    if web_app.hyperbolic_embedder is not None:
        raise AssertionError("Hyperbolic embedder was loaded while the flag was False")
    print("Startup check: HYPERBOLIC_TIEBREAK_ENABLED=False and no embedder loaded.")
    print_orders("Set 1", GROUP, MockNASAPowerClient(t2m=22.0, rh2m=92.0, prectotcorr=12.0))
    print_orders("Set 2", OTHER, MockNASAPowerClient(t2m=30.0, rh2m=55.0, prectotcorr=1.0))
    test_probability_only_order_when_disabled()

    assessment = {
        "status": "needs_confirmation",
        "crop": "Tomato",
        "confidence": 0.99,
        "candidates": GROUP,
        "identification_source": "cnn",
        "observations": [],
    }
    response = web_app._recommend_from_assessment(assessment, "", "[]", image_attached=True)
    forbidden = re.compile(
        r"\b(?:pesticide|fungicide|product)\b|dosage\s*:|\b(?:kg|g|ml)/|\bPHI\b",
        re.IGNORECASE,
    )
    assert response["status"] == "needs_confirmation"
    assert response["selected_action"] is None
    answer_without_fixed_safe_steps = response["answer"].replace(
        UNCONFIRMED_GENERIC_SAFE_STEPS,
        "",
    )
    assert not forbidden.search(answer_without_fixed_safe_steps), response["answer"]
    print("Unconfirmed static response: no dose/product text; recommendation withheld.")

    endpoint_source = inspect.getsource(web_app.confirm_disease)
    assert "_recommend_confirmed_disease" in endpoint_source
    assert "canonical_disease" in endpoint_source
    print("/api/confirm source check: only canonical user-selected diseases enter the direct advice path.")


if __name__ == "__main__":
    main()
