"""Offline regression checks for symptom-only crop questions in English and Tamil."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from query_understanding import QARetriever, ambiguous_symptom_crop, understand_query
from rag_retrieval import HybridRetriever
from tamil_glossary import CROP_NAMES_TA
import web_app


def main() -> None:
    kb = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
    qa = QARetriever(str(ROOT / "Crop_QA_Dataset.csv"))

    questions = (
        ("What should be done if the tomato leaf turns yellow", "Tomato"),
        ("My potato leaves are turning yellow", "Potato"),
        ("Rice leaves have brown spots", "Rice"),
        ("தக்காளி இலை மஞ்சளாக மாறினால் என்ன செய்ய வேண்டும்?", "Tomato"),
        ("உருளைக்கிழங்கு இலைகள் மஞ்சளாகின்றன", "Potato"),
        ("நெல் இலைகளில் பழுப்பு புள்ளிகள் உள்ளன", "Rice"),
    )
    for question, expected_crop in questions:
        result = understand_query(question, kb.documents, qa)
        if result.status != "broad" or result.crop != expected_crop:
            raise AssertionError(
                f"Expected a safe broad response for {question!r}; "
                f"got {result.status}/{result.crop}"
            )
        if not result.candidate_diseases:
            raise AssertionError(f"No possible diseases listed for {question!r}")

        detected_crop = ambiguous_symptom_crop(question, kb.documents)
        if detected_crop != expected_crop:
            raise AssertionError(
                f"Early symptom routing failed for {question!r}: {detected_crop!r}"
            )
        english = web_app._ambiguous_symptom_response(expected_crop, "en")
        tamil = web_app._ambiguous_symptom_response(expected_crop, "ta")
        if "Several diseases or other problems" not in english["answer"]:
            raise AssertionError("English response does not explain multiple possible causes.")
        if CROP_NAMES_TA[expected_crop] not in tamil["answer"]:
            raise AssertionError("Tamil response did not localize the crop.")
        if tamil["status"] != "uncertain" or tamil["disease"] is not None:
            raise AssertionError("Ambiguous symptom response incorrectly identified a disease.")

    for question, expected_crop in (
        ("What should be done if the tomato leaf turns yellow", "Tomato"),
        ("தக்காளி இலை மஞ்சளாக மாறினால் என்ன செய்ய வேண்டும்?", "Tomato"),
    ):
        response = asyncio.run(
            web_app.chat(
                message=question,
                history="[]",
                image=None,
                crop="",
            )
        )
        if response["crop"] != expected_crop or response["status"] != "uncertain":
            raise AssertionError(f"Chat endpoint did not use the static symptom path for {question!r}")
        if not response["answer"]:
            raise AssertionError("Chat endpoint returned an empty symptom response.")

    exact_disease_question = "What should I do about tomato early blight?"
    exact_result = understand_query(exact_disease_question, kb.documents, qa)
    if exact_result.status != "direct_match" or exact_result.disease != "Early Blight":
        raise AssertionError("An explicitly named disease was incorrectly sent to the broad response.")
    if ambiguous_symptom_crop(exact_disease_question, kb.documents) is not None:
        raise AssertionError("Explicit disease query was incorrectly classified as symptom-only.")

    print("Ambiguous symptom questions route safely for Potato, Tomato, and Rice in English/Tamil: PASS")
    print("Explicit disease names retain their direct-match route: PASS")


if __name__ == "__main__":
    main()
