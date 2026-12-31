import csv
import json
import logging
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GLOSSARY_PATH = ROOT / "tamil_glossary.json"
DATASET_PATH = ROOT / "Full_KB_Dataset.csv"


def _load_glossary_terms() -> list[dict[str, str]]:
    try:
        with GLOSSARY_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle) or {}
    except FileNotFoundError:
        return []
    except (TypeError, ValueError, OSError):
        logging.warning("[translation] glossary file is unreadable or invalid; using empty glossary.")
        return []

    terms = payload.get("terms", [])
    if not isinstance(terms, list):
        return []
    normalized = []
    for entry in terms:
        if not isinstance(entry, dict):
            continue
        tamil = str(entry.get("tamil", "")).strip()
        english = str(entry.get("english", "")).strip()
        if tamil and english:
            normalized.append({"tamil": tamil, "english": english})
    return normalized


def _validate_glossary_terms(terms: list[dict[str, str]]) -> None:
    disease_names = set()
    try:
        with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                disease = str(row.get("Disease", "") or "").strip()
                if disease:
                    disease_names.add(disease.lower())
    except FileNotFoundError:
        return
    except Exception:
        logging.warning("[translation] could not read Full_KB_Dataset.csv; glossary validation skipped.")
        return

    for item in terms:
        english = str(item.get("english", "")).strip()
        if english and english.lower() not in disease_names:
            logging.warning(
                "[translation] glossary english term %r does not match any Disease column value in Full_KB_Dataset.csv",
                english,
            )


GLOSSARY_TERMS = _load_glossary_terms()
_validate_glossary_terms(GLOSSARY_TERMS)


def detect_language(text: str) -> str:
    if not text:
        return "en"
    return "ta" if any("\u0B80" <= ch <= "\u0BFF" for ch in text) else "en"


def _apply_glossary(text: str) -> str:
    if not text:
        return text
    result = text
    for item in GLOSSARY_TERMS:
        tamil = item.get("tamil", "")
        english = item.get("english", "")
        if not tamil or not english:
            continue
        result = result.replace(tamil, english)
    return result


def translate_to_english(text: str, llm_client) -> str:
    if detect_language(text) != "ta":
        return text

    english_text = _apply_glossary(text)
    system_prompt = "Translate the farmer's question to English. Output ONLY the translation, no commentary."
    user_prompt = f"Farmer's question:\n{english_text}"
    try:
        translated = llm_client.generate(system_prompt, user_prompt)
        if translated is None:
            return text
        candidate = str(translated).strip()
        return candidate if candidate else text
    except Exception:
        return text


def verify_translation_safety(tamil_text: str, english_context: str) -> bool:
    if not tamil_text or not english_context:
        return False

    context = english_context.lower()
    tokens: list[str] = []

    for token in re.findall(r"\S*\d\S*", tamil_text):
        if token:
            tokens.append(token.lower())

    for match in re.finditer(r"[A-Za-z]+", tamil_text):
        word = match.group(0)
        if len(word) >= 3:
            tokens.append(word.lower())

    unique_tokens = []
    seen = set()
    for token in tokens:
        if token and token not in seen:
            unique_tokens.append(token)
            seen.add(token)

    return all(token in context for token in unique_tokens)


def translate_answer_to_tamil(english_answer: str, verified_context: str, llm_client) -> tuple[str, bool]:
    if not english_answer or not english_answer.strip():
        return english_answer, False

    system_prompt = (
        "Translate the following English answer to Tamil. Keep ALL digits as Western digits (0-9). "
        "Copy every chemical name, product name, unit and number EXACTLY as written in English, "
        "unchanged and in Latin script. Add nothing, remove nothing. Output only the Tamil translation."
    )
    user_prompt = (
        "English answer:\n"
        f"{english_answer}\n\n"
        "Verified context:\n"
        f"{verified_context}"
    )
    try:
        tamil_text = llm_client.generate(system_prompt, user_prompt)
        if tamil_text is None:
            return english_answer, False
        tamil_text = str(tamil_text).strip()
        if not tamil_text:
            return english_answer, False
    except Exception:
        return english_answer, False

    passed = verify_translation_safety(tamil_text, english_answer)
    if not passed:
        return english_answer, False
    return tamil_text, True
