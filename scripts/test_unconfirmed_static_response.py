"""Offline focused test for the shortened unconfirmed static response."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_classifier import (
    CONFUSABLE_GROUPS,
    CROP_THRESHOLDS,
    OOD_MESSAGE,
)
from rag_retrieval import HybridRetriever
from safety_policy import (
    NONE_OF_THESE_BUTTON_TEXT,
    UNCONFIRMED_GENERIC_SAFE_STEPS,
    UNCONFIRMED_NEEDS_CONFIRMATION_MESSAGE,
    UNCONFIRMED_NONE_OF_THESE_MESSAGE,
    UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL,
    UNCONFIRMED_UNCERTAIN_MESSAGE,
    build_unconfirmed_response,
    crop_mismatch_message,
)
from tamil_glossary import FIXED_TAMIL_STRINGS
from translation import translate_answer_to_tamil


CACHE = ROOT / "experiment_results_v4" / "policy_innerval" / "inner_val_predictions.csv"
STAT_FILE = ROOT / "experiment_results_v4" / "policy_innerval" / "confirm_flow_stat.txt"
DATA_ROOT = ROOT.parent / "New_Data_split_v3" / "inner_val"
FIXED_SAFE_LINE = UNCONFIRMED_GENERIC_SAFE_STEPS


def _is_ambiguous_cached(row: dict[str, str]) -> bool:
    confusable_labels = {label for group in CONFUSABLE_GROUPS for label in group}
    return (
        row["top1"] in confusable_labels
        or float(row["top1_calibrated_conf"]) < CROP_THRESHOLDS[row["top1"].split(" ", 1)[0]]
    )


def _choose_rows() -> tuple[dict[str, str], dict[str, str]]:
    with CACHE.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["file"])

    mosaic = next(
        row
        for row in rows
        if row["true"] == "Tomato Mosaic Virus"
        and row["top1"] == "Tomato Mosaic Virus"
        and float(row["top1_calibrated_conf"]) < 0.9
    )
    target_spot = next(
        row
        for row in rows
        if row["true"] == "Tomato Target Spot" and _is_ambiguous_cached(row)
    )
    for row in (mosaic, target_spot):
        path = Path(row["file"]).resolve()
        if DATA_ROOT.resolve() not in path.parents or not path.is_file():
            raise RuntimeError(f"Test image is missing or outside inner_val: {path}")
    return mosaic, target_spot


def _has_dose_or_product_advice(text: str) -> bool:
    text = re.sub(r"do not apply[^.]*\.", "", text, flags=re.IGNORECASE)
    text = re.sub(r"treatment advice is withheld[^.]*\.", "", text, flags=re.IGNORECASE)
    return bool(re.search(
        r"(?:dosage\s*:|\b(?:kg|g|ml|l)/(?:ha|acre|l)|\b\d+\s*days?\s*(?:interval|apart)|"
        r"\b(?:apply|spray|use)\b[^.]{0,80}\b(?:fungicide|pesticide|product|chemical)\b|"
        r"\b(?:fungicide|pesticide|product|chemical)\b[^.]{0,80}\b(?:apply|spray)\b)",
        text,
        flags=re.IGNORECASE,
    ))


def _displayed_accuracy_percent() -> int:
    text = STAT_FILE.read_text(encoding="utf-8")
    match = re.search(
        r"Displayed needs_confirmation value X:\s*(\d+)%",
        text,
    )
    if not match:
        raise AssertionError("Displayed needs_confirmation value is missing from confirm_flow_stat.txt")
    return int(match.group(1))


def _find_disease(retriever: HybridRetriever, crop: str, fragment: str) -> str:
    return next(
        document.disease
        for document in retriever.documents
        if document.crop == crop and fragment.casefold() in document.disease.casefold()
    )


class _ClassifierStub:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    def classify_image(self, image_path: str):
        path = str(image_path).casefold()
        if "rice_brown_spot_leaf_blast" in path:
            crop, fragments, status, confidence = (
                "Rice",
                ("Brown Spot", "Leaf Blast"),
                "needs_confirmation",
                0.8,
            )
        elif "mosaic" in path:
            crop, fragments, status, confidence = (
                "Tomato",
                ("Mosaic", "Septoria"),
                "uncertain",
                0.8,
            )
        else:
            crop, fragments, status, confidence = (
                "Tomato",
                ("Target Spot", "Early Blight"),
                "needs_confirmation",
                0.8,
            )
        candidates = [
            (_find_disease(self.retriever, crop, fragment), 0.8 - index * 0.1)
            for index, fragment in enumerate(fragments)
        ]
        return SimpleNamespace(
            crop=crop,
            candidate_diseases=candidates,
            status=status,
            confidence=confidence,
        )


def _assert_no_numbers_or_percent(text: str, label: str) -> None:
    if "%" in text or re.search(r"\d", text):
        raise AssertionError(f"{label} response unexpectedly contains a number or percentage: {text!r}")


def _check_candidate_tags_and_order(response: str, candidate_data: list[dict]) -> None:
    lines = re.findall(
        r"^(Best match \(not certain\)|Also possible): (.+)$",
        response,
        flags=re.MULTILINE,
    )
    expected_tags = [
        "Best match (not certain)" if index == 0 else "Also possible"
        for index in range(len(candidate_data))
    ]
    if [tag for tag, _label in lines] != expected_tags:
        raise AssertionError(f"Candidate tags/order are wrong: {lines!r}")
    expected_labels = [
        f"{candidate['crop']} — {candidate['disease']}"
        for candidate in candidate_data
    ]
    if [label for _tag, label in lines] != expected_labels:
        raise AssertionError(f"Candidate order changed: {lines!r} != {expected_labels!r}")
    if [candidate.get("tag") for candidate in candidate_data] != expected_tags:
        raise AssertionError(f"Candidate payload tags/order are wrong: {candidate_data!r}")
    if any("prob" in key.casefold() for candidate in candidate_data for key in candidate):
        raise AssertionError("Candidate payload unexpectedly exposes probability data.")


def _check_frontend_candidate_picker() -> None:
    frontend = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    required_snippets = (
        "const tag = candidate.tag ? `${candidate.tag}: ` : '';",
        "button.textContent = `${tag}${label}`;",
        "button.addEventListener('click', () => confirmCandidate(candidate));",
        "fetch('/api/confirm', { method: 'POST', body });",
    )
    missing = [snippet for snippet in required_snippets if snippet not in frontend]
    if missing:
        raise AssertionError(f"Frontend candidate picker is missing required behavior: {missing!r}")


def _check_rendered_sections(response: str) -> None:
    candidate_counts: list[dict[str, int]] = []
    section = None
    for line in response.splitlines():
        stripped = line.strip()
        if re.match(r"^(Best match \(not certain\)|Also possible): ", stripped):
            candidate_counts.append({"symptoms": 0, "favourable": 0})
            section = None
        elif stripped.startswith("Symptoms:"):
            section = "symptoms"
        elif stripped.startswith("Favourable conditions:"):
            section = "favourable"
        elif line.startswith("   - "):
            if not candidate_counts:
                raise AssertionError("Feature line appeared before a candidate heading")
            rendered = line[len("   - "):]
            if rendered != rendered.strip():
                raise AssertionError(f"KB feature line was not whitespace-trimmed: {line!r}")
            if section in {"symptoms", "favourable"}:
                candidate_counts[-1][section] += 1

    for counts in candidate_counts:
        if counts["symptoms"] > 3:
            raise AssertionError(f"More than 3 symptom lines rendered for a candidate: {counts['symptoms']}")
        if counts["favourable"] > 2:
            raise AssertionError(
                "More than 2 favourable-condition lines rendered for a candidate: "
                f"{counts['favourable']}"
            )


def _check_rice_confirmation_copy(retriever: HybridRetriever) -> None:
    result = _ClassifierStub(retriever).classify_image("rice_brown_spot_leaf_blast")
    english, _ = build_unconfirmed_response(
        result.crop,
        result.candidate_diseases,
        retriever,
        status=result.status,
    )
    tamil, _ = build_unconfirmed_response(
        result.crop,
        result.candidate_diseases,
        retriever,
        status=result.status,
        language="ta",
    )
    english_quick_check = (
        "Quick check: if the spots are pointed at both ends with a grey centre, it is more "
        "likely Leaf Blast. If they are small round or oval spots like sesame seeds with a "
        "dark brown edge, it is more likely Brown Spot. If you cannot tell, choose "
        "'None of these / I am not sure'."
    )
    # DRAFT - native review pending
    tamil_quick_check = (
        "விரைவு சோதனை: புள்ளிகள் இரு முனைகளிலும் கூர்மையாகவும் நடுவில் சாம்பல் "
        "நிறமாகவும் இருந்தால், அது இலை குலை நோயாக இருக்க வாய்ப்பு அதிகம். அடர் "
        "பழுப்பு விளிம்புடன் எள் விதை போன்ற சிறிய வட்ட அல்லது நீள்வட்டப் புள்ளிகளாக "
        "இருந்தால், அது பழுப்பு புள்ளி நோயாக இருக்க வாய்ப்பு அதிகம். உங்களால் அறிய "
        "முடியவில்லை என்றால், "
        f"'{FIXED_TAMIL_STRINGS['none_of_these_button']}' என்பதைத் தேர்ந்தெடுக்கவும்."
    )
    if english_quick_check not in english or tamil_quick_check not in tamil:
        raise AssertionError("Rice Brown Spot / Leaf Blast quick-check copy is missing.")
    if "symptoms below" in english.casefold() or "கீழே உள்ள அறிகுறிகளை" in tamil:
        raise AssertionError("The obsolete symptoms-below wording remains.")
    accuracy_percent = _displayed_accuracy_percent()
    english_accuracy = (
        "In our tests on photos like this, the best match was wrong in about "
        f"{100 - accuracy_percent}% of cases, so please compare the symptoms carefully. "
        "Please compare the symptoms above with your plant."
    )
    tamil_accuracy = FIXED_TAMIL_STRINGS["confirm_flow_accuracy_line"].replace(
        "W", str(100 - accuracy_percent)
    ) + " " + FIXED_TAMIL_STRINGS["symptoms_above_instruction"]
    if english_accuracy not in english or tamil_accuracy not in tamil:
        raise AssertionError("The error-rate confirmation sentence is missing or incorrect.")

    product_names = (
        "Regalia", "Bexfond", "Stargus", "Propiconazole", "Streptomycin",
        "Mancozeb", "Carbendazim", "Ametoctradin",
    )
    for label, response in (
        ("English not-sure", UNCONFIRMED_NONE_OF_THESE_MESSAGE),
        ("Tamil not-sure", UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL),
    ):
        if any(name.casefold() in response.casefold() for name in product_names):
            raise AssertionError(f"{label} response mentions a pesticide name.")
    expected_not_sure = (
        "While you are not sure: remove and destroy infected leaves and crop stubble, "
        "use clean disease-free seed for the next crop, apply fertilizer only as per a "
        "soil test, and take a photo of the affected leaves to your nearest KVK or "
        "agriculture officer before using any pesticide."
    )
    expected_not_sure_tamil = (
        "உறுதியாக தெரியாத வரை: பாதிக்கப்பட்ட இலைகளையும் பயிர்க் கட்டைகளையும் அகற்றி "
        "அழிக்கவும்; அடுத்த பயிருக்கு நோயற்ற சுத்தமான விதையைப் பயன்படுத்தவும்; மண் "
        "பரிசோதனையின்படி மட்டுமே உரமிடவும்; எந்த பூச்சிக்கொல்லியையும் பயன்படுத்தும் முன் "
        "பாதிக்கப்பட்ட இலைகளின் புகைப்படத்துடன் அருகிலுள்ள வேளாண் அறிவியல் நிலையம் (KVK) "
        "அல்லது வேளாண் அலுவலரை அணுகவும்."
    )
    if UNCONFIRMED_NONE_OF_THESE_MESSAGE != expected_not_sure:
        raise AssertionError("The new English not-sure guidance is missing or incorrect.")
    if UNCONFIRMED_NONE_OF_THESE_MESSAGE_TAMIL != expected_not_sure_tamil:
        raise AssertionError("The new Tamil not-sure guidance is missing or incorrect.")
    print("===== Rice Brown Spot / Leaf Blast confirmation (English) =====")
    print(english)


class _EchoTamilTranslator:
    """Offline stub that exercises the existing translation safety path."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        start = user_prompt.index("English answer:\n") + len("English answer:\n")
        end = user_prompt.index("\n\nVerified context:", start)
        return user_prompt[start:end]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _check_frontend_candidate_picker()
    mosaic_row, target_spot_row = _choose_rows()
    retriever = HybridRetriever(str(ROOT / "Full_KB_Dataset.csv"))
    classifier = _ClassifierStub(retriever)
    _check_rice_confirmation_copy(retriever)

    for label, row in (
        ("Tomato Mosaic Virus", mosaic_row),
        ("Tomato Target Spot", target_spot_row),
    ):
        result = classifier.classify_image(row["file"])
        if result.status not in {"needs_confirmation", "uncertain"}:
            raise AssertionError(f"{label} test image returned {result.status}, not unconfirmed")
        if label == "Tomato Mosaic Virus" and not result.confidence < 0.9:
            raise AssertionError(f"Tomato Mosaic Virus confidence is not below 0.9: {result.confidence}")

        response, candidate_data = build_unconfirmed_response(
            result.crop,
            list(result.candidate_diseases),
            retriever,
            status=result.status,
        )
        expected_opening = (
            UNCONFIRMED_NEEDS_CONFIRMATION_MESSAGE
            if result.status == "needs_confirmation"
            else UNCONFIRMED_UNCERTAIN_MESSAGE
        )
        if not response.startswith(expected_opening + "\n"):
            raise AssertionError(f"Wrong opening message for {label}: {response.splitlines()[0]}")
        _check_candidate_tags_and_order(response, candidate_data)
        if result.status == "needs_confirmation":
            if len(candidate_data) < 2:
                raise AssertionError("Expected multiple KB candidates for the needs_confirmation tag test.")
            accuracy_percent = _displayed_accuracy_percent()
            expected_accuracy = (
                "In our tests on photos like this, the best match was wrong in about "
                f"{100 - accuracy_percent}% of cases, so please compare the symptoms carefully. "
                "Please compare the symptoms above with your plant."
            )
            if response.count(expected_accuracy) != 1:
                raise AssertionError("The grounded accuracy line is missing or differs from the stat file.")
        else:
            if "In our tests on photos like this" in response:
                raise AssertionError("Accuracy statement appeared in an uncertain response.")
            _assert_no_numbers_or_percent(response, "uncertain")
        if result.status == "needs_confirmation" and UNCONFIRMED_UNCERTAIN_MESSAGE in response:
            raise AssertionError(f"Uncertain opening leaked into needs_confirmation response for {label}")
        if result.status == "uncertain" and UNCONFIRMED_NEEDS_CONFIRMATION_MESSAGE in response:
            raise AssertionError(f"needs_confirmation opening leaked into uncertain response for {label}")
        translated, passed = translate_answer_to_tamil(
            response,
            response,
            _EchoTamilTranslator(),
        )
        if not passed or not translated.startswith(expected_opening + "\n"):
            raise AssertionError(f"Tamil translation path changed the opening for {label}")
        _check_rendered_sections(response)
        if _has_dose_or_product_advice(response):
            raise AssertionError(f"Dose/product advice found in {label} response")
        if response.count(FIXED_SAFE_LINE) != 1:
            raise AssertionError(f"Fixed safe-steps line missing or duplicated for {label}")
        if response.count(NONE_OF_THESE_BUTTON_TEXT) != 1:
            raise AssertionError(f"None-of-these option missing or duplicated for {label}")
        if "General safe steps from the KB:" in response or "stage_advice" in response:
            raise AssertionError(f"Old KB safe-step text found in {label} response")

        print(f"===== {label} =====")
        print(f"file: {row['file']}")
        print(f"status: {result.status}")
        print(response)
        print()

    for label, text in (
        ("crop_mismatch", crop_mismatch_message("Tomato", "Potato")),
        ("OOD", OOD_MESSAGE),
        ("not_sure", UNCONFIRMED_NONE_OF_THESE_MESSAGE),
    ):
        _assert_no_numbers_or_percent(text, label)

    print("Rice confirmation copy: PASS (classifier stub; no model inference)")
    print("Checks: no dose/product advice; symptom lines <= 3; favourable-condition lines <= 2; fixed safe-steps line exactly once; none-of-these option exactly once.")


if __name__ == "__main__":
    main()
