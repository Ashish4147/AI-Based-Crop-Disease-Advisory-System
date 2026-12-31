"""Offline checks for verified dose-table display and Tamil handling."""

from __future__ import annotations

import csv
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dose_table import (  # noqa: E402
    DOSE_TABLE_NOTICE,
    format_verified_dose_block,
    load_dose_table,
    validate_dose_table,
    verified_doses,
)


class MockLLM:
    def __init__(self, response: str = "Mock advice.") -> None:
        self.prompts: list[str] = []
        self.response = response

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(f"{system_prompt}\n{user_prompt}")
        return self.response


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _response(
    crop: str,
    disease: str,
    llm: MockLLM,
    status: str = "verified",
    photo_context: bool = False,
) -> str:
    from llm_responder import generate_response

    document = SimpleNamespace(crop=crop, disease=disease)
    verdict = SimpleNamespace(status=status, result=SimpleNamespace(document=document))
    recommendation = SimpleNamespace(
        crop=crop,
        disease=disease,
        selected_action=None,
        candidate_actions=[],
        safe_actions=[],
        additional_context=[],
        timing_advice="",
        dose_gate_notice=True,
        sources=[],
    )
    return generate_response(
        verdict,
        recommendation,
        "What should I do?",
        llm,
        photo_context=photo_context,
    )


def _make_valid_row() -> dict[str, str]:
    row = load_dose_table(ROOT / "dose_table.csv")[0].copy()
    row.update(
        verified_by="Agronomist",
        verified_on="2026-10-24",
        status="verified",
    )
    return row


def main() -> None:
    rows = load_dose_table(ROOT / "dose_table.csv")
    assert rows
    assert validate_dose_table(ROOT / "dose_table.csv") == []

    opening = (
        "The photo looks most consistent with Late Blight in Potato. "
        "Please confirm with your local agriculture officer if the symptoms do not match."
    )
    repeated_opening_answer = f"{opening}\n\n{opening}\n\nMonitor the plant."
    photo_answer = _response(
        "Potato",
        "Late Blight",
        MockLLM(repeated_opening_answer),
        photo_context=True,
    )
    assert re.sub(r"\s+", " ", photo_answer).count(opening) == 1
    assert "Monitor the plant." in photo_answer

    llm = MockLLM()
    for crop, disease in sorted({(row["crop"], row["disease"]) for row in rows}):
        doses = verified_doses(crop, disease)
        answer = _response(crop, disease, llm)
        if not doses:
            assert "Verified dose (official source)" not in answer
        else:
            for dose in doses:
                assert dose["active_ingredient_formulation"] in answer
                assert dose["dose_as_printed"] in answer
                if dose["phi_days"].casefold() == "nil":
                    assert "No waiting period is listed." in answer
                else:
                    assert f"{dose['phi_days']} days" in answer
                source_line = (
                    f"Source: {dose['source_title']}, {dose['source_edition']}; "
                    f"checked on {dose['verified_on']}"
                )
                assert source_line in answer

    rice_rows = [
        row for row in rows
        if row["crop"] == "Rice" and row["disease"] == "Bacterial Leaf Blight"
    ]
    assert rice_rows, "Expected a Rice Bacterial Leaf Blight dose-table row"
    valid = rice_rows[0].copy()
    valid.update(
        verified_by="Agronomist",
        verified_on="2026-10-24",
        status="verified",
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "dose_table.csv"
        temporary_rows = [valid]
        _write_rows(temp_path, temporary_rows)
        assert validate_dose_table(temp_path) == []

        import dose_table

        original_table_path = dose_table.DEFAULT_DOSE_TABLE_PATH
        dose_table.DEFAULT_DOSE_TABLE_PATH = temp_path
        llm = MockLLM(
            "Hello, farmer! This verified product is approved and registered. "
            "Dosages are not consistently reported. Dose details are inconsistently "
            "reported. Follow the product label."
        )
        validated_answer = _response(valid["crop"], valid["disease"], llm)
        llm_answer = validated_answer.partition(DOSE_TABLE_NOTICE)[0]
        assert llm.prompts and "Do not start with a greeting." in llm.prompts[0]
        assert not re.match(r"\s*(?:hello|hi|dear farmer)\b", llm_answer, re.IGNORECASE)
        assert llm_answer.startswith("This listed in the records")
        assert llm_answer.count("listed in the records") == 3
        assert not re.search(r"\b(?:verified|approved|registered)\b", llm_answer, re.IGNORECASE)
        assert not re.search(
            r"\b(?:dose|dosage)s?\b.{0,60}\b(?:not consistently reported|"
            r"inconsistently reported|inconsistent\w*\s+report\w*)\b",
            llm_answer,
            re.IGNORECASE,
        )
        assert "Follow the product label." in llm_answer
        assert "Verified dose (official source)" in validated_answer

        llm = MockLLM()
        answer = _response(valid["crop"], valid["disease"], llm)
        expected_block = format_verified_dose_block([valid])
        from llm_responder import omit_unstated_water_volume

        expected_block = omit_unstated_water_volume(expected_block)
        assert expected_block in answer
        assert DOSE_TABLE_NOTICE in answer
        source_line = (
            f"Source: {valid['source_title']}, {valid['source_edition']}; "
            f"checked on {valid['verified_on']}"
        )
        assert source_line in answer
        assert valid["dose_as_printed"] in answer
        assert valid["dose_as_printed"] not in llm.prompts[0]
        assert valid["active_ingredient_formulation"] not in llm.prompts[0]
        assert valid["dose_per_acre_converted"] not in llm.prompts[0]

        for status in ("needs_confirmation", "not_sure", "crop_mismatch"):
            unconfirmed_answer = _response(
                valid["crop"], valid["disease"], MockLLM(), status=status
            )
            assert "Verified dose (official source)" not in unconfirmed_answer

        for field in ("verified_by", "phi_days"):
            invalid = valid.copy()
            invalid[field] = ""
            _write_rows(temp_path, [invalid])
            problems = validate_dose_table(temp_path)
            assert any(field in problem for problem in problems), problems
            assert verified_doses(invalid["crop"], invalid["disease"], temp_path) == []

        _write_rows(temp_path, temporary_rows)
        from web_app import _translate_result_to_tamil
        import web_app

        translated_inputs: list[str] = []

        def mock_translate(text: str, _context: str, _client: object) -> tuple[str, bool]:
            translated_inputs.append(text)
            return "தமிழ் பதில்", True

        web_app.translate_answer_to_tamil = mock_translate
        tamil_answer = _response(valid["crop"], valid["disease"], MockLLM())
        tamil_result = {
            "answer": tamil_answer,
            "status": "verified",
            "crop": valid["crop"],
            "disease": valid["disease"],
            "assessment": {"status": "identified"},
            "timing_advice": "DELAY: rain is expected.",
        }
        _translate_result_to_tamil(tamil_result)
        output = tamil_result["answer"]
        assert "சரிபார்க்கப்பட்ட அளவு (அதிகாரப்பூர்வ ஆதாரம்)" in output
        assert "பொருள்:" in output and "அளவு:" in output
        assert "தெளிப்பு இடைவெளி:" in output
        assert "அதிகபட்ச தெளிப்புகள்:" in output
        assert "அறுவடைக்கு முன் காத்திருப்பு காலம்:" in output
        assert "ஆதாரம்:" in output and "சரிபார்த்த தேதி" in output
        assert "இப்போது தெளிக்க வேண்டாம்: மழை எதிர்பார்க்கப்படுகிறது." in output
        assert valid["active_ingredient_formulation"] in output
        assert valid["dose_as_printed"] in output
        assert valid["dose_as_printed"] not in "\n".join(translated_inputs)
        assert valid["active_ingredient_formulation"] not in "\n".join(translated_inputs)

        from llm_responder import generate_healthy_response

        healthy_english = generate_healthy_response(
            "Rice",
            0.99,
            "Is this healthy?",
            MockLLM(),
        )
        assert DOSE_TABLE_NOTICE not in healthy_english
        assert "Verified dose (official source)" not in healthy_english

        healthy_tamil_result = {
            "answer": healthy_english,
            "status": "verified",
            "crop": "Rice",
            "disease": "Bacterial Leaf Blight",
            "assessment": {"status": "healthy"},
        }
        _translate_result_to_tamil(healthy_tamil_result)
        assert "சரிபார்க்கப்பட்ட அளவு (அதிகாரப்பூர்வ ஆதாரம்)" not in healthy_tamil_result["answer"]
        assert valid["active_ingredient_formulation"] not in healthy_tamil_result["answer"]

        unspecified_water = valid.copy()
        unspecified_water["water_volume"] = "not stated in extract"
        _write_rows(temp_path, [unspecified_water])
        english_unspecified_answer = _response(
            valid["crop"], valid["disease"], MockLLM()
        )
        assert "not stated in extract" not in english_unspecified_answer
        assert " in not stated" not in english_unspecified_answer

        tamil_unspecified_result = {
            "answer": "Mock response.",
            "status": "verified",
            "crop": valid["crop"],
            "disease": valid["disease"],
            "assessment": {"status": "identified"},
        }
        _translate_result_to_tamil(tamil_unspecified_result)
        assert "not stated in extract" not in tamil_unspecified_result["answer"]
        assert "இல் not stated" not in tamil_unspecified_result["answer"]

        for status in ("needs_confirmation", "not_sure", "crop_mismatch", "healthy"):
            result = {
                "answer": f"Mock response.\n\n{DOSE_TABLE_NOTICE}\n\n{expected_block}",
                "status": status,
                "crop": valid["crop"],
                "disease": valid["disease"],
                "assessment": {"status": "identified"},
            }
            _translate_result_to_tamil(result)
            assert "Verified dose (official source)" not in result["answer"]
            assert valid["active_ingredient_formulation"] not in result["answer"]
        dose_table.DEFAULT_DOSE_TABLE_PATH = original_table_path

    print("Dose-table loading, validation, response gating, English/Tamil formatting, and LLM isolation: PASS")


if __name__ == "__main__":
    main()
