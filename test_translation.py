import unittest

from translation import (
    detect_language,
    verify_translation_safety,
    translate_answer_to_tamil,
    translate_to_english,
)


class FakeLLM:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.exc:
            raise self.exc
        if self.response is None:
            return ""
        return self.response


class TranslationTests(unittest.TestCase):
    def test_detect_language_tamil(self):
        self.assertEqual(detect_language("இலைகள் மஞ்சள் நிறத்தில் உள்ளன"), "ta")

    def test_detect_language_english(self):
        self.assertEqual(detect_language("Tomato leaf is yellow"), "en")

    def test_detect_language_mixed(self):
        self.assertEqual(detect_language("Tomato leaf has இலை காயம்"), "ta")

    def test_verify_translation_safety_passes(self):
        tamil = "Azoxystrobin 1 litre மற்றும் Tomato 3 days"
        context = "Azoxystrobin 1 litre and Tomato 3 days"
        self.assertTrue(verify_translation_safety(tamil, context))

    def test_verify_translation_safety_fails_on_new_chemical(self):
        tamil = "Mysterychem 12 litre மற்றும் Tomato 3 days"
        context = "Azoxystrobin 1 litre and Tomato 3 days"
        self.assertFalse(verify_translation_safety(tamil, context))

    def test_empty_glossary_is_accepted(self):
        self.assertEqual(translate_to_english("இலைகள் மஞ்சள்" , FakeLLM("Leaf is yellow")), "Leaf is yellow")

    def test_llm_failure_returns_english_and_false(self):
        result, passed = translate_answer_to_tamil(
            "Azoxystrobin 1 litre",
            "Azoxystrobin 1 litre",
            FakeLLM(exc=RuntimeError("boom")),
        )
        self.assertEqual(result, "Azoxystrobin 1 litre")
        self.assertFalse(passed)


if __name__ == "__main__":
    unittest.main()
