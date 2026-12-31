"""Focused tests for the source-constrained Gemini web fallback."""

import json
import unittest

from llm_responder import GeminiClient, MockLLMClient
from rag_retrieval import HybridRetriever, get_evidence
from web_evidence import (
    DOSAGE_UNAVAILABLE_TEXT,
    retrieve_missing_web_evidence,
)


class WebEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = HybridRetriever("Full_KB_Dataset.csv")

    @staticmethod
    def _fake_client(payload):
        client = object.__new__(GeminiClient)
        client.generate_content = lambda *args, **kwargs: payload
        return client

    @staticmethod
    def _payload(claims, sources):
        chunks = [
            {"web": {"uri": url, "title": title}}
            for url, title in sources
        ]
        supports = [
            {
                "segment": {"text": claim["claim"]},
                "groundingChunkIndices": [next(i for i, pair in enumerate(sources) if pair[0] == claim["source_url"])],
            }
            for claim in claims
        ]
        return {
            "candidates": [{
                "content": {"parts": [{"text": json.dumps({"claims": claims})}]},
                "groundingMetadata": {
                    "webSearchQueries": ["exact Crop Disease missing information authoritative agricultural source"],
                    "groundingChunks": chunks,
                    "groundingSupports": supports,
                },
            }]
        }

    @staticmethod
    def _dosage_claim(crop="Rice", disease="Leaf Blast", url="https://irri.org/leaf-blast"):
        return {
            "field": "dosage",
            "crop": crop,
            "disease": disease,
            "claim": "Apply Tricyclazole at the explicitly stated rate for rice leaf blast.",
            "treatment": "Tricyclazole",
            "dosage": "200 ml per acre",
            "formulation": "",
            "source_title": "Grounded title",
            "source_url": url,
            "source_organization": "Model supplied organization is ignored",
            "dosage_context": {
                "crop": crop,
                "disease": disease,
                "chemical_or_product": "Tricyclazole",
                "application_context": "foliar spray",
                "formulation": "",
            },
        }

    def test_kb_first_when_information_exists(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Bacterial Leaf Blight")
        evidence = retrieve_missing_web_evidence(MockLLMClient(), verdict, "What treatment should I use?")
        self.assertEqual(evidence.status, "not_needed")
        self.assertEqual(evidence.evidence_status, "KB_VERIFIED")

    def test_kb_treatment_remains_available_when_dosage_is_missing(self):
        verdict = get_evidence(self.retriever, crop="Potato", disease="Early Blight")
        evidence = retrieve_missing_web_evidence(MockLLMClient(), verdict, "Which pesticide dosage should I use?")
        self.assertEqual(evidence.status, "unavailable")
        self.assertEqual(evidence.unavailable_statement(), DOSAGE_UNAVAILABLE_TEXT)
        self.assertIn("Chlorothalonil", verdict.result.document.sections["pesticides"])

    def test_kb_remains_primary_when_web_has_a_different_answer(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Bacterial Leaf Blight")
        calls = []
        client = object.__new__(GeminiClient)

        def unexpected_web_call(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("web fallback should not run when the KB has the requested information")

        client.generate_content = unexpected_web_call
        evidence = retrieve_missing_web_evidence(client, verdict, "What treatment should I use?")
        self.assertEqual(evidence.status, "not_needed")
        self.assertEqual(calls, [])

    def test_authorized_grounded_dosage_is_web_verified(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        claim = self._dosage_claim()
        payload = self._payload([claim], [(claim["source_url"], "IRRI agricultural guidance")])
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "web_verified")
        self.assertEqual(evidence.claims[0].source_domain, "irri.org")
        self.assertEqual(evidence.claims[0].retrieval_method, "gemini_google_search")
        self.assertEqual(evidence.claims[0].claim_status, "VERIFIED")

    def test_unauthorized_source_is_rejected(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        claim = self._dosage_claim(url="https://random-blog.example/dosage")
        payload = self._payload([claim], [(claim["source_url"], "Random farming blog")])
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "unavailable")
        self.assertEqual(evidence.unavailable_statement(), DOSAGE_UNAVAILABLE_TEXT)
        self.assertEqual(evidence.source_records[0]["source_status"], "UNAUTHORIZED")
        self.assertTrue(evidence.rejected_claims)

    def test_authorized_source_without_explicit_dosage_abstains(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        claim = self._dosage_claim()
        claim["dosage"] = ""
        payload = self._payload([claim], [(claim["source_url"], "IRRI agricultural guidance")])
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "unavailable")
        self.assertEqual(evidence.unavailable_statement(), DOSAGE_UNAVAILABLE_TEXT)

    def test_cross_crop_claim_is_rejected(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        claim = self._dosage_claim(crop="Potato", disease="Early Blight")
        payload = self._payload([claim], [(claim["source_url"], "IRRI agricultural guidance")])
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "unavailable")
        self.assertIn("Crop+Disease", evidence.rejected_claims[0]["reason"])

    def test_multiple_sources_keep_only_authorized_claims(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        authorized = self._dosage_claim(url="https://irri.org/leaf-blast")
        unauthorized = self._dosage_claim(url="https://commercial.example/leaf-blast")
        payload = self._payload(
            [authorized, unauthorized],
            [(authorized["source_url"], "IRRI agricultural guidance"),
             (unauthorized["source_url"], "Commercial farming page")],
        )
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "web_verified")
        self.assertEqual(len(evidence.claims), 1)
        self.assertEqual(evidence.source_records[1]["source_status"], "UNAUTHORIZED")

    def test_conflicting_dosages_are_not_merged(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Leaf Blast")
        first = self._dosage_claim(url="https://irri.org/leaf-blast")
        second = self._dosage_claim(url="https://usda.gov/leaf-blast")
        second["claim"] = "Apply Tricyclazole at a different explicitly stated rate for rice leaf blast."
        second["dosage"] = "300 ml per acre"
        payload = self._payload(
            [first, second],
            [(first["source_url"], "IRRI agricultural guidance"),
             (second["source_url"], "USDA agricultural guidance")],
        )
        evidence = retrieve_missing_web_evidence(
            self._fake_client(payload), verdict, "What dosage should I use?"
        )
        self.assertEqual(evidence.status, "unavailable")
        self.assertTrue(evidence.conflicts)
        self.assertEqual(evidence.unavailable_statement(), DOSAGE_UNAVAILABLE_TEXT)

    def test_unknown_disease_does_not_trigger_web_fallback(self):
        verdict = get_evidence(self.retriever, crop="Rice", disease="Unknown Disease")
        evidence = retrieve_missing_web_evidence(MockLLMClient(), verdict, "What dosage should I use?")
        self.assertEqual(evidence.status, "not_needed")


if __name__ == "__main__":
    unittest.main()
