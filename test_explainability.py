"""Offline tests for the deterministic API explanation object."""

import json
import unittest

from explainability import build_explanation
from rag_retrieval import CONFIDENCE_THRESHOLD, EvidenceVerdict, KBDocument, RetrievalResult
from recommendation_engine import CandidateAction, Recommendation


def _verified_objects(rain_expected: bool = False):
    doc = KBDocument(
        crop="Rice",
        disease="Leaf Blast",
        sections={"physical_biological": "Use resistant varieties.", "pesticides": "Tricyclazole."},
        sources=["Local KB source"],
    )
    result = RetrievalResult(
        document=doc,
        score=1.0,
        method="exact_match",
        query_disease="Leaf Blast",
    )
    verdict = EvidenceVerdict(
        status="verified",
        reason="Exact Crop+Disease entry found in local knowledge base.",
        result=result,
        evidence_status="kb_verified",
    )
    physical = CandidateAction(
        action_type="physical_biological",
        text=doc.sections["physical_biological"],
        score=1.15,
        score_breakdown=["base score 1.0", "+0.15 non-chemical safety tie-break bonus"],
    )
    pesticide_reason = "CONSTRAINT VIOLATED: rain expected within 24h (mock rain) -- spraying now would wash off before it works."
    pesticide = CandidateAction(
        action_type="pesticide",
        text=doc.sections["pesticides"],
        feasible=not rain_expected,
        infeasible_reason=pesticide_reason if rain_expected else "",
        score=1.5,
        score_breakdown=["base score 1.0", "+0.5 dosage verified for this specific action"],
    )
    recommendation = Recommendation(
        status="recommend",
        crop=doc.crop,
        disease=doc.disease,
        candidate_actions=[physical, pesticide],
        selected_action=physical if rain_expected else pesticide,
        sources=doc.sources,
    )
    assessment = {
        "status": "identified",
        "crop": "Rice",
        "disease": "Leaf Blast",
        "confidence": 0.91,
        "identification_source": "cnn",
        "observations": ["Dark patches are visible on the leaf surface."],
    }
    return assessment, verdict, recommendation, pesticide_reason


class ExplainabilityTests(unittest.TestCase):
    def test_verified_case_has_required_sections_and_is_json_serializable(self):
        assessment, verdict, recommendation, _ = _verified_objects()
        explanation = build_explanation(
            assessment,
            verdict,
            recommendation,
            ranking_info=[("Early Blight", 0.7), ("Late Blight", 0.3)],
        )

        self.assertIn("identification", explanation)
        self.assertIn("ranking", explanation)
        self.assertIn("retrieval", explanation)
        self.assertIn("decision", explanation)
        self.assertIn("sources", explanation)
        self.assertIn("safety", explanation)
        self.assertEqual(
            explanation["visual_observations"],
            assessment["observations"],
        )
        self.assertEqual(explanation["ranking"]["per_signal_breakdown"], "unavailable")
        json.dumps(explanation)
        self.assertEqual(
            explanation,
            build_explanation(
                assessment,
                verdict,
                recommendation,
                ranking_info=[("Early Blight", 0.7), ("Late Blight", 0.3)],
            ),
        )

    def test_rain_blocked_case_rejects_pesticide_and_selects_physical_action(self):
        assessment, verdict, recommendation, reason = _verified_objects(rain_expected=True)
        explanation = build_explanation(assessment, verdict, recommendation)

        self.assertEqual(explanation["decision"]["selected"]["action_type"], "physical_biological")
        self.assertEqual(
            explanation["decision"]["rejected"],
            [{"action_type": "pesticide", "reason": reason}],
        )

    def test_abstain_case_has_no_selected_action(self):
        verdict = EvidenceVerdict(
            status="abstain",
            reason="No exact Crop+Disease entry exists in the local knowledge base.",
            result=None,
        )
        recommendation = Recommendation(status="abstain")
        explanation = build_explanation(
            {"status": "broad", "identification_source": "text", "crop": "Rice", "confidence": 0.2},
            verdict,
            recommendation,
        )

        self.assertTrue(explanation["safety"]["abstained"])
        self.assertNotIn("selected", explanation["decision"])

    def test_values_match_source_objects(self):
        assessment, verdict, recommendation, _ = _verified_objects()
        explanation = build_explanation(assessment, verdict, recommendation)
        selected = recommendation.selected_action

        self.assertEqual(explanation["identification"]["source"], assessment["identification_source"])
        self.assertEqual(explanation["identification"]["crop"], assessment["crop"])
        self.assertEqual(explanation["identification"]["disease"], assessment["disease"])
        self.assertEqual(explanation["identification"]["confidence"], assessment["confidence"])
        self.assertEqual(explanation["visual_observations"], assessment["observations"])
        self.assertEqual(explanation["retrieval"]["matched_crop"], verdict.result.document.crop)
        self.assertEqual(explanation["retrieval"]["matched_disease"], verdict.result.document.disease)
        self.assertEqual(explanation["retrieval"]["score"], verdict.result.score)
        self.assertEqual(explanation["retrieval"]["threshold"], CONFIDENCE_THRESHOLD)
        self.assertEqual(explanation["retrieval"]["status"], verdict.status)
        self.assertEqual(explanation["decision"]["selected"]["score"], selected.score)
        self.assertEqual(explanation["decision"]["selected"]["breakdown"], selected.score_breakdown)
        self.assertEqual(explanation["sources"], recommendation.sources)


if __name__ == "__main__":
    unittest.main()
