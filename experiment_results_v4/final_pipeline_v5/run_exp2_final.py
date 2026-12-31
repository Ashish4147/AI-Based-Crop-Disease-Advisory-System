"""Evaluation-only Experiment 2 retrieval benchmark.

This file deliberately does not alter the production retrieval or query
understanding modules.  It imports HybridRetriever and uses the already-built
word/character TF-IDF vectorizers and matrices for evaluation-only scoring.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

from rag_retrieval import CHAR_WEIGHT, WORD_WEIGHT, HybridRetriever, normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QA_PATH = PROJECT_ROOT / "Crop_QA_Dataset.csv"
KB_PATH = PROJECT_ROOT / "Full_KB_Dataset.csv"
OUTPUT_DIR = Path(__file__).resolve().parent
QUESTIONS_OUT = OUTPUT_DIR / "exp2_questions_final.csv"
RESULTS_OUT = OUTPUT_DIR / "exp2_results_final.csv"
SUMMARY_OUT = OUTPUT_DIR / "exp2_summary_final.txt"

EXAMPLE_SEED = 42


class DiseaseRule:
    def __init__(self, disease: str, crops: tuple[str, ...], patterns: tuple[str, ...]):
        self.disease = disease
        self.crops = crops
        self.patterns = tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)

    def matches(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self.patterns)

    def mask(self, text: str) -> str:
        for pattern in self.patterns:
            text = pattern.sub(" ", text)
        return re.sub(r"\s+", " ", text).strip()


# These are keyword rules only.  Shared disease names are represented once and
# retain the crops where that document exists in the current KB.
RULES = (
    DiseaseRule("Black Scurf", ("Potato",), (r"\bblack[\s_-]*scurf\b",)),
    DiseaseRule("Early Blight", ("Potato", "Tomato"), (r"\bearly[\s_-]*blight\b",)),
    DiseaseRule("Late Blight", ("Potato", "Tomato"), (r"\blate[\s_-]*blight\b",)),
    DiseaseRule("Nematode", ("Potato",), (r"\bnematodes?\b",)),
    DiseaseRule(
        "Bacterial Leaf Blight",
        ("Rice",),
        (
            r"\bbacterial[\s_-]+leaf[\s_-]+blight\b",
            r"\bbacterial[\s_-]+blight\b",
        ),
    ),
    DiseaseRule("Brown Spot", ("Rice",), (r"\bbrown[\s_-]*spot\b",)),
    DiseaseRule("Leaf Blast", ("Rice",), (r"\b(?:leaf[\s_-]*)?blast\b",)),
    DiseaseRule(
        "Leaf Miner",
        ("Tomato",),
        (r"\bleaf[\s_-]*(?:miner|minor)\b", r"\bleafminer\b"),
    ),
    DiseaseRule("Leaf Mold", ("Tomato",), (r"\bleaf[\s_-]*(?:mold|mould)\b",)),
    DiseaseRule(
        "Mosaic Virus",
        ("Tomato",),
        (r"\bmosaic(?:[\s_-]+virus)?\b", r"\b(?:TMV|ToMV)\b"),
    ),
    DiseaseRule("Septoria", ("Tomato",), (r"\bseptoria\b",)),
    DiseaseRule(
        "Spider Mites",
        ("Tomato",),
        (r"\bspider[\s_-]+mites?\b", r"\bspidermites\b"),
    ),
    DiseaseRule("Target Spot", ("Tomato",), (r"\btarget[\s_-]*spot\b",)),
    DiseaseRule(
        "Verticillium Wilt",
        ("Tomato",),
        (r"\bverticillium[\s_-]+wilt\b", r"\bverticulium[\s_-]+wilt\b"),
    ),
    DiseaseRule(
        "Yellow Leaf Curl Virus",
        ("Tomato",),
        (
            r"\byellow[\s_-]+leaf[\s_-]+curl(?:ing)?(?:[\s_-]+virus)?\b",
            r"\btomato[\s_-]+leaf[\s_-]+curl(?:ing)?(?:[\s_-]+(?:virus|disease))?\b",
            r"\bleaf[\s_-]+curl(?:ing)?(?:[\s_-]+(?:virus|disease))?\b",
            r"\b(?:TYLCV|ToLCV)\b",
        ),
    ),
)

RULE_BY_DISEASE = {rule.disease: rule for rule in RULES}


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w']+\b", text))


def matched_rules(question: str) -> list[DiseaseRule]:
    return [rule for rule in RULES if rule.matches(question)]


def classify_question(crop: str, question: str) -> tuple[str, list[DiseaseRule], list[DiseaseRule]]:
    """Return status, own-crop matches, and other-crop matches.

    The status buckets are mutually exclusive for reporting:
    zero -> multiple -> other_crop_only -> eligible.
    """
    matches = matched_rules(question)
    own = [rule for rule in matches if crop in rule.crops]
    other = [rule for rule in matches if crop not in rule.crops]
    if not matches:
        return "zero", own, other
    if len(matches) > 1:
        return "multiple", own, other
    if not own:
        return "other_crop_only", own, other
    return "eligible", own, other


def mask_disease_name(question: str, rule: DiseaseRule) -> str:
    return rule.mask(question)


def rank_question(retriever: HybridRetriever, crop: str, question: str, target_disease: str) -> dict:
    """Score all existing KB docs with the existing word/char TF-IDF setup."""
    word_query = retriever.word_vectorizer.transform([question])
    char_query = retriever.char_vectorizer.transform([question])
    word_scores = cosine_similarity(word_query, retriever.word_matrix).ravel()
    char_scores = cosine_similarity(char_query, retriever.char_matrix).ravel()
    scores = WORD_WEIGHT * word_scores + CHAR_WEIGHT * char_scores

    crop_indices = retriever._crop_indices(crop)
    ranked_indices = sorted(crop_indices, key=lambda index: (-float(scores[index]), index))
    ranked_docs = [retriever.documents[index] for index in ranked_indices]
    target_normalized = normalize(target_disease)
    target_rank = next(
        (position for position, doc in enumerate(ranked_docs, start=1)
         if normalize(doc.disease) == target_normalized),
        None,
    )
    top_doc = ranked_docs[0]
    return {
        "top1_disease": top_doc.disease,
        "top1_score": float(scores[ranked_indices[0]]),
        "top1_correct": normalize(top_doc.disease) == target_normalized,
        "target_rank": target_rank,
        "recall_at_3": target_rank is not None and target_rank <= 3,
        "mrr": 1.0 / target_rank if target_rank is not None else 0.0,
        "top3_documents": json.dumps([
            {
                "crop": doc.crop,
                "disease": doc.disease,
                "score": round(float(scores[index]), 8),
            }
            for index, doc in zip(ranked_indices[:3], ranked_docs[:3])
        ], ensure_ascii=False),
    }


def metric_summary(rows: list[dict], version: str, scope: str) -> dict:
    subset = [
        row for row in rows
        if row["eligible"] and row[version + "_evaluated"] and (scope == "Overall" or row["Crop"] == scope)
    ]
    if not subset:
        return {
            "record_type": "metric",
            "version": version,
            "scope": scope,
            "disease": "",
            "questions": 0,
            "top1_accuracy": "",
            "recall_at_3": "",
            "mrr": "",
            "coverage_count": "",
            "masked_skipped_short": "",
        }
    return {
        "record_type": "metric",
        "version": version,
        "scope": scope,
        "disease": "",
        "questions": len(subset),
        "top1_accuracy": sum(row[version + "_top1_correct"] for row in subset) / len(subset),
        "recall_at_3": sum(row[version + "_recall_at_3"] for row in subset) / len(subset),
        "mrr": sum(row[version + "_mrr"] for row in subset) / len(subset),
        "coverage_count": "",
        "masked_skipped_short": "",
    }


def fmt_pct(value) -> str:
    if value in ("", None):
        return "NA"
    return f"{100.0 * float(value):.2f}%"


def fmt_num(value) -> str:
    if value in ("", None):
        return "NA"
    return f"{float(value):.4f}"


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    for path in (QUESTIONS_OUT, RESULTS_OUT, SUMMARY_OUT):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with QA_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        qa_rows = list(csv.DictReader(handle))
    with KB_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        kb_row_count = sum(1 for _ in csv.DictReader(handle))
    if kb_row_count != 133:
        raise RuntimeError(f"Expected 133 KB rows, found {kb_row_count}")

    retriever = HybridRetriever(str(KB_PATH))
    if len(retriever.documents) != 17:
        raise RuntimeError(f"Expected 17 KB documents, found {len(retriever.documents)}")

    result_rows = []
    status_counts = Counter()
    coverage_by_crop = Counter()
    matched_disease_counts = Counter()
    masked_short_by_crop = Counter()
    for question_id, qa_row in enumerate(qa_rows, start=1):
        crop = str(qa_row.get("Crop", "")).strip()
        question = str(qa_row.get("Question", ""))
        status, own_matches, other_matches = classify_question(crop, question)
        all_matches = matched_rules(question)
        status_counts[status] += 1
        if own_matches:
            coverage_by_crop[crop] += 1
        for rule in all_matches:
            matched_disease_counts[rule.disease] += 1

        row = {
            "question_id": question_id,
            "Crop": crop,
            "Question": question,
            "match_status": status,
            "matched_diseases": json.dumps([rule.disease for rule in all_matches], ensure_ascii=False),
            "own_crop_matches": json.dumps([rule.disease for rule in own_matches], ensure_ascii=False),
            "other_crop_matches": json.dumps([rule.disease for rule in other_matches], ensure_ascii=False),
            "weak_reference_disease": own_matches[0].disease if status == "eligible" else "",
            "eligible": status == "eligible",
            "normal_evaluated": False,
            "normal_top1_disease": "",
            "normal_top1_score": "",
            "normal_top1_correct": False,
            "normal_target_rank": "",
            "normal_recall_at_3": False,
            "normal_mrr": "",
            "normal_top3_documents": "",
            "masked_evaluated": False,
            "masked_question": "",
            "masked_word_count": "",
            "masked_skipped_short": False,
            "masked_top1_disease": "",
            "masked_top1_score": "",
            "masked_top1_correct": False,
            "masked_target_rank": "",
            "masked_recall_at_3": False,
            "masked_mrr": "",
            "masked_top3_documents": "",
        }

        if status == "eligible":
            rule = own_matches[0]
            normal = rank_question(retriever, crop, question, rule.disease)
            row.update({"normal_evaluated": True})
            row.update({"normal_" + key: value for key, value in normal.items()})

            masked_question = mask_disease_name(question, rule)
            remaining_words = word_count(masked_question)
            row["masked_question"] = masked_question
            row["masked_word_count"] = remaining_words
            if remaining_words < 5:
                row["masked_skipped_short"] = True
                masked_short_by_crop[crop] += 1
            else:
                masked = rank_question(retriever, crop, masked_question, rule.disease)
                row["masked_evaluated"] = True
                row.update({"masked_" + key: value for key, value in masked.items()})

        result_rows.append(row)

    question_fields = [
        "question_id", "Crop", "Question", "match_status", "matched_diseases",
        "own_crop_matches", "other_crop_matches", "weak_reference_disease", "eligible",
        "normal_evaluated", "normal_top1_disease", "normal_top1_score", "normal_top1_correct",
        "normal_target_rank", "normal_recall_at_3", "normal_mrr", "normal_top3_documents",
        "masked_evaluated", "masked_question", "masked_word_count", "masked_skipped_short",
        "masked_top1_disease", "masked_top1_score", "masked_top1_correct", "masked_target_rank",
        "masked_recall_at_3", "masked_mrr", "masked_top3_documents",
    ]
    write_csv(QUESTIONS_OUT, result_rows, question_fields)

    scopes = ["Overall", "Potato", "Tomato", "Rice"]
    metric_rows = []
    for version in ("normal", "masked"):
        for scope in scopes:
            metric_rows.append(metric_summary(result_rows, version, scope))

    coverage_rows = []
    for scope in scopes:
        coverage_rows.append({
            "record_type": "coverage",
            "version": "A_style",
            "scope": scope,
            "disease": "",
            "questions": len(qa_rows) if scope == "Overall" else sum(1 for row in qa_rows if row.get("Crop", "").strip() == scope),
            "top1_accuracy": "",
            "recall_at_3": "",
            "mrr": "",
            "coverage_count": sum(coverage_by_crop.values()) if scope == "Overall" else coverage_by_crop[scope],
            "masked_skipped_short": "",
        })

    disease_rows = []
    for rule in RULES:
        for crop in rule.crops:
            subset = [
                row for row in result_rows
                if row["eligible"] and row["masked_evaluated"]
                and row["Crop"] == crop and row["weak_reference_disease"] == rule.disease
            ]
            disease_rows.append({
                "record_type": "masked_per_disease",
                "version": "masked",
                "scope": crop,
                "disease": rule.disease,
                "questions": len(subset),
                "top1_accuracy": (sum(row["masked_top1_correct"] for row in subset) / len(subset)) if subset else "",
                "recall_at_3": (sum(row["masked_recall_at_3"] for row in subset) / len(subset)) if subset else "",
                "mrr": (sum(row["masked_mrr"] for row in subset) / len(subset)) if subset else "",
                "coverage_count": "",
                "masked_skipped_short": "",
            })

    results_fields = [
        "record_type", "version", "scope", "disease", "questions", "top1_accuracy",
        "recall_at_3", "mrr", "coverage_count", "masked_skipped_short",
    ]
    write_csv(RESULTS_OUT, metric_rows + coverage_rows + disease_rows, results_fields)

    eligible_rows = [row for row in result_rows if row["eligible"]]
    masked_evaluated_rows = [row for row in result_rows if row["masked_evaluated"]]
    wrong_masked = [row for row in masked_evaluated_rows if not row["masked_top1_correct"]]
    rng = random.Random(EXAMPLE_SEED)
    examples = rng.sample(wrong_masked, min(10, len(wrong_masked)))

    summary = []
    summary.append("Experiment 2 - Retrieval Evaluation (Option B with A-style coverage)")
    summary.append("Run configuration")
    summary.append(f"timestamp_local: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    summary.append(f"script: {Path(__file__).resolve()}")
    summary.append(f"qa_file: {QA_PATH}")
    summary.append(f"kb_file: {KB_PATH}")
    summary.append(f"qa_rows: {len(qa_rows)}")
    summary.append(f"kb_rows: {kb_row_count}")
    summary.append(f"kb_documents: {len(retriever.documents)}")
    summary.append(f"tfidf_word_weight: {WORD_WEIGHT}")
    summary.append(f"tfidf_char_weight: {CHAR_WEIGHT}")
    summary.append("external_calls: 0 (local-only evaluation)")
    summary.append("weak_reference_labels: keyword-based, not verified labels")
    summary.append("")
    summary.append("Eligibility and coverage")
    summary.append("status | count")
    for status in ("eligible", "zero", "multiple", "other_crop_only"):
        summary.append(f"{status} | {status_counts[status]}")
    summary.append("multiple includes any question containing more than one distinct supported disease name; other_crop_only is exactly one supported name belonging to another KB crop.")
    summary.append("")
    summary.append("A-style coverage count: any supported disease keyword belonging to the row's Crop")
    summary.append("scope | total_questions | coverage_count")
    for row in coverage_rows:
        summary.append(f"{row['scope']} | {row['questions']} | {row['coverage_count']}")
    summary.append("")
    summary.append("Retrieval metrics")
    summary.append("version | scope | questions | top1_accuracy | recall_at_3 | mrr")
    for row in metric_rows:
        summary.append(
            f"{row['version']} | {row['scope']} | {row['questions']} | "
            f"{fmt_pct(row['top1_accuracy'])} | {fmt_pct(row['recall_at_3'])} | {fmt_num(row['mrr'])}"
        )
    summary.append("")
    summary.append("Masked short-question skips")
    summary.append(f"overall | {len(eligible_rows) - len(masked_evaluated_rows)}")
    for crop in ("Potato", "Tomato", "Rice"):
        summary.append(f"{crop} | {masked_short_by_crop[crop]}")
    summary.append("")
    summary.append("Masked per-disease metrics")
    summary.append("crop | disease | questions | top1_accuracy | recall_at_3 | mrr")
    for row in disease_rows:
        summary.append(
            f"{row['scope']} | {row['disease']} | {row['questions']} | "
            f"{fmt_pct(row['top1_accuracy'])} | {fmt_pct(row['recall_at_3'])} | {fmt_num(row['mrr'])}"
        )
    summary.append("")
    summary.append("Ten random masked errors (seed 42)")
    summary.append("question_id | masked_question | weak_label | top1_retrieved_document")
    for row in examples:
        summary.append(
            f"{row['question_id']} | {row['masked_question']} | "
            f"{row['weak_reference_disease']} | {row['masked_top1_disease']}"
        )
    summary.append("")
    summary.append("Honest interpretation notes")
    summary.append("- The weak reference is obtained from keyword matching, not a verified disease label.")
    summary.append("- Normal retrieval is circular: questions are built from KB text, so disease information is present in both the question and the KB.")
    summary.append("- Masked retrieval removes disease information by masking the matched disease name and configured short forms; other disease-related or KB-matching words may remain.")
    summary.append("- These metrics measure lexical alignment with KB documents, not diagnosis accuracy, dosage correctness, treatment efficacy, or the hyperbolic component.")
    summary.append("- Recall@3 is computed only where the crop has at least three KB documents; all three current crops meet that condition.")
    summary.append(f"- Masked wrong examples available: {len(wrong_masked)}; reported: {len(examples)}.")

    SUMMARY_OUT.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Wrote {QUESTIONS_OUT}")
    print(f"Wrote {RESULTS_OUT}")
    print(f"Wrote {SUMMARY_OUT}")
    print(f"Eligible rows: {len(eligible_rows)}; masked evaluated: {len(masked_evaluated_rows)}")
    print(f"A-style coverage: {sum(coverage_by_crop.values())}")
    print(f"Dropped: zero={status_counts['zero']}, multiple={status_counts['multiple']}, other_crop_only={status_counts['other_crop_only']}")


if __name__ == "__main__":
    main()
