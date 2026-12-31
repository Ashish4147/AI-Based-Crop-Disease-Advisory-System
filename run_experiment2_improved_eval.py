"""Evaluation-only Experiment 2 improvement diagnostic.

This keeps the production retriever unchanged.  It reuses the existing KB
document construction and existing full-document TF-IDF representation, then
adds two evaluation-only signals:

1. conservative spelling/word-form normalization for farmer questions;
2. section-aware word/character TF-IDF scoring blended with the existing
   combined-document score.

The weak keyword labels and the eligibility rules come from the existing
run_experiment2_retrieval.py evaluator.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_retrieval import CHAR_WEIGHT, FEATURE_CATEGORIES, WORD_WEIGHT, HybridRetriever, normalize
from run_experiment2_retrieval import (
    RULES,
    QA_PATH,
    KB_PATH,
    classify_question,
    mask_disease_name,
    word_count,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "experiment_results_v4"
RESULTS_OUT = OUTPUT_DIR / "exp2_results_v4_improved.csv"
SUMMARY_OUT = OUTPUT_DIR / "exp2_summary_v4_improved.txt"

NORMALIZATION_RULES = (
    (r"\bcontrl\b", "control"),
    (r"\bquerry\b", "query"),
    (r"\bdiease\b", "disease"),
    (r"\baattack\b", "attack"),
    (r"\bfunagl\b", "fungal"),
    (r"\bmanagment\b", "management"),
    (r"\bcontol\b", "control"),
    (r"\breccomended\b", "recommended"),
)

SECTION_WEIGHT = {
    "symptoms": 1.25,
    "cause": 1.15,
    "stage_advice": 1.00,
    "favourable": 0.95,
    "pesticides": 1.00,
    "physical_biological": 1.00,
    "preventive": 1.00,
    "application_schedule": 0.85,
    "phi_safety": 0.75,
}


def normalize_query_text(text: str) -> str:
    value = text
    for pattern, replacement in NORMALIZATION_RULES:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", value).strip()


class SectionIndex:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.indices = {}
        for section in FEATURE_CATEGORIES:
            texts = [doc.sections.get(section, "") for doc in retriever.documents]
            if not any(texts):
                continue
            word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
            char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self.indices[section] = {
                "word_vectorizer": word_vectorizer,
                "word_matrix": word_vectorizer.fit_transform(texts),
                "char_vectorizer": char_vectorizer,
                "char_matrix": char_vectorizer.fit_transform(texts),
            }

    @staticmethod
    def intent_weights(question: str) -> dict[str, float]:
        lowered = question.lower()
        symptom_intent = bool(re.search(r"\b(symptom|sign|identify|characteristic|look|appear|cause)\b", lowered))
        treatment_intent = bool(re.search(r"\b(control|spray|pesticide|treat|management|manage|remedy|prevent)\b", lowered))
        weights = dict(SECTION_WEIGHT)
        if symptom_intent:
            for section in ("symptoms", "cause", "stage_advice"):
                weights[section] *= 1.35
        if treatment_intent:
            for section in ("pesticides", "physical_biological", "preventive", "application_schedule"):
                weights[section] *= 1.25
        return weights

    def scores(self, question: str):
        retriever = self.retriever
        word_query = retriever.word_vectorizer.transform([question])
        char_query = retriever.char_vectorizer.transform([question])
        full_word = cosine_similarity(word_query, retriever.word_matrix).ravel()
        full_char = cosine_similarity(char_query, retriever.char_matrix).ravel()
        full_score = WORD_WEIGHT * full_word + CHAR_WEIGHT * full_char

        weights = self.intent_weights(question)
        section_score = [0.0] * len(retriever.documents)
        section_weight = [0.0] * len(retriever.documents)
        for section, index in self.indices.items():
            word = index["word_vectorizer"].transform([question])
            char = index["char_vectorizer"].transform([question])
            values = WORD_WEIGHT * cosine_similarity(word, index["word_matrix"]).ravel()
            values += CHAR_WEIGHT * cosine_similarity(char, index["char_matrix"]).ravel()
            weight = weights.get(section, 1.0)
            for position, value in enumerate(values):
                section_score[position] += weight * float(value)
                section_weight[position] += weight
        for position in range(len(section_score)):
            if section_weight[position]:
                section_score[position] /= section_weight[position]

        # The existing combined-document score remains the dominant signal;
        # the section score is an evaluation-only complementary reranker.
        return 0.45 * full_score + 0.55 * np.asarray(section_score, dtype=float)


def rank(section_index: SectionIndex, crop: str, question: str, disease: str) -> dict:
    scores = section_index.scores(question)
    crop_indices = section_index.retriever._crop_indices(crop)
    ranked = sorted(crop_indices, key=lambda index: (-float(scores[index]), index))
    docs = section_index.retriever.documents
    target = normalize(disease)
    target_rank = next(
        (position for position, index in enumerate(ranked, start=1)
         if normalize(docs[index].disease) == target),
        None,
    )
    top = docs[ranked[0]]
    return {
        "top1": top.disease,
        "correct": normalize(top.disease) == target,
        "rank": target_rank,
        "recall3": target_rank is not None and target_rank <= 3,
        "mrr": 1.0 / target_rank if target_rank else 0.0,
    }


def metric(rows: list[dict], version: str, scope: str) -> dict:
    subset = [
        row for row in rows
        if row["eligible"] and row[version + "_evaluated"]
        and (scope == "Overall" or row["Crop"] == scope)
    ]
    if not subset:
        return {"version": version, "scope": scope, "n": 0, "top1": "", "recall3": "", "mrr": ""}
    return {
        "version": version,
        "scope": scope,
        "n": len(subset),
        "top1": sum(row[version + "_correct"] for row in subset) / len(subset),
        "recall3": sum(row[version + "_recall3"] for row in subset) / len(subset),
        "mrr": sum(row[version + "_mrr"] for row in subset) / len(subset),
    }


def pct(value) -> str:
    return "NA" if value in ("", None) else f"{100 * float(value):.2f}%"


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["record_type", "version", "scope", "disease", "n", "top1", "recall3", "mrr"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if RESULTS_OUT.exists() or SUMMARY_OUT.exists():
        raise FileExistsError("Refusing to overwrite improved Experiment 2 outputs")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with QA_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        qa_rows = list(csv.DictReader(handle))
    with KB_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        kb_rows = list(csv.DictReader(handle))
    if len(kb_rows) != 133:
        raise RuntimeError(f"Expected 133 KB rows, found {len(kb_rows)}")

    retriever = HybridRetriever(str(KB_PATH))
    if len(retriever.documents) != 17:
        raise RuntimeError(f"Expected 17 KB documents, found {len(retriever.documents)}")
    section_index = SectionIndex(retriever)

    rows = []
    skipped_masked = Counter()
    for question_id, qa in enumerate(qa_rows, start=1):
        crop = qa["Crop"].strip()
        question = qa["Question"]
        status, own, _ = classify_question(crop, question)
        row = {
            "question_id": question_id,
            "Crop": crop,
            "eligible": status == "eligible",
            "disease": own[0].disease if status == "eligible" else "",
            "normal_evaluated": False,
            "normal_correct": False,
            "normal_recall3": False,
            "normal_mrr": 0.0,
            "masked_evaluated": False,
            "masked_correct": False,
            "masked_recall3": False,
            "masked_mrr": 0.0,
        }
        if status == "eligible":
            disease = own[0].disease
            normal = rank(section_index, crop, normalize_query_text(question), disease)
            row.update({"normal_evaluated": True, "normal_correct": normal["correct"],
                        "normal_recall3": normal["recall3"], "normal_mrr": normal["mrr"]})
            masked = mask_disease_name(question, own[0])
            masked = normalize_query_text(masked)
            if word_count(masked) >= 5:
                result = rank(section_index, crop, masked, disease)
                row.update({"masked_evaluated": True, "masked_correct": result["correct"],
                            "masked_recall3": result["recall3"], "masked_mrr": result["mrr"]})
            else:
                skipped_masked[crop] += 1
        rows.append(row)

    records = []
    for version in ("normal", "masked"):
        for scope in ("Overall", "Potato", "Tomato", "Rice"):
            m = metric(rows, version, scope)
            records.append({"record_type": "metric", "version": version, "scope": scope,
                            "disease": "", "n": m["n"], "top1": m["top1"],
                            "recall3": m["recall3"], "mrr": m["mrr"]})
    write_csv(RESULTS_OUT, records)

    lines = [
        "Experiment 2 improved evaluation diagnostic",
        "run_config",
        f"timestamp_local: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"script: {Path(__file__).resolve()}",
        f"qa_rows: {len(qa_rows)}",
        f"kb_rows: {len(kb_rows)}",
        f"kb_documents: {len(retriever.documents)}",
        "external_calls: 0",
        "production_retrieval_modified: no",
        "normalization: conservative spelling corrections only",
        "section_blend: 45% existing combined-document score + 55% section-aware score",
        "",
        "metric | version | scope | n | top1 | recall_at_3 | mrr",
    ]
    for record in records:
        lines.append(f"metric | {record['version']} | {record['scope']} | {record['n']} | "
                     f"{pct(record['top1'])} | {pct(record['recall3'])} | {record['mrr'] if record['mrr'] != '' else 'NA'}")
    lines.extend([
        "",
        "masked_short_skips",
        f"Overall | {sum(skipped_masked.values())}",
        f"Potato | {skipped_masked['Potato']}",
        f"Tomato | {skipped_masked['Tomato']}",
        f"Rice | {skipped_masked['Rice']}",
        "",
        "This is an evaluation-only diagnostic using weak keyword references. It is not a verified benchmark and does not alter rag_retrieval.py or production ranking logic.",
    ])
    SUMMARY_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_OUT}")
    print(f"Wrote {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
