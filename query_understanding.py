"""
query_understanding.py
-------------------------
Pipeline stage: Text Query -> Query Understanding -> Structured Context

This is the TEXT counterpart to your CNN classifier. The classifier turns a
LEAF PHOTO into (Crop, Disease, Confidence). This file turns a TYPED QUESTION
into the same shape of output, so both paths merge into the same downstream
pipeline (Confidence/Subclass Check -> RAG -> ... -> Recommendation) without
those later stages needing to know which path the input came from.

HOW IT WORKS (4 tries, in order, before giving up)
1. DIRECT DISEASE MENTION: if the farmer's question already names a disease
   that's in your KB (e.g. "leaf blast", "early blight"), use it directly.
   Highest confidence -- no guessing involved.
2. FUZZY DISEASE MENTION: if a disease name is nearly present but contains a
   small spelling error, compare character sequences against the crop's known
   disease names. Only matches at or above a strict threshold are accepted,
   and the result must already exist in the KB.
3. Q&A RETRIEVAL: if no disease is named directly, search your 5,783-row
   Crop_QA_Dataset.csv (same hybrid word+character matching as rag_retrieval.py)
   for the most similar real farmer question, then check if THAT matched
   question/answer mentions a disease name.
4. BROAD CATEGORY: if neither works, return the crop with ALL its possible
   diseases as equal-weight candidates -- same shape as your classifier's
   broad "Fungi" category. This gets handed to weather_candidate_ranking.py
   downstream, exactly like the image path already does.
If the crop itself isn't even mentioned, this returns "out_of_scope" --
that's Band 3 from llm_responder.py, same as an unsupported crop from a photo.
"""

import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_retrieval import normalize, KBDocument
from tamil_glossary import DISEASE_NAMES_TA

CROP_PATTERNS = {
    "Potato": r"\bpotato(es)?\b|உருளைக்கிழங்கு",
    "Tomato": r"\btomato(es)?\b|தக்காளி",
    "Rice": r"\brice\b|\bpaddy\b|நெல்|அரிசி",
}

WORD_WEIGHT = 0.6
CHAR_WEIGHT = 0.4
QA_MATCH_THRESHOLD = 0.25  # below this, a Q&A match is too weak to trust for disease inference

# Words that suggest the question is actually about a disease/pest problem, as opposed
# to a general farming question (fertilizer amounts, varieties, irrigation, etc.). Used
# to avoid wrongly routing non-disease questions into the disease-ranking pipeline.
DISEASE_SIGNAL_WORDS = (
    "disease", "infect", "spray", "pesticide", "fungicide", "fungus", "fungi",
    "blight", "spot", "wilt", "rot", "pest", "insect", "bacteria", "virus",
    "symptom", "yellow", "chlorosis", "lesion", "curl", "scurf", "mold", "mould",
    "blast", "sick", "dying", "drying", "discolor", "discolour", "streak",
    "மஞ்சள்", "புள்ளி", "வாட", "சுருட்ட", "உலர", "நோய்",
)
SYMPTOM_SIGNAL_WORDS = (
    "yellow", "chlorosis", "spot", "stain", "wilt", "wilting", "curl", "curling",
    "dry", "drying", "hole", "lesion", "pale", "mottle", "streak", "discolor",
    "discolour", "droop", "rot", "மஞ்சள", "புள்ளி", "வாட", "சுருட்ட",
    "உலர", "கறை", "துளை",
)


def _has_disease_signal(text: str) -> bool:
    text_l = text.lower()
    return any(word in text_l for word in DISEASE_SIGNAL_WORDS)


def _has_symptom_signal(text: str) -> bool:
    text_l = text.lower()
    return any(
        re.search(rf"\b{re.escape(term)}\w*\b", text_l)
        if term.isascii()
        else term in text
        for term in SYMPTOM_SIGNAL_WORDS
    )


@dataclass
class StructuredContext:
    status: str                              # "direct_match", "qa_inferred", "broad", "general_qa", "out_of_scope"
    crop: Optional[str] = None
    disease: Optional[str] = None             # set when status is direct_match or qa_inferred
    candidate_diseases: list = field(default_factory=list)  # list of (disease, weight) when status == "broad"
    direct_answer: Optional[str] = None        # set when status == "general_qa" -- not a disease question
    confidence_note: str = ""
    matched_question: Optional[str] = None    # for explainability -- "we found a similar question"
    raw_query: str = ""


def detect_crops(text: str) -> list:
    text_l = text.lower()
    return [crop for crop, pat in CROP_PATTERNS.items() if re.search(pat, text_l)]


def detect_disease_mentions(text: str, crop: str, kb_documents: list) -> list:
    text_norm = normalize(text)
    matches = []
    for doc in kb_documents:
        if doc.crop != crop:
            continue
        tamil_disease = DISEASE_NAMES_TA.get(
            f"{doc.crop} {doc.disease}",
            DISEASE_NAMES_TA.get(doc.disease, ""),
        )
        english_disease = normalize(doc.disease)
        english_match = bool(
            english_disease
            and re.search(
                rf"(?<!\w){re.escape(english_disease)}(?!\w)",
                text_norm,
            )
        )
        tamil_match = bool(tamil_disease and tamil_disease in text)
        if (
            english_match
            or tamil_match
        ):
            matches.append(doc.disease)
    return matches


def ambiguous_symptom_crop(
    text: str,
    kb_documents: list,
    declared_crop: Optional[str] = None,
) -> Optional[str]:
    """Return a crop for symptom-only questions that should get a safe broad answer."""
    crops_found = detect_crops(text)
    crop = declared_crop or (crops_found[0] if crops_found else None)
    if crop not in CROP_PATTERNS or not _has_symptom_signal(text):
        return None
    if detect_disease_mentions(text, crop, kb_documents):
        return None
    return crop


def fuzzy_disease_match(text: str, crop: str, kb_documents: list,
                        threshold: float = 0.75) -> tuple[Optional[str], float]:
    """Find a near-match to one known disease name without inventing a label.

    The comparison is performed against token windows from the farmer's text,
    so surrounding words such as "what should I do" do not dilute the score.
    Only disease names already present for the detected crop are considered.
    """
    query_tokens = re.findall(r"[a-z0-9]+", normalize(text))
    if not query_tokens:
        return None, 0.0

    disease_names = sorted({
        doc.disease for doc in kb_documents if doc.crop == crop
    })
    best_name = None
    best_score = 0.0
    for disease in disease_names:
        disease_norm = normalize(disease)
        disease_tokens = disease_norm.split()
        window_size = len(disease_tokens)
        if window_size == 0 or len(query_tokens) < window_size:
            continue
        for start in range(len(query_tokens) - window_size + 1):
            candidate = " ".join(query_tokens[start:start + window_size])
            score = SequenceMatcher(None, candidate, disease_norm).ratio()
            if score > best_score:
                best_name, best_score = disease, score

    if best_score >= threshold:
        return best_name, best_score
    return None, best_score


class QARetriever:
    """Same hybrid (word + character TF-IDF) approach as rag_retrieval.HybridRetriever,
    but indexing your farmer Q&A dataset instead of the treatment KB."""

    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        self.df = df
        texts = (df["Question"].fillna("") + " " + df["Answer"].fillna("")).tolist()
        self.word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
        self.word_matrix = self.word_vectorizer.fit_transform(texts)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.char_matrix = self.char_vectorizer.fit_transform(texts)

    def best_match(self, query: str, crop: str):
        idx = self.df.index[self.df["Crop"] == crop].tolist()
        if not idx:
            return None, 0.0
        word_q = self.word_vectorizer.transform([query])
        char_q = self.char_vectorizer.transform([query])
        word_scores = cosine_similarity(word_q, self.word_matrix[idx]).flatten()
        char_scores = cosine_similarity(char_q, self.char_matrix[idx]).flatten()
        combined = WORD_WEIGHT * word_scores + CHAR_WEIGHT * char_scores
        best_pos = combined.argmax()
        best_score = float(combined[best_pos])
        best_row = self.df.loc[idx[best_pos]]
        return best_row, best_score


def understand_query(text: str, kb_documents: list, qa_retriever: QARetriever) -> StructuredContext:
    crops_found = detect_crops(text)
    if not crops_found:
        return StructuredContext(status="out_of_scope", raw_query=text,
                                  confidence_note="No supported crop (Potato/Tomato/Rice) mentioned in the question.")

    crop = crops_found[0]  # if multiple crops mentioned, handle the first one for now

    # --- Try 1: disease named directly ---
    diseases = detect_disease_mentions(text, crop, kb_documents)
    if diseases:
        return StructuredContext(
            status="direct_match", crop=crop, disease=diseases[0], raw_query=text,
            confidence_note=f"Disease name '{diseases[0]}' found directly in the question.",
        )

    if _has_symptom_signal(text):
        all_diseases = sorted({doc.disease for doc in kb_documents if doc.crop == crop})
        weight = 1.0 / len(all_diseases) if all_diseases else 0.0
        return StructuredContext(
            status="broad",
            crop=crop,
            candidate_diseases=[(disease, weight) for disease in all_diseases],
            raw_query=text,
            confidence_note=(
                "The reported symptom can have several possible causes; "
                "there is not enough information to identify one disease."
            ),
        )

    # --- Try 2: tolerate a small spelling error, but only to a known KB name ---
    fuzzy_disease, fuzzy_score = fuzzy_disease_match(text, crop, kb_documents)
    if fuzzy_disease:
        return StructuredContext(
            status="direct_match", crop=crop, disease=fuzzy_disease, raw_query=text,
            confidence_note=(f"Disease name matched with typo-tolerant character similarity "
                             f"({fuzzy_score:.2f}): '{fuzzy_disease}'."),
        )

    # --- Try 3: infer from most similar real farmer Q&A ---
    best_row, score = qa_retriever.best_match(text, crop)
    if best_row is not None and score >= QA_MATCH_THRESHOLD:
        combined_qa_text = f"{best_row['Question']} {best_row['Answer']}"
        inferred = detect_disease_mentions(combined_qa_text, crop, kb_documents)
        if inferred:
            return StructuredContext(
                status="qa_inferred", crop=crop, disease=inferred[0], raw_query=text,
                matched_question=best_row["Question"],
                confidence_note=f"Inferred from a similar past question (match score {score:.2f}).",
            )

        # Strong match, but neither the farmer's question nor the matched Q&A
        # mentions a disease -- this is very likely a general farming question
        # (fertilizer, variety, irrigation, etc.), NOT a disease case. Answer
        # directly instead of forcing it through disease-candidate ranking.
        if not _has_disease_signal(text) and not _has_disease_signal(combined_qa_text):
            return StructuredContext(
                status="general_qa", crop=crop, raw_query=text,
                direct_answer=best_row["Answer"], matched_question=best_row["Question"],
                confidence_note=f"Not a disease question -- answered directly from a similar past question "
                                 f"(match score {score:.2f}).",
            )

    # --- Try 4: broad category -- hand off all this crop's diseases as equal candidates ---
    # Only reached for things that DO look disease-related (direct signal words present)
    # but couldn't be pinned to one specific disease.
    if not _has_disease_signal(text):
        return StructuredContext(
            status="general_qa", crop=crop, raw_query=text,
            direct_answer=None, matched_question=best_row["Question"] if best_row is not None else None,
            confidence_note="Doesn't look like a disease question, and no close match was found either -- "
                             "ask the farmer to rephrase or give more detail.",
        )
    all_diseases = sorted({doc.disease for doc in kb_documents if doc.crop == crop})
    weight = 1.0 / len(all_diseases) if all_diseases else 0.0
    return StructuredContext(
        status="broad", crop=crop, candidate_diseases=[(d, weight) for d in all_diseases], raw_query=text,
        matched_question=best_row["Question"] if best_row is not None else None,
        confidence_note="No specific disease identified from the question -- passing all "
                         f"{len(all_diseases)} possible {crop} diseases to weather-based ranking.",
    )


# ---------------------------------------------------------------------------
# Demo / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from rag_retrieval import HybridRetriever

    retriever = HybridRetriever("Full_KB_Dataset.csv")
    qa_retriever = QARetriever("Crop_QA_Dataset.csv")

    test_queries = [
        "My rice has leaf blast, what should I spray?",
        "My tomato leaves are turning yellow and wilting, plant looks sick",
        "How much urea should I apply for potato?",
        "My wheat crop has rust, please help",
        "which rice variety is best for my area",
        "my potato leaves got round brown rings and yellowing, what spray is good",
        "tomato leafs are curlng and plant looks sick, plz help",
        "paddy leaves have long brown lesions, what shud i do",
        "potato tubers are rotting after rain, is this a disease",
        "my tomato plants have tiny bugs and speckles under the leafs, which pesticide",
        "rice crop looks sick and leaves are drying from tips, any cure",
        "can i put urea on tomato now or wait till next week",
        "potato leafs have dark patches, what disease is this",
    ]

    for q in test_queries:
        ctx = understand_query(q, retriever.documents, qa_retriever)
        print(f"Query: {q}")
        print(f"  status: {ctx.status}")
        print(f"  crop: {ctx.crop}, disease: {ctx.disease}")
        if ctx.candidate_diseases:
            print(f"  candidates: {ctx.candidate_diseases}")
        print(f"  note: {ctx.confidence_note}")
        if ctx.matched_question:
            print(f"  similar past question: {ctx.matched_question}")
        if ctx.direct_answer:
            print(f"  direct answer: {ctx.direct_answer[:150]}")
        print()
