"""
rag_retrieval.py
-----------------
Stage in the pipeline: Hybrid RAG -> Evidence Retrieval -> Evidence Verification

WHAT THIS FILE DOES
1. Loads Full_KB_Dataset.csv and groups it into one "document" per (Crop, Disease)
   pair (each document holds symptoms / favourable / pesticides / physical_biological
   / preventive text, plus source + dosage_verified info).
2. Given a Crop + one or more candidate Disease names, applies a HARD
   Crop+Disease filter before exposing any treatment text. A specific query must
   match an existing normalized Crop+Disease key; a similarity score is never
   treated as evidence verification. Broad candidate weights are used only to
   decide whether the disease identification is sufficiently resolved.
3. Verifies that the selected exact document exists and contains the local
   evidence. If the exact combination is absent, it ABSTAINS instead of using a
   neighboring disease's treatment text.

WHY HYBRID (AND NOT A HEAVY EMBEDDING MODEL) HERE
The knowledge base is small and structured (currently ~20 distinct Crop+Disease
entries). A full sentence-embedding model (e.g. sentence-transformers) would work
too, but it pulls in PyTorch and a model download for a problem this size doesn't
need it. TF-IDF word + character n-grams give fast, fully-offline, easy-to-debug
matching that's plenty for name-variant matching ("Bacterial Leaf Blight" vs
"bacterial_leaf_blight"). If the KB grows to hundreds of diseases with messier
free-text descriptions, swapping in a real embedding model here is a contained
change -- see the NOTE at the bottom of this file.

HOW TO RUN A QUICK TEST
    python rag_retrieval.py
This runs the demo block at the bottom of the file with a few example queries.
"""

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dose_gate import sanitize


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Below this combined similarity score, we don't trust the match -> abstain.
# Tune this by running test queries and checking the "why" printed by verify().
CONFIDENCE_THRESHOLD = 0.30

# How much weight to give word-level vs character-level similarity when
# combining them into one score.
WORD_WEIGHT = 0.6
CHAR_WEIGHT = 0.4

FEATURE_CATEGORIES = [
    "symptoms", "favourable", "pesticides", "physical_biological", "preventive",
    "cause", "application_schedule", "stage_advice", "phi_safety",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class KBDocument:
    crop: str
    disease: str
    sections: dict = field(default_factory=dict)      # e.g. {"symptoms": "...", "pesticides": "..."}
    sources: list = field(default_factory=list)         # sources seen across this disease's rows
    dosage_notes: list = field(default_factory=list)    # Dosage_Verified values seen across rows
    feature_dosage: dict = field(default_factory=dict)  # e.g. {"pesticides": "Available - see Description"} -- per-category, more precise than dosage_notes
    gated_features: list = field(default_factory=list)  # sections sanitized because their dose status was not verified

    @property
    def combined_text(self) -> str:
        """One text blob used for retrieval matching (not shown to the farmer)."""
        parts = [self.crop, self.disease] + list(self.sections.values())
        return " ".join(p for p in parts if p)


@dataclass
class RetrievalResult:
    document: Optional[KBDocument]
    score: float
    method: str          # "exact_match", "weighted_candidate", or "no_match"
    query_disease: str    # the disease name that was actually queried for this result
    candidate_weight: Optional[float] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Lowercase, swap underscores/hyphens for spaces, collapse whitespace.
    Makes 'bacterial_leaf_blight' and 'Bacterial Leaf Blight' compare equal."""
    if not text:
        return ""
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.lower().split())


# ---------------------------------------------------------------------------
# Main retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    def __init__(self, csv_path: str):
        self.documents: list[KBDocument] = []
        self._load(csv_path)
        self._build_index()

    def _load(self, csv_path: str):
        df = pd.read_csv(csv_path)
        required_cols = {"Crop", "Disease", "Features", "Description", "Source", "Dosage_Verified"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Full_KB_Dataset.csv is missing expected columns: {missing}")

        grouped: dict[tuple, KBDocument] = {}
        for _, row in df.iterrows():
            crop = str(row["Crop"]).strip()
            disease = str(row["Disease"]).strip()
            # NOTE: feature category names (symptoms/pesticides/etc.) are stable,
            # exact dictionary keys -- NOT free text that should be fuzzy-normalized
            # like disease names are. Using normalize() here used to turn
            # "physical_biological" into "physical biological" (underscore -> space),
            # which silently broke every exact-string lookup for that category
            # elsewhere in the codebase. Just lowercase + strip whitespace instead.
            feature = str(row["Features"]).strip().lower()
            description = str(row["Description"]).strip() if pd.notna(row["Description"]) else ""
            source = str(row["Source"]).strip() if pd.notna(row["Source"]) else ""
            dosage = str(row["Dosage_Verified"]).strip() if pd.notna(row["Dosage_Verified"]) else ""
            sanitized_description = sanitize(feature, description, dosage)

            key = (crop, disease)
            if key not in grouped:
                grouped[key] = KBDocument(crop=crop, disease=disease)
            doc = grouped[key]

            if feature and sanitized_description:
                # If a feature category is unrecognized, still keep it rather than
                # silently dropping data -- just note it under its own key.
                doc.sections[feature] = sanitized_description
            if feature and sanitized_description != description and feature not in doc.gated_features:
                doc.gated_features.append(feature)
            if source and source not in doc.sources:
                doc.sources.append(source)
            if dosage and dosage not in doc.dosage_notes:
                doc.dosage_notes.append(dosage)
            if feature and dosage:
                doc.feature_dosage[feature] = dosage

        self.documents = list(grouped.values())
        if not self.documents:
            raise ValueError("No rows loaded from Full_KB_Dataset.csv -- check the file path/content.")

    def _build_index(self):
        # One combined-text string per document, used for both vectorizers below.
        texts = [doc.combined_text for doc in self.documents]

        self.word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
        self.word_matrix = self.word_vectorizer.fit_transform(texts)

        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.char_matrix = self.char_vectorizer.fit_transform(texts)

    def _crop_indices(self, crop: str) -> list[int]:
        crop_norm = normalize(crop)
        return [i for i, doc in enumerate(self.documents) if normalize(doc.crop) == crop_norm]

    def _exact_match(self, crop: str, disease: str) -> Optional[KBDocument]:
        crop_norm, disease_norm = normalize(crop), normalize(disease)
        for doc in self.documents:
            if normalize(doc.crop) == crop_norm and normalize(doc.disease) == disease_norm:
                return doc
        return None

    def retrieve(self, crop: str, disease_query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Return treatment evidence only for an exact normalized Crop+Disease key.

        The TF-IDF matrices remain available for diagnostics, but a neighboring
        disease is never returned as treatment evidence for a non-matching query.
        """

        # 1) Fast path: exact match, no scoring needed.
        exact = self._exact_match(crop, disease_query)
        if exact is not None:
            return [RetrievalResult(document=exact, score=1.0, method="exact_match", query_disease=disease_query)]
        return [RetrievalResult(document=None, score=0.0, method="no_match", query_disease=disease_query)]

    def retrieve_best_of_candidates(
        self, crop: str, disease_candidates: list[tuple[str, float]], top_k: int = 3
    ) -> list[RetrievalResult]:
        """For cases like the weather-based candidate ranking script, where the
        classifier only gave a broad category (e.g. 'Fungi') and you have several
        candidate diseases each with a weather-based confidence weight.
        disease_candidates: list of (disease_name, weather_weight) pairs, weights
        should sum to ~1.0 (they don't have to be exact)."""
        all_results = []
        for disease_name, weather_weight in disease_candidates:
            exact = self._exact_match(crop, disease_name)
            if exact is None:
                all_results.append(RetrievalResult(
                    document=None, score=0.0, method="no_match", query_disease=disease_name,
                    candidate_weight=float(weather_weight),
                ))
                continue
            # The weight ranks already-known exact candidates. It is not a
            # similarity score and is not evidence verification.
            all_results.append(RetrievalResult(
                document=exact,
                score=float(weather_weight),
                method="weighted_candidate",
                query_disease=disease_name,
                candidate_weight=float(weather_weight),
            ))
        all_results.sort(key=lambda r: r.score, reverse=True)
        return all_results[:top_k]


# ---------------------------------------------------------------------------
# Evidence verification
# ---------------------------------------------------------------------------

@dataclass
class EvidenceVerdict:
    status: str            # "verified" or "abstain"
    reason: str
    result: Optional[RetrievalResult]
    evidence_status: str = "unverified"  # "kb_verified" only for an exact local document
    identification_score: Optional[float] = None  # candidate ranking support, not evidence confidence


def verify_evidence(results: list[RetrievalResult], threshold: float = CONFIDENCE_THRESHOLD) -> EvidenceVerdict:
    """Verify local evidence independently from retrieval similarity.

    `threshold` applies only to the identification weight of a broad candidate
    set. It is never applied to a TF-IDF score and never establishes evidence
    validity. Evidence is verified only when the exact Crop+Disease document
    exists in the local KB.
    """
    if not results or results[0].document is None:
        return EvidenceVerdict(
            status="abstain",
            reason="No exact Crop+Disease entry exists in the local knowledge base.",
            result=None,
        )

    top = results[0]
    if top.method == "exact_match":
        return EvidenceVerdict(
            status="verified",
            reason="Exact Crop+Disease entry found in local knowledge base.",
            result=top,
            evidence_status="kb_verified",
        )

    if top.method == "weighted_candidate":
        candidate_weight = top.candidate_weight if top.candidate_weight is not None else top.score
        if candidate_weight >= threshold:
            return EvidenceVerdict(
                status="verified",
                reason=(
                    f"Exact Crop+Disease entry found in local knowledge base; candidate "
                    f"selection weight was {candidate_weight:.2f} and was not used as evidence verification."
                ),
                result=top,
                evidence_status="kb_verified",
                identification_score=candidate_weight,
            )
        return EvidenceVerdict(
            status="abstain",
            reason=(
                f"No disease candidate was identified with sufficient support; top candidate "
                f"weight was {candidate_weight:.2f}. Local treatment evidence was not used."
            ),
            result=top,
            evidence_status="kb_verified",
            identification_score=candidate_weight,
        )

    return EvidenceVerdict(
        status="abstain",
        reason="The local result was not an exact Crop+Disease entry. Refusing to use another disease's evidence.",
        result=None,
    )


# ---------------------------------------------------------------------------
# One-call convenience function (what the next pipeline stage should import)
# ---------------------------------------------------------------------------

def get_evidence(
    retriever: HybridRetriever,
    crop: str,
    disease: Optional[str] = None,
    disease_candidates: Optional[list[tuple[str, float]]] = None,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> EvidenceVerdict:
    """Main entry point. Pass either a single `disease` name (typical case) or a
    `disease_candidates` list (broad-category case, e.g. from the weather script)."""
    if disease_candidates:
        results = retriever.retrieve_best_of_candidates(crop, disease_candidates)
    elif disease:
        results = retriever.retrieve(crop, disease)
    else:
        raise ValueError("Provide either `disease` or `disease_candidates`.")

    return verify_evidence(results, threshold=threshold)


# ---------------------------------------------------------------------------
# NOTE: upgrading to a real embedding model later
# ---------------------------------------------------------------------------
# If the KB grows large enough that TF-IDF stops being precise enough, swap the
# _build_index / retrieve methods to use sentence-transformers embeddings +
# cosine similarity instead of the two TF-IDF matrices. The rest of this file
# (grouping, exact-match fast path, verify_evidence, get_evidence) stays the
# same -- only the scoring internals inside HybridRetriever change.


# ---------------------------------------------------------------------------
# Demo / self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    retriever = HybridRetriever("Full_KB_Dataset.csv")
    print(f"Loaded {len(retriever.documents)} crop+disease entries from the KB.\n")

    test_cases = [
        {"label": "Exact match", "crop": "Rice", "disease": "Leaf Blast"},
        {"label": "Classifier-style naming (underscores)", "crop": "Rice", "disease": "bacterial_leaf_blight"},
        {"label": "Broad category from weather script", "crop": "Potato",
         "disease_candidates": [("Early Blight", 0.6), ("Late Blight", 0.3), ("Black Scurf", 0.1)]},
        {"label": "Unknown in-scope disease (should abstain)", "crop": "Tomato", "disease": "Mystery Wilt"},
        {"label": "Nonsense input (should abstain)", "crop": "Tomato", "disease": "asdkfjasldkfj"},
    ]

    for case in test_cases:
        label = case.pop("label")
        verdict = get_evidence(retriever, **case)
        print(f"--- {label} ---")
        print(f"  status : {verdict.status}")
        print(f"  reason : {verdict.reason}")
        if verdict.result and verdict.result.document:
            print(f"  matched: {verdict.result.document.crop} / {verdict.result.document.disease}")
            print(f"  sources: {verdict.result.document.sources}")
        print()
