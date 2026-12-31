"""
test_retrieval_demo.py
------------------------
Run this to see exactly what the RAG + evidence verification stage hands off
to the NEXT stage (Candidate Actions). Unlike the quick self-test at the
bottom of rag_retrieval.py, this prints the full evidence content (symptoms,
pesticides, etc.) so you can sanity-check what a farmer-facing recommendation
would actually be built from.

HOW TO RUN (in VS Code)
1. Open this folder in VS Code.
2. Open a terminal (Terminal > New Terminal).
3. Run: pip install -r requirements.txt
4. Run: python test_retrieval_demo.py
"""

from rag_retrieval import HybridRetriever, get_evidence


def print_verdict(label: str, verdict):
    print("=" * 70)
    print(label)
    print("=" * 70)
    print(f"Status : {verdict.status.upper()}")
    print(f"Reason : {verdict.reason}")

    if verdict.status == "abstain":
        print("-> Downstream action: do NOT recommend a treatment. Escalate to")
        print("   a human expert or ask the farmer for a clearer photo/description.")
        print()
        return

    doc = verdict.result.document
    print(f"Matched: {doc.crop} / {doc.disease}  (score: {verdict.result.score:.2f}, "
          f"method: {verdict.result.method})")
    print(f"Sources: {'; '.join(doc.sources) if doc.sources else 'none recorded'}")
    print(f"Dosage verified: {'; '.join(doc.dosage_notes) if doc.dosage_notes else 'not recorded'}")
    print()
    for section in ["symptoms", "favourable", "pesticides", "physical_biological", "preventive"]:
        if section in doc.sections:
            text = doc.sections[section]
            preview = text if len(text) < 200 else text[:200] + "..."
            print(f"  [{section}] {preview}")
    print()


if __name__ == "__main__":
    retriever = HybridRetriever("Full_KB_Dataset.csv")

    # 1. Typical case: classifier returned a confident, specific disease.
    print_verdict(
        "Case 1: Classifier confident, exact disease name",
        get_evidence(retriever, crop="Rice", disease="Brown Spot"),
    )

    # 2. Classifier's raw label format differs from KB naming.
    print_verdict(
        "Case 2: Classifier label uses underscores (raw model output style)",
        get_evidence(retriever, crop="Rice", disease="leaf_blast"),
    )

    # 3. Classifier only returned a broad category ("Fungi"); weather script
    #    already ranked the real candidates -- this is the actual handoff
    #    format weather_candidate_ranking.py should produce.
    print_verdict(
        "Case 3: Broad category resolved via weather-ranked candidates",
        get_evidence(
            retriever,
            crop="Potato",
            disease_candidates=[("Early Blight", 0.55), ("Late Blight", 0.30), ("Black Scurf", 0.15)],
        ),
    )

    # 4. Unknown in-scope disease -- must abstain, not guess.
    print_verdict(
        "Case 4: Mystery Wilt (unknown disease)",
        get_evidence(retriever, crop="Tomato", disease="Mystery Wilt"),
    )

    # 5. Crop not in the KB at all.
    print_verdict(
        "Case 5: Crop entirely out of scope",
        get_evidence(retriever, crop="Wheat", disease="Rust"),
    )
