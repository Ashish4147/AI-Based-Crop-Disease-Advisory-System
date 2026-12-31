"""
main.py
---------
THE ACTUAL SYSTEM. Run this file to interact with the full pipeline as a
farmer would -- either type a question, or simulate what a photo classifier
would have returned. Everything built so far gets called from here, in order,
using your REAL API keys (Gemini + OpenWeatherMap) via environment variables.

REQUIRED ENVIRONMENT VARIABLES (set these before running)
  GEMINI_API_KEY        -- from https://aistudio.google.com/apikey
  OPENWEATHER_API_KEY   -- from https://openweathermap.org/api
  FARM_LATITUDE         -- farm latitude for rain-timing advice
  FARM_LONGITUDE        -- farm longitude for rain-timing advice

HOW TO RUN
  python main.py
"""

import os
import sys

# Keep routine TensorFlow startup logs out of the farmer-facing terminal output.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from rag_retrieval import HybridRetriever, get_evidence
from query_understanding import QARetriever, understand_query
from recommendation_engine import build_recommendation, print_recommendation
from weather_provider import OpenWeatherMapProvider, MockWeatherProvider
from llm_responder import (
    GeminiClient,
    MockLLMClient,
    LLMConfig,
    generate_response,
    generate_healthy_response,
)
from image_classifier import ImageClassifier
from weather_candidate_ranking import rank_candidates
from nasa_power_client import NASAPowerClient
from web_evidence import format_authorized_sources, retrieve_missing_web_evidence
from safety_policy import (
    append_healthy_caveat,
    build_unconfirmed_response,
    order_candidates_by_classifier_confidence,
)


def load_llm_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("[WARNING] GEMINI_API_KEY not set -- using MOCK LLM responses (not real answers).")
        print("          Set it with:  $env:GEMINI_API_KEY = \"your-key\"   (PowerShell)\n")
        return MockLLMClient()
    return GeminiClient(LLMConfig(api_key=key))


def load_weather_client():
    key = os.environ.get("OPENWEATHER_API_KEY")
    if not key:
        print("[WARNING] OPENWEATHER_API_KEY not set -- using MOCK weather (not real forecast).")
        print("          Set it with:  $env:OPENWEATHER_API_KEY = \"your-key\"   (PowerShell)\n")
        return MockWeatherProvider(rain_expected=False)
    return OpenWeatherMapProvider(api_key=key)


def get_farmer_location():
    lat_text = os.environ.get("FARM_LATITUDE")
    lon_text = os.environ.get("FARM_LONGITUDE")

    if not lat_text or not lon_text:
        print("[ERROR] FARM_LATITUDE and FARM_LONGITUDE must be set in .env.")
        print("        Example: FARM_LATITUDE=11.0168")
        print("                 FARM_LONGITUDE=76.9558")
        sys.exit(1)

    try:
        lat = float(lat_text)
        lon = float(lon_text)
    except ValueError:
        print("[ERROR] FARM_LATITUDE and FARM_LONGITUDE must be valid decimal numbers.")
        sys.exit(1)

    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        print("[ERROR] FARM_LATITUDE must be between -90 and 90, and ")
        print("        FARM_LONGITUDE must be between -180 and 180.")
        sys.exit(1)

    return lat, lon


def resolve_broad_candidates(crop, candidate_diseases, retriever, lat, lon, hyperbolic_embedder=None):
    """candidate_diseases comes in as equal-weighted (disease, weight) pairs
    from query_understanding.py / image_classifier.py's broad-category
    fallback. This re-ranks them using REAL recent weather from NASA POWER
    (which disease's favourable conditions actually match what's happening
    at this farm right now) instead of leaving them flat/equal-weighted,
    which was a real gap -- the old code claimed to use weather ranking here
    but never actually called it. When hyperbolic_embedder is given (trained
    once at startup, see __main__ below), it's blended in as an additional
    hierarchical-typicality signal -- this is what makes "Hyperbolic RAG"
    an honest claim: the trained embedder is actually invoked here, not just
    sitting unused in a separate file."""
    disease_names = [d for d, _ in candidate_diseases]
    try:
        nasa_client = NASAPowerClient()
        weather_df = nasa_client.get_recent_weather(lat, lon)
        ranked = rank_candidates(crop, disease_names, retriever.documents, weather_df,
                                  hyperbolic_embedder=hyperbolic_embedder)
        signal_desc = "NASA POWER weather + hyperbolic hierarchy" if hyperbolic_embedder else "NASA POWER weather only"
        print(f"  [Candidate ranking] Used real {signal_desc} to re-rank "
              f"{len(ranked)} candidates for {crop}.")
        return ranked
    except RuntimeError as e:
        print(f"  [Weather-based ranking] Could not reach NASA POWER ({e}) -- "
              f"falling back to equal-weighted candidates.")
        return candidate_diseases


def print_recommendation_sources(recommendation, evidence_verdict=None,
                                 classifier_confidence=None, web_evidence=None):
    """Show evidence provenance separately from the conversational answer.

    Similarity/candidate scores are never labeled as evidence verification.
    """
    if not recommendation or recommendation.status != "recommend":
        return

    if evidence_verdict is not None:
        if evidence_verdict.evidence_status == "kb_verified":
            print("\nEvidence: exact Crop+Disease local record")
        if evidence_verdict.identification_score is not None:
            print(f"Candidate selection support: {evidence_verdict.identification_score:.2f} "
                  "(not evidence verification)")
    if classifier_confidence is not None:
        print(f"Classifier confidence: {classifier_confidence:.2f}")

    print("Source: Local Agricultural Knowledge Base")

    if recommendation.selected_action:
        sel = recommendation.selected_action
        print(f"Selected action: [{sel.action_type}] (score {sel.score:.2f} -- "
              f"{'; '.join(sel.score_breakdown)})")
        for c in recommendation.candidate_actions:
            if c is not sel and not c.feasible:
                print(f"  Rejected: [{c.action_type}] -- {c.infeasible_reason}")

    unique_sources = []
    for source_group in recommendation.sources or []:
        for source in source_group.split(";"):
            source = source.strip()
            if source and source not in unique_sources:
                unique_sources.append(source)

    if unique_sources:
        print("\nSources for this treatment advice:")
        for source in unique_sources:
            print(f"  - {source}")

    for claim in getattr(web_evidence, "claims", []) or []:
        print(f"  - [WEB VERIFIED] {claim.source_title} ({claim.source_organization}): {claim.source_url}")
    if web_evidence is not None and getattr(web_evidence, "status", "") == "web_verified":
        authorized_sources = format_authorized_sources(web_evidence)
        if authorized_sources:
            print("\n" + authorized_sources)


def clean_photo_path(raw_path):
    """Accept a pasted Windows path with or without surrounding quotes."""
    image_path = raw_path.strip()
    if len(image_path) >= 2 and image_path[0] == image_path[-1] and image_path[0] in ('"', "'"):
        image_path = image_path[1:-1].strip()
    return image_path


def handle_text_query(text, retriever, qa_retriever, weather_client, llm_client, lat, lon, hyperbolic_embedder=None):
    ctx = understand_query(text, retriever.documents, qa_retriever)
    print(f"\n[Query Understanding] status={ctx.status}, crop={ctx.crop}, disease={ctx.disease}")
    print(f"  {ctx.confidence_note}")

    if ctx.status == "out_of_scope":
        print("\n--- FINAL ANSWER ---")
        print("Sorry, this system currently only supports Potato, Tomato, and Rice. "
              "Please consult your local agricultural extension officer for other crops.")
        return

    if ctx.status == "general_qa":
        print("\n--- FINAL ANSWER ---")
        if ctx.direct_answer:
            print(ctx.direct_answer)
        else:
            print("I couldn't find a confident answer to that. Could you add more detail "
                  "(e.g. which crop, what symptoms, how long has it been happening)?")
        return

    if ctx.status in ("direct_match", "qa_inferred"):
        verdict = get_evidence(retriever, crop=ctx.crop, disease=ctx.disease)
    else:  # "broad"
        ranked = resolve_broad_candidates(ctx.crop, ctx.candidate_diseases, retriever, lat, lon,
                                           hyperbolic_embedder=hyperbolic_embedder)
        verdict = get_evidence(retriever, crop=ctx.crop, disease_candidates=ranked)

    rec = build_recommendation(verdict, weather=weather_client, lat=lat, lon=lon)
    web_evidence = retrieve_missing_web_evidence(llm_client, verdict, text)
    print("\n--- FINAL ANSWER ---")
    print(generate_response(verdict, rec, text, llm_client, web_evidence=web_evidence))
    print_recommendation_sources(rec, evidence_verdict=verdict, web_evidence=web_evidence)


def handle_classifier_input(crop, disease, weather_client, llm_client, lat, lon, retriever):
    verdict = get_evidence(retriever, crop=crop, disease=disease)
    rec = build_recommendation(verdict, weather=weather_client, lat=lat, lon=lon)
    fake_question = f"What should I do about {disease} on my {crop}?"
    web_evidence = retrieve_missing_web_evidence(llm_client, verdict, fake_question)
    print("\n--- FINAL ANSWER ---")
    print(generate_response(verdict, rec, fake_question, llm_client, web_evidence=web_evidence))
    print_recommendation_sources(rec, evidence_verdict=verdict, web_evidence=web_evidence)


def handle_image_input(
    image_path,
    farmer_question,
    classifier,
    retriever,
    qa_retriever,
    weather_client,
    llm_client,
    lat,
    lon,
    hyperbolic_embedder=None,
):
    result = classifier.classify_image(image_path)

    if result.status == "not_a_target_leaf":
        print("\n--- FINAL ANSWER ---")
        print(result.note)
        return

    # --- Cross-check against the farmer's typed text (fixes a real gap: the
    # classifier can ONLY ever output its 10 trained classes, so if a farmer
    # photographs a disease it was never trained on, it will force-fit the
    # image into one of the 10 known classes -- possibly confidently wrong.
    # Running text-based detection alongside the photo lets us catch this,
    # instead of purely trusting a classifier that has no way to say
    # "none of my known classes match this." ---
    text_ctx = None
    if farmer_question and farmer_question.strip():
        text_ctx = understand_query(farmer_question, retriever.documents, qa_retriever)

    text_mismatch_note = ""
    if result.status == "broad" and text_ctx is not None and text_ctx.status in ("direct_match", "qa_inferred") \
            and text_ctx.crop == result.crop:
        # Classifier itself was uncertain, AND the farmer's own words point to a
        # specific, real disease in our KB -- prefer the more specific text signal
        # over an uncertain image guess.
        print(f"\n[Cross-check] Classifier was uncertain (broad); farmer's text specifically "
              f"named '{text_ctx.disease}' -- using that instead of the equal-weighted image guess.")
        result.status = "direct_match"
        result.disease = text_ctx.disease
        result.note += f" | Overridden by text cross-check: {text_ctx.confidence_note}"
    elif result.status == "direct_match" and text_ctx is not None and text_ctx.status in ("direct_match", "qa_inferred") \
            and text_ctx.crop == result.crop and text_ctx.disease != result.disease:
        # Classifier is confident, but the farmer's own words name a DIFFERENT
        # disease. Don't silently override the photo (a photo is usually more
        # reliable than a farmer's own guess -- verified earlier this session),
        # but DO surface the mismatch so it's not silently lost -- this is
        # exactly the scenario where the classifier might be confidently wrong
        # about a disease it was never trained to recognize.
        text_mismatch_note = (
            f"Note: the photo was classified as '{result.disease}', but the farmer's own "
            f"description specifically mentioned '{text_ctx.disease}'. If these don't match, "
            f"recommend a fresh, clear close-up photo, or consulting a local expert -- do not "
            f"silently assume either one is correct."
        )
        print(f"\n[Cross-check] Photo says '{result.disease}', but farmer's text mentions "
              f"'{text_ctx.disease}' -- flagging this mismatch for the farmer rather than dropping it.")

    current_weather = None
    try:
        current_weather = weather_client.get_current_weather(lat, lon)
    except RuntimeError:
        current_weather = None

    if result.status == "healthy":
        print("\n--- FINAL ANSWER ---")
        print(append_healthy_caveat(generate_healthy_response(
            crop=result.crop,
            confidence=result.confidence,
            farmer_question=farmer_question,
            llm_client=llm_client,
            current_weather=current_weather,
            raw_label=result.raw_label,
        )))
        return

    if result.status in {"needs_confirmation", "uncertain", "broad"}:
        ranked = resolve_broad_candidates(
            result.crop,
            result.candidate_diseases,
            retriever,
            lat,
            lon,
            hyperbolic_embedder=hyperbolic_embedder,
        )
        if result.candidate_probabilities:
            ordered_names = order_candidates_by_classifier_confidence(
                [disease for disease, _ in result.candidate_diseases],
                dict(result.candidate_probabilities),
                [disease for disease, _ in ranked],
            )
            ranked_by_name = {disease: (disease, weight) for disease, weight in ranked}
            ranked = [
                ranked_by_name[name]
                for name in ordered_names
                if name in ranked_by_name
            ]
        answer, _ = build_unconfirmed_response(
            result.crop,
            ranked,
            retriever,
            status=result.status,
        )
        print("\n--- FINAL ANSWER ---")
        print(answer)
        return

    # --- MERGE POINT -- same get_evidence() call as the text-query path ---
    if result.status == "direct_match":
        verdict = get_evidence(retriever, crop=result.crop, disease=result.disease)
    else:  # "broad"
        verdict = get_evidence(retriever, crop=result.crop, disease_candidates=resolve_broad_candidates(
            result.crop, result.candidate_diseases, retriever, lat, lon,
            hyperbolic_embedder=hyperbolic_embedder))

    rec = build_recommendation(verdict, weather=weather_client, lat=lat, lon=lon)
    web_evidence = retrieve_missing_web_evidence(llm_client, verdict, farmer_question)
    print("\n--- FINAL ANSWER ---")
    classifier_context = (
        f"raw label={result.raw_label}; confidence={result.confidence:.2f}; "
        f"routing={result.status}"
    )
    if text_mismatch_note:
        classifier_context += f"; {text_mismatch_note}"
    print(generate_response(
        verdict,
        rec,
        farmer_question,
        llm_client,
        current_weather=current_weather,
        classifier_context=classifier_context,
        web_evidence=web_evidence,
        photo_context=True,
    ))
    print_recommendation_sources(
        rec,
        evidence_verdict=verdict,
        classifier_confidence=result.confidence,
        web_evidence=web_evidence,
    )


if __name__ == "__main__":
    print("Loading knowledge base and Q&A data...")
    retriever = HybridRetriever("Full_KB_Dataset.csv")
    qa_retriever = QARetriever("Crop_QA_Dataset.csv")
    weather_client = load_weather_client()
    llm_client = load_llm_client()

    # Train the hyperbolic embedder ONCE at startup (training is the expensive
    # part; ranking with an already-trained embedder is fast). This is what
    # makes "Hyperbolic RAG" real rather than a disconnected, unused module --
    # a real gap that existed until this was added.
    print("Training hyperbolic embeddings on KB hierarchy...")
    from hyperbolic_embeddings import HierarchyBuilder, PoincareEmbedder
    hyperbolic_edges = HierarchyBuilder.build_edges(retriever.documents)
    hyperbolic_embedder = PoincareEmbedder(dim=5)
    hyperbolic_embedder.fit(hyperbolic_edges, epochs=200, lr=0.01)
    print("Done.\n")

    print("1. Type a farmer question")
    print("2. Simulate a photo classifier result (enter crop + disease directly)")
    print("3. Upload a real leaf photo (uses your trained model)")
    print("4. Multi-turn conversation with follow-up questions (LangChain agent)")
    mode = input("Choose 1, 2, 3, or 4: ").strip()

    lat, lon = get_farmer_location()

    if mode == "1":
        text = input("\nType the farmer's question: ").strip()
        handle_text_query(text, retriever, qa_retriever, weather_client, llm_client, lat, lon,
                           hyperbolic_embedder=hyperbolic_embedder)
    elif mode == "2":
        crop = input("Crop (Potato/Tomato/Rice): ").strip()
        disease = input("Disease name: ").strip()
        handle_classifier_input(crop, disease, weather_client, llm_client, lat, lon, retriever)
    elif mode == "3":
        print("Loading classifier model...")
        classifier = ImageClassifier()
        image_path = clean_photo_path(input(
            "Path to the leaf photo (quotes are also accepted; e.g. C:\\photos\\leaf.jpg): "
        ))
        if not image_path:
            print("[ERROR] No photo path was entered.")
            sys.exit(1)
        if not os.path.isfile(image_path):
            print(f"[ERROR] Photo file not found: {image_path}")
            print("        Check the path and try again. You may paste it with or without quotes.")
            sys.exit(1)
        farmer_question = input(
            "Type your question(s) about this plant in one message "
            "(separate questions with ? or ;): "
        ).strip()
        if not farmer_question:
            farmer_question = "What should I do about this plant based on the photo?"
        handle_image_input(
            image_path,
            farmer_question,
            classifier,
            retriever,
            qa_retriever,
            weather_client,
            llm_client,
            lat,
            lon,
            hyperbolic_embedder=hyperbolic_embedder,
        )
    elif mode == "4":
        from langchain_agent import build_agent
        from langchain_core.messages import ToolMessage, HumanMessage
        gemini_key = os.environ.get("GEMINI_API_KEY")
        if not gemini_key:
            print("[ERROR] GEMINI_API_KEY must be set for the conversational agent mode.")
            sys.exit(1)
        print("Building conversational agent...")
        agent = build_agent(retriever, qa_retriever, weather_client, None, lat, lon, gemini_key)
        print("\nType your questions below. Type 'quit' to exit. The agent remembers")
        print("earlier answers in this session, so you can ask follow-ups.\n")
        history = []
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit"):
                break
            history.append({"role": "user", "content": user_input})
            result = agent.invoke({"messages": history})
            all_messages = result["messages"]
            reply = all_messages[-1].content
            print(f"\nAgent: {reply}\n")

            # Show deterministic evidence/provenance lines separately from the
            # LLM narrative. Find the LAST user message in the full returned
            # history and scan everything after it for tool results.
            last_human_idx = max(
                (i for i, m in enumerate(all_messages) if isinstance(m, HumanMessage)),
                default=-1,
            )
            for m in all_messages[last_human_idx + 1:]:
                if isinstance(m, ToolMessage):
                    for line in str(m.content).splitlines():
                        if line.startswith((
                            "Evidence:",
                            "Candidate selection support:",
                            "Selected action:",
                            "Rejected:",
                            "Sources:",
                            "Authorized Sources:",
                            "[WEB VERIFIED]",
                            "[UNVERIFIED / UNAVAILABLE]",
                        )) or line.strip().startswith("http") or (
                            len(line.strip()) > 2
                            and line.strip()[0].isdigit()
                            and line.strip()[1] == "."
                        ):
                            print(line)
            print()

            history.append({"role": "assistant", "content": reply})
    else:
        print("Invalid choice. Run the script again and enter 1, 2, 3, or 4.")
        sys.exit(1)
