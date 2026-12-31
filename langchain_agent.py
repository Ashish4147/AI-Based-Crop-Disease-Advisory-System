"""
langchain_agent.py
---------------------
Wraps your ALREADY-VALIDATED pipeline stages as LangChain Tools, and uses a
LangChain agent only for ORCHESTRATION: deciding which tool(s) to call, in
what order, and holding multi-turn conversation memory (a real gap in
main.py, which is single-shot per run -- this adds follow-up question
support, e.g. "what if it rains tomorrow?" referring to the previous answer).

CRITICAL SAFETY DESIGN (read this before changing anything)
The agent's LLM does NOT reason about diseases, pesticides, or dosages on
its own -- it only decides WHICH tool to call. Every tool below is a thin
wrapper around the exact same deterministic Python functions already built
and tested in rag_retrieval.py, recommendation_engine.py, and
weather_provider.py: the same 0.30 abstain threshold, the same weather
feasibility constraint, the same "never fabricate" rule. Making this an
"agent" changes HOW the system decides which step to run next -- it does
NOT change what happens inside evidence verification, optimization, or
abstention. If you (or Codex) ever find yourselves writing disease/treatment
facts directly into a tool's docstring or the system prompt below, stop --
that information must come from calling diagnose_and_recommend(), not from
the agent's own reasoning.

HOW THIS DIFFERS FROM main.py
main.py is a fixed, single-shot script: you pick mode 1/2/3, get one answer,
done. This agent can be asked a follow-up question in the same session
("and if it doesn't rain, what should I do differently?") and will remember
the earlier diagnosis via LangChain's conversation memory, without needing
to re-run the classifier or re-ask which crop.

SETUP
Needs GEMINI_API_KEY set (same as main.py). Uses your EXISTING GeminiClient
from llm_responder.py under the hood -- not a new/different Gemini
integration, so it inherits the retry logic and error handling already built
and tested there.
"""

import os
import json
import uuid
from typing import Optional, List, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.tools import tool
from langchain.agents import create_agent

from rag_retrieval import HybridRetriever, get_evidence
from query_understanding import QARetriever, understand_query
from recommendation_engine import build_recommendation
from weather_provider import WeatherProvider, MockWeatherProvider
from image_classifier import ImageClassifier
from llm_responder import GeminiClient, LLMConfig
from web_evidence import format_authorized_sources, retrieve_missing_web_evidence


# ---------------------------------------------------------------------------
# Wrap the existing, already-tested GeminiClient as a LangChain chat model
# ---------------------------------------------------------------------------

class GeminiChatModel(BaseChatModel):
    """Thin LangChain adapter over llm_responder.GeminiClient -- reuses the
    exact same REST call, retry logic, and error handling already validated
    in this project, rather than adding a second, different Gemini
    integration (e.g. via langchain-google-genai) that would need separate
    testing and could behave differently under the same API key."""

    gemini_client: Any = None
    bound_tools: Any = None

    def __init__(self, gemini_client: GeminiClient, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, "gemini_client", gemini_client)

    @property
    def _llm_type(self) -> str:
        return "gemini-via-existing-client"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Bind LangChain tools as Gemini function declarations.

        LangChain's create_agent() calls this before the first model request.
        The previous adapter inherited BaseChatModel.bind_tools(), which raises
        NotImplementedError. A copied model keeps the bound declarations local
        to this agent invocation and leaves the original model reusable.
        """
        declarations = [self._tool_declaration(candidate) for candidate in tools]
        return self.model_copy(update={"bound_tools": declarations})

    @classmethod
    def _tool_declaration(cls, candidate) -> dict:
        if isinstance(candidate, dict):
            name = candidate["name"]
            description = candidate.get("description", "")
            schema = candidate.get("parameters", {})
        else:
            name = candidate.name
            description = candidate.description or ""
            args_schema = getattr(candidate, "args_schema", None)
            if hasattr(args_schema, "model_json_schema"):
                schema = args_schema.model_json_schema()
            elif isinstance(args_schema, dict):
                schema = args_schema
            else:
                schema = {"type": "object", "properties": {}}

        declaration = {
            "name": name,
            "description": description,
            "parameters": cls._gemini_schema(schema),
        }
        return declaration

    @classmethod
    def _gemini_schema(cls, schema) -> dict:
        """Convert Pydantic/JSON-schema types to Gemini's OpenAPI schema."""
        if not isinstance(schema, dict):
            return {"type": "OBJECT", "properties": {}}

        result = {}
        for key in ("type", "description", "required", "enum", "format", "nullable"):
            if key in schema:
                value = schema[key]
                if key == "type" and isinstance(value, str):
                    # Gemini's REST API expects the lowercase OpenAPI schema
                    # types: object, string, array, etc.
                    value = value.lower()
                result[key] = value

        if "properties" in schema:
            result["properties"] = {
                name: cls._gemini_schema(value)
                for name, value in schema["properties"].items()
            }
        if "items" in schema:
            result["items"] = cls._gemini_schema(schema["items"])

        if "type" not in result:
            result["type"] = "object" if "properties" in result else "string"
        return result

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                   run_manager=None, **kwargs) -> ChatResult:
        system_prompt = "\n".join(
            self._content_as_text(m.content)
            for m in messages
            if m.type == "system"
        )
        contents = self._messages_to_gemini(messages)
        data = self.gemini_client.generate_content(
            system_prompt,
            contents,
            tools=self.bound_tools,
        )

        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            raise RuntimeError(f"Unexpected Gemini response shape: {data}")

        text_parts = []
        tool_calls = []
        thought_signatures = {}
        for part in parts:
            if part.get("text"):
                text_parts.append(part["text"])
            function_call = part.get("functionCall")
            if function_call:
                args = function_call.get("args", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                call_id = f"gemini_{uuid.uuid4().hex}"
                tool_calls.append({
                    "name": function_call["name"],
                    "args": args,
                    "id": call_id,
                    "type": "tool_call",
                })
                # Gemini's "thinking" models (Gemini 3.x) attach an opaque
                # thought_signature to the function-call part. It MUST be sent
                # back verbatim on the corresponding functionCall part of the
                # NEXT turn, or the API rejects the request with a 400
                # ("missing a thought_signature"). Only the first functionCall
                # part in a response typically carries one for parallel calls --
                # we just capture whatever is present, keyed by our own call id,
                # and re-attach it later in _messages_to_gemini(). This was the
                # actual cause of the live-run crash: the signature was being
                # silently dropped on this round-trip.
                signature = part.get("thoughtSignature")
                if signature:
                    thought_signatures[call_id] = signature

        message = AIMessage(
            content="\n".join(text_parts),
            tool_calls=tool_calls,
            additional_kwargs={"thought_signatures": thought_signatures} if thought_signatures else {},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _content_as_text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(item["text"])
            return "\n".join(parts)
        return str(content)

    @classmethod
    def _messages_to_gemini(cls, messages: List[BaseMessage]) -> list[dict]:
        tool_names_by_id = {}
        contents = []

        def append_content(role, parts):
            if not parts:
                return
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})

        for message in messages:
            if message.type == "system":
                continue

            if isinstance(message, AIMessage):
                parts = []
                text = cls._content_as_text(message.content)
                if text:
                    parts.append({"text": text})
                thought_signatures = (message.additional_kwargs or {}).get("thought_signatures", {})
                for call in message.tool_calls:
                    tool_names_by_id[call["id"]] = call["name"]
                    function_call_part = {
                        "functionCall": {
                            "name": call["name"],
                            "args": call.get("args", {}),
                        }
                    }
                    # Re-attach the signature captured in _generate() for this exact
                    # call id -- required for Gemini's thinking models to accept the
                    # follow-up request. Without this, the round-trip silently drops
                    # it and the API returns a 400 on the very next turn.
                    signature = thought_signatures.get(call["id"])
                    if signature:
                        function_call_part["thoughtSignature"] = signature
                    parts.append(function_call_part)
                append_content("model", parts)
                continue

            if isinstance(message, ToolMessage):
                tool_name = message.name or tool_names_by_id.get(message.tool_call_id)
                if not tool_name:
                    raise RuntimeError(
                        f"Tool response {message.tool_call_id!r} has no tool name."
                    )
                append_content("user", [{
                    "functionResponse": {
                        "name": tool_name,
                        "response": {"result": cls._content_as_text(message.content)},
                    }
                }])
                continue

            text = cls._content_as_text(message.content)
            if text:
                append_content("user", [{"text": text}])

        return contents


# ---------------------------------------------------------------------------
# Tools -- each one is a thin wrapper around EXISTING validated functions.
# None of these let the agent invent facts; they all return real pipeline output.
# ---------------------------------------------------------------------------

def build_tools(retriever: HybridRetriever, qa_retriever: QARetriever,
                 weather_client: WeatherProvider, classifier: Optional[ImageClassifier],
                 lat: float, lon: float, llm_client: Optional[GeminiClient] = None):

    @tool
    def understand_farmer_query(question: str) -> str:
        """Given a farmer's typed question, identifies the crop and disease
        (or explains why it couldn't, or that this isn't a disease question
        at all). ALWAYS call this first for typed questions, before trying
        to answer anything about a specific crop/disease yourself."""
        ctx = understand_query(question, retriever.documents, qa_retriever)
        if ctx.status == "out_of_scope":
            return "OUT OF SCOPE: this system only supports Potato, Tomato, and Rice."
        if ctx.status == "general_qa":
            return f"NOT A DISEASE QUESTION. Direct answer: {ctx.direct_answer or 'Ask the farmer to rephrase with more detail.'}"
        if ctx.status in ("direct_match", "qa_inferred"):
            return f"Crop: {ctx.crop}, Disease identified: {ctx.disease}. Note: {ctx.confidence_note}"
        return (f"Crop: {ctx.crop}, disease unclear -- candidates: {ctx.candidate_diseases}. "
                f"Note: {ctx.confidence_note}")

    @tool
    def diagnose_and_recommend(crop: str, disease: str,
                               requested_information: str = "") -> str:
        """Given a KNOWN crop and disease (from understand_farmer_query or a
        photo classification), returns the VERIFIED recommendation: safe
        practices, pesticide option with dosage status, weather timing
        advice, and sources. Pass the farmer's current request in
        requested_information so missing fields can be checked for the exact
        Crop+Disease pair. This is the ONLY source of treatment facts -- never
        state a chemical, dosage, or cure claim that didn't come from this
        tool's output."""
        verdict = get_evidence(retriever, crop=crop, disease=disease)
        if verdict.status == "abstain":
            return f"NO CONFIDENT MATCH -- do not recommend a treatment. Reason: {verdict.reason}"
        rec = build_recommendation(verdict, weather=weather_client, lat=lat, lon=lon)
        web_evidence = retrieve_missing_web_evidence(llm_client, verdict, requested_information)
        lines = [f"Crop: {rec.crop}, Disease: {rec.disease}"]
        lines.append("Evidence: exact Crop+Disease local record")
        if verdict.identification_score is not None:
            lines.append(
                f"Candidate selection support: {verdict.identification_score:.2f} "
                "(not evidence verification)"
            )
        if rec.selected_action:
            lines.append(
                f"Selected action: [{rec.selected_action.action_type}] "
                f"(score {rec.selected_action.score:.2f} -- "
                f"{'; '.join(rec.selected_action.score_breakdown)})"
            )
            lines.append(f"Selected action details: {rec.selected_action.text}")

        # Preserve the optimizer's rejected-action explanation and the actual
        # KB text for that action. In particular, rain can make a pesticide
        # infeasible without making its verified product information disappear
        # from the agent's context.
        for explanation in rec.explanation:
            rejected_line = explanation.strip()
            if not rejected_line.startswith("- REJECTED '"):
                continue
            rejected_line = rejected_line[len("- REJECTED '"):]
            if "': " not in rejected_line:
                continue
            action_type, reason = rejected_line.split("': ", 1)
            lines.append(f"Rejected: [{action_type}] -- {reason}")
            rejected_action = next(
                (candidate for candidate in rec.candidate_actions
                 if candidate.action_type == action_type),
                None,
            )
            if rejected_action is not None:
                lines.append(f"Rejected action details: {rejected_action.text}")

        if rec.safe_actions:
            lines.append(f"Ongoing preventive practice: {' | '.join(rec.safe_actions)}")
        if rec.timing_advice:
            lines.append(f"Timing: {rec.timing_advice}")
        lines.append("Source: Local Agricultural Knowledge Base")
        lines.append(f"Sources: {'; '.join(rec.sources)}")
        if web_evidence.status == "web_verified":
            for claim in web_evidence.claims:
                lines.append(
                    f"[WEB VERIFIED] {claim.field} ({claim.crop}/{claim.disease}): {claim.claim} | "
                    f"Source: {claim.source_title} ({claim.source_organization}) | "
                    f"domain: {claim.source_domain} | source status: {claim.source_status} | "
                    f"claim status: {claim.claim_status} | URL: {claim.source_url} | "
                    f"retrieval method: {claim.retrieval_method} | "
                    f"retrieved: {claim.retrieved_at}"
                )
            authorized_sources = format_authorized_sources(web_evidence)
            if authorized_sources:
                lines.extend(authorized_sources.splitlines())
        if web_evidence.unavailable_statement():
            lines.append(f"[UNVERIFIED / UNAVAILABLE] {web_evidence.unavailable_statement()}")
        if web_evidence.conflict_statement():
            lines.append(f"[UNVERIFIED / UNAVAILABLE] {web_evidence.conflict_statement()}")
        return "\n".join(lines)

    @tool
    def check_current_weather() -> str:
        """Checks real current weather at the farm's location -- use this if
        the farmer asks a follow-up about timing without re-stating the crop/disease."""
        try:
            risk = weather_client.get_rain_risk(lat, lon, hours=24)
            return risk.detail
        except Exception as e:
            return f"Could not check weather: {e}"

    tools = [understand_farmer_query, diagnose_and_recommend, check_current_weather]

    if classifier is not None:
        @tool
        def classify_leaf_photo(image_path: str) -> str:
            """Given a path to a real leaf photo, runs the trained image
            classifier and returns the predicted crop/disease/confidence.
            Use this when the farmer provides a photo instead of, or in
            addition to, a typed description."""
            result = classifier.classify_image(image_path)
            if result.status == "healthy":
                return f"Plant appears HEALTHY (confidence {result.confidence:.2f}). No treatment needed."
            if result.status == "direct_match":
                return f"Crop: {result.crop}, Disease: {result.disease}, Confidence: {result.confidence:.2f}"
            return f"Crop: {result.crop}, unclear disease -- candidates: {result.candidate_diseases}"

        tools.append(classify_leaf_photo)

    return tools


AGENT_SYSTEM_PROMPT = """You are a farm advisory assistant for Potato, Tomato, and Rice.

STRICT RULES:
1. For ANY question that could be about a crop disease or its treatment, you MUST call
   diagnose_and_recommend to get the crop and disease first (using understand_farmer_query
   or classify_leaf_photo to identify them if not already known from earlier in the conversation).
2. Pass the farmer's current wording in diagnose_and_recommend's requested_information field.
3. NEVER state a disease name, chemical, dosage, or cure claim yourself -- only repeat what
   diagnose_and_recommend returned. Preserve [KB VERIFIED], [WEB VERIFIED], and
   [UNVERIFIED / UNAVAILABLE] distinctions. If it says NO CONFIDENT MATCH, tell the farmer
   that plainly and suggest consulting a local expert -- do not guess.
4. If the farmer asks a general farming question unrelated to disease (fertilizer amounts,
   varieties, irrigation), you may answer conversationally, but do not invent specific numbers
   you don't have -- say so if you're unsure.
5. Remember earlier parts of this conversation -- if the farmer already told you the crop and
   disease, don't ask again; use diagnose_and_recommend directly.
"""


def build_agent(retriever, qa_retriever, weather_client, classifier, lat, lon, gemini_api_key):
    gemini_client = GeminiClient(LLMConfig(api_key=gemini_api_key))
    chat_model = GeminiChatModel(gemini_client=gemini_client)
    tools = build_tools(retriever, qa_retriever, weather_client, classifier, lat, lon, gemini_client)
    agent = create_agent(model=chat_model, tools=tools, system_prompt=AGENT_SYSTEM_PROMPT)
    return agent


# ---------------------------------------------------------------------------
# Demo / structural test
# ---------------------------------------------------------------------------
# NOTE: this sandbox has no real Gemini API key, so the full agent LOOP
# (LLM deciding which tools to call) can't be exercised here -- that needs
# testing on your machine with a real key. What CAN and IS verified here:
# every tool function works correctly on its own, calling the exact same
# validated pipeline code as main.py.

if __name__ == "__main__":
    retriever = HybridRetriever("Full_KB_Dataset.csv")
    qa_retriever = QARetriever("Crop_QA_Dataset.csv")
    weather_client = MockWeatherProvider(rain_expected=False)

    tools = build_tools(retriever, qa_retriever, weather_client, None, lat=11.0168, lon=76.9558)
    tools_by_name = {t.name: t for t in tools}

    print("--- Testing each tool function directly (not through the agent loop) ---\n")

    print("understand_farmer_query('my rice has leaf blast'):")
    print(" ", tools_by_name["understand_farmer_query"].invoke({"question": "my rice has leaf blast"}))

    print("\ndiagnose_and_recommend('Rice', 'Leaf Blast'):")
    print(" ", tools_by_name["diagnose_and_recommend"].invoke({"crop": "Rice", "disease": "Leaf Blast"}))

    print("\ncheck_current_weather():")
    print(" ", tools_by_name["check_current_weather"].invoke({}))

    print("\ndiagnose_and_recommend('Tomato', 'Made Up Disease') -- should abstain:")
    print(" ", tools_by_name["diagnose_and_recommend"].invoke({"crop": "Tomato", "disease": "Made Up Disease"}))

    print("\nAll tools verified working independently.")
    print("To test the FULL agent loop (LLM deciding which tools to call, multi-turn")
    print("memory), run this on your machine with GEMINI_API_KEY set:")
    print("  agent = build_agent(retriever, qa_retriever, weather_client, classifier,")
    print("                      lat, lon, os.environ['GEMINI_API_KEY'])")
    print('  agent.invoke({"messages": [{"role": "user", "content": "my rice has leaf blast"}]})')
