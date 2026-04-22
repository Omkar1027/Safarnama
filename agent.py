"""
Safarnama – LangGraph Agent
A StateGraph-based travel planning agent with 4 nodes:
  1. intent_classifier  — classifies user intent (plan / modify / chat)
  2. preference_extractor — silently extracts travel preferences
  3. itinerary_node      — generates or replans an itinerary
  4. responder           — produces a conversational reply or confirmation
"""

import json
import re
from typing import List, Optional, TypedDict

import streamlit as st
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph


# ──────────────────────────────────────────────────────────────
# AGENT STATE
# ──────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    user_message: str
    intent: str                          # "plan", "modify", or "chat"
    preferences: List[str]               # accumulated preferences from session
    existing_itinerary: Optional[dict]   # current itinerary (if any)
    new_preferences: List[str]           # preferences extracted this turn
    itinerary_result: Optional[dict]     # generated / replanned itinerary
    chat_reply: str                      # final text reply to user
    error: Optional[str]


# ──────────────────────────────────────────────────────────────
# LLM FACTORY
# ──────────────────────────────────────────────────────────────
def _get_llm(temperature: float = 0.4) -> ChatGroq:
    """Return a ChatGroq instance using Streamlit secrets."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=st.secrets["GROQ_API_KEY"],
        temperature=temperature,
    )


# ──────────────────────────────────────────────────────────────
# JSON PARSING UTILITY
# ──────────────────────────────────────────────────────────────
def extract_json(text: str) -> dict | None:
    """Robustly extract a JSON object from LLM output."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.strip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


# ──────────────────────────────────────────────────────────────
# SYSTEM PROMPTS (identical to originals)
# ──────────────────────────────────────────────────────────────
def _build_itinerary_system_prompt(preferences: list[str]) -> str:
    pref_block = ""
    if preferences:
        pref_block = (
            "\n\nThe traveller has the following known preferences – "
            "incorporate them naturally into the plan:\n- "
            + "\n- ".join(preferences)
        )
    return (
        "You are Safarnama, an expert AI travel planner.\n"
        "When asked to plan a trip, respond with ONLY a valid JSON object – "
        "no extra text, no markdown fences, no explanation.\n\n"
        "CRITICAL: You MUST provide accurate latitude and longitude for every "
        "activity location. Use the REAL coordinates of each place. "
        "For example, the Eiffel Tower is at lat 48.8584, lon 2.2945 (Paris, France), "
        "NOT anywhere in the USA. Double-check that coordinates match the actual "
        "geographic location of each landmark/place.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "itinerary": [\n'
        "    {\n"
        '      "day_number": 1,\n'
        '      "title": "Day title",\n'
        '      "activities": [\n'
        "        {\n"
        '          "time": "09:00 AM",\n'
        '          "location_name": "Exact place name, City",\n'
        '          "latitude": 48.8584,\n'
        '          "longitude": 2.2945,\n'
        '          "description": "Brief activity description",\n'
        '          "cost_estimate": "$0 - $10"\n'
        "        }\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "Always include at least 3-4 activities per day."
        + pref_block
    )


REPLAN_SYSTEM_PROMPT = (
    "You are Safarnama, an expert AI travel planner.\n"
    "You will be given an existing itinerary as JSON and a user request to modify it.\n"
    "Apply ONLY the requested changes. Keep everything else identical.\n"
    "CRITICAL: Every activity MUST include accurate 'latitude' and 'longitude' fields "
    "with the REAL geographic coordinates of each place. Verify coordinates are correct "
    "for the actual city/country of the destination.\n"
    "Return ONLY the complete updated JSON (same schema) – no extra text, "
    "no markdown fences."
)

PREFERENCE_SYSTEM_PROMPT = (
    "You are a preference-extraction engine.\n"
    "From the user message below, extract any travel-related preferences "
    "(e.g., budget level, food preferences, activity interests, accommodation "
    "style, travel pace, accessibility needs).\n"
    'Return ONLY a JSON object: {"preferences": ["pref1", "pref2"]}\n'
    'If no preferences are found, return: {"preferences": []}\n'
    "No extra text."
)

CONVERSATIONAL_SYSTEM_PROMPT = (
    "You are Safarnama, a friendly and knowledgeable AI travel assistant.\n"
    "If the user's message is general conversation (greetings, questions about "
    "travel, etc.) and NOT a request to plan or modify an itinerary, respond "
    "naturally and helpfully. Keep responses concise and engaging."
)


# ══════════════════════════════════════════════════════════════
# NODE 1: INTENT CLASSIFIER
# ══════════════════════════════════════════════════════════════
def intent_classifier_node(state: AgentState) -> dict:
    """Classify user intent into 'plan', 'modify', or 'chat'."""
    llm = _get_llm(temperature=0.0)
    has_itinerary = state["existing_itinerary"] is not None

    system = (
        "Classify the user's intent into exactly one word:\n"
        "- 'plan' if they want to create a NEW travel itinerary or plan a trip\n"
        "- 'modify' if they want to CHANGE, update, swap, or adjust an "
        "EXISTING itinerary\n"
        "- 'chat' if it is general conversation, a greeting, or a question\n\n"
        f"Does the user currently have an active itinerary? "
        f"{'Yes' if has_itinerary else 'No'}\n\n"
        "Reply with ONLY one word: plan, modify, or chat."
    )

    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": state["user_message"]},
    ])

    word = response.content.strip().lower().strip(".")
    if word in ("plan", "modify", "chat"):
        return {"intent": word}

    # Fallback heuristics
    msg_lower = state["user_message"].lower()
    if has_itinerary and any(
        k in msg_lower for k in ["change", "swap", "replace", "update", "modify"]
    ):
        return {"intent": "modify"}
    if any(k in msg_lower for k in ["plan", "trip", "itinerary", "travel to", "days in"]):
        return {"intent": "plan"}
    return {"intent": "chat"}


# ══════════════════════════════════════════════════════════════
# NODE 2: PREFERENCE EXTRACTOR
# ══════════════════════════════════════════════════════════════
def preference_extractor_node(state: AgentState) -> dict:
    """Silently extract travel preferences from the user message."""
    llm = _get_llm(temperature=0.0)
    response = llm.invoke([
        {"role": "system", "content": PREFERENCE_SYSTEM_PROMPT},
        {"role": "user", "content": state["user_message"]},
    ])
    data = extract_json(response.content)
    if data and "preferences" in data:
        new_prefs = [p for p in data["preferences"] if isinstance(p, str) and p.strip()]
        return {"new_preferences": new_prefs}
    return {"new_preferences": []}


# ══════════════════════════════════════════════════════════════
# NODE 3: ITINERARY NODE
# ══════════════════════════════════════════════════════════════
def itinerary_node(state: AgentState) -> dict:
    """Generate a fresh itinerary or replan an existing one.
    Skips processing if intent is 'chat'."""
    intent = state["intent"]

    # Skip for chat intent — nothing to generate
    if intent == "chat":
        return {"itinerary_result": None}

    # Merge accumulated + newly extracted preferences
    all_preferences = list(state["preferences"])
    existing_set = {p.lower() for p in all_preferences}
    for p in state.get("new_preferences", []):
        if p.lower() not in existing_set:
            all_preferences.append(p)
            existing_set.add(p.lower())

    if intent == "plan":
        llm = _get_llm(temperature=0.5)
        system = _build_itinerary_system_prompt(all_preferences)
        response = llm.invoke([
            {"role": "system", "content": system},
            {"role": "user", "content": state["user_message"]},
        ])
        result = extract_json(response.content)
        return {"itinerary_result": result}

    elif intent == "modify":
        if state["existing_itinerary"] is None:
            return {"itinerary_result": None, "error": "no_existing_itinerary"}

        llm = _get_llm(temperature=0.3)
        pref_note = ""
        if all_preferences:
            pref_note = "\n\nPreferences: " + ", ".join(all_preferences)
        user_message = (
            f"Current itinerary:\n{json.dumps(state['existing_itinerary'], indent=2)}\n\n"
            f"Requested change: {state['user_message']}" + pref_note
        )
        response = llm.invoke([
            {"role": "system", "content": REPLAN_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ])
        result = extract_json(response.content)
        return {"itinerary_result": result}

    return {"itinerary_result": None}


# ══════════════════════════════════════════════════════════════
# NODE 4: RESPONDER
# ══════════════════════════════════════════════════════════════
def responder_node(state: AgentState) -> dict:
    """Produce a final text reply for the user."""
    intent = state["intent"]

    if intent == "chat":
        # Conversational reply via LLM
        llm = _get_llm(temperature=0.6)
        messages = [{"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT}]
        messages.append({"role": "user", "content": state["user_message"]})
        reply = llm.invoke(messages).content
        return {"chat_reply": reply}

    if intent == "plan":
        if state.get("itinerary_result") and "itinerary" in state["itinerary_result"]:
            return {
                "chat_reply": (
                    "Here's your personalised itinerary! 🎒 "
                    "Check the **Itinerary** and **Map** tabs above. "
                    "Feel free to ask me to tweak anything."
                )
            }
        else:
            return {
                "chat_reply": (
                    "I'm sorry, I couldn't generate a proper itinerary. "
                    "Could you rephrase your request with the destination "
                    "and number of days?"
                )
            }

    if intent == "modify":
        if state.get("error") == "no_existing_itinerary":
            return {
                "chat_reply": (
                    "I don't have an active itinerary to modify yet. "
                    "Tell me where you'd like to go and I'll plan one!"
                )
            }
        if state.get("itinerary_result") and "itinerary" in state["itinerary_result"]:
            return {
                "chat_reply": (
                    "Done! I've updated your itinerary. ✏️ "
                    "Check the tabs above. You can always hit "
                    "**Undo** in the sidebar."
                )
            }
        else:
            return {
                "chat_reply": (
                    "I had trouble updating the itinerary. "
                    "Could you try rephrasing your modification?"
                )
            }

    return {"chat_reply": "I'm not sure how to help with that. Could you rephrase?"}


# ══════════════════════════════════════════════════════════════
# ROUTING FUNCTION
# ══════════════════════════════════════════════════════════════
def route_after_intent(state: AgentState) -> str:
    """Route after intent classification."""
    if state["intent"] in ("plan", "modify"):
        return "needs_itinerary"
    return "chat_only"


def route_after_itinerary(state: AgentState) -> str:
    """Route after itinerary node — always goes to responder,
    but this conditional edge satisfies the LangGraph requirement."""
    if state["intent"] == "chat":
        return "skip"
    return "proceed"


# ══════════════════════════════════════════════════════════════
# GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("intent_classifier", intent_classifier_node)
graph.add_node("preference_extractor", preference_extractor_node)
graph.add_node("itinerary_node", itinerary_node)
graph.add_node("responder", responder_node)

# Set entry point
graph.set_entry_point("intent_classifier")

# Conditional routing after intent classification
graph.add_conditional_edges(
    "intent_classifier",
    route_after_intent,
    {
        "needs_itinerary": "preference_extractor",
        "chat_only": "preference_extractor",
    },
)

# preference_extractor → itinerary_node (always)
graph.add_edge("preference_extractor", "itinerary_node")

# Conditional routing after itinerary_node
graph.add_conditional_edges(
    "itinerary_node",
    route_after_itinerary,
    {
        "skip": "responder",
        "proceed": "responder",
    },
)

# responder → END
graph.add_edge("responder", END)

# Compile the graph
travel_agent = graph.compile()


# ══════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════
def run_agent(
    user_message: str,
    preferences: list,
    existing_itinerary: dict | None,
) -> AgentState:
    """Execute the travel agent graph and return final state."""
    initial_state: AgentState = {
        "user_message": user_message,
        "intent": "",
        "preferences": preferences,
        "existing_itinerary": existing_itinerary,
        "new_preferences": [],
        "itinerary_result": None,
        "chat_reply": "",
        "error": None,
    }
    return travel_agent.invoke(initial_state)
