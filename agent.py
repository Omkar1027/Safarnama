"""
Safarnama – Multi-Agent LangGraph System
Supervisor + 6 specialist agents:
  supervisor, planner, modifier, budget, foodie, hotels, tips, chat
"""
import json
import re
from typing import List, Optional, TypedDict

import streamlit as st
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph


# ──────────────────────────────────────────────────────────────
# STATE
# ──────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    user_message: str
    forced_agent: str           # set from @ mention, bypasses supervisor
    active_agent: str           # resolved agent
    preferences: List[str]
    existing_itinerary: Optional[dict]
    new_preferences: List[str]
    itinerary_result: Optional[dict]
    chat_reply: str
    error: Optional[str]


# ──────────────────────────────────────────────────────────────
# AGENT REGISTRY  (imported by app.py for UI)
# ──────────────────────────────────────────────────────────────
AGENT_REGISTRY = {
    "planner": {"icon": "🗺️", "label": "Planner", "desc": "Create a full multi-day trip itinerary"},
    "modify":  {"icon": "✏️", "label": "Modify",  "desc": "Edit or update your current itinerary"},
    "budget":  {"icon": "💰", "label": "Budget",  "desc": "Get a detailed cost breakdown for any trip"},
    "foodie":  {"icon": "🍜", "label": "Foodie",  "desc": "Local cuisine, must-try dishes & restaurants"},
    "hotels":  {"icon": "🏨", "label": "Hotels",  "desc": "Accommodation picks by style and budget"},
    "tips":    {"icon": "💡", "label": "Tips",    "desc": "Visa, safety, weather & local customs"},
}

# Only these agents can write to the itinerary/map
ITINERARY_AGENTS = {"planner", "modify"}


# ──────────────────────────────────────────────────────────────
# LLM FACTORY
# ──────────────────────────────────────────────────────────────
def _get_llm(temperature: float = 0.4) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=st.secrets["GROQ_API_KEY"],
        temperature=temperature,
    )


# ──────────────────────────────────────────────────────────────
# JSON UTILITY
# ──────────────────────────────────────────────────────────────
def extract_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?\s*", "", text).strip("`").strip()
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


# ══════════════════════════════════════════════════════════════
# NODE 1 – SUPERVISOR
# ══════════════════════════════════════════════════════════════
def supervisor_node(state: AgentState) -> dict:
    # If forced by @ mention, skip classification
    if state.get("forced_agent"):
        return {"active_agent": state["forced_agent"]}

    llm = _get_llm(temperature=0.0)
    has_itinerary = state["existing_itinerary"] is not None
    system = (
        "You are a routing supervisor for a travel assistant. "
        "Classify the user message into EXACTLY one of these agent names:\n"
        "- 'planner' : user wants to CREATE a new travel itinerary or plan a trip\n"
        "- 'modify'  : user wants to CHANGE an existing itinerary (only if they have one)\n"
        "- 'budget'  : user asks about trip costs, expenses, or budget\n"
        "- 'foodie'  : user asks about food, restaurants, or cuisine\n"
        "- 'hotels'  : user asks about hotels or accommodation\n"
        "- 'tips'    : user asks about visa, safety, weather, customs, or best time to visit\n"
        "- 'chat'    : general conversation, greetings, or anything else\n\n"
        f"User has an active itinerary: {'Yes' if has_itinerary else 'No'}\n\n"
        "Reply with ONLY the agent name, nothing else."
    )
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": state["user_message"]},
    ])
    agent = response.content.strip().lower().strip(".")
    if agent not in {*AGENT_REGISTRY, "chat"}:
        agent = "chat"
    return {"active_agent": agent}


# ══════════════════════════════════════════════════════════════
# NODE 2 – PREFERENCE EXTRACTOR
# ══════════════════════════════════════════════════════════════
def preference_extractor_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.0)
    system = (
        "Extract travel preferences from the user message "
        "(budget level, food, activities, accommodation style, pace, etc.).\n"
        'Return ONLY: {"preferences": ["pref1"]} or {"preferences": []}'
    )
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": state["user_message"]},
    ])
    data = extract_json(response.content)
    prefs = [p for p in (data or {}).get("preferences", []) if isinstance(p, str) and p.strip()]
    return {"new_preferences": prefs}


# ══════════════════════════════════════════════════════════════
# NODE 3 – PLANNER AGENT
# ══════════════════════════════════════════════════════════════
def _itinerary_system_prompt(preferences: list) -> str:
    pref_block = ""
    if preferences:
        pref_block = "\n\nUser preferences – incorporate naturally:\n- " + "\n- ".join(preferences)
    return (
        "You are Safarnama, an expert AI travel planner.\n"
        "Respond with ONLY a valid JSON object – no extra text, no markdown fences.\n\n"
        "CRITICAL: Provide accurate latitude and longitude for every location. "
        "Use REAL coordinates (e.g. Eiffel Tower: lat 48.8584, lon 2.2945).\n\n"
        'Schema: {"itinerary": [{"day_number": 1, "title": "...", "activities": ['
        '{"time": "09:00 AM", "location_name": "Place, City", '
        '"latitude": 0.0, "longitude": 0.0, '
        '"description": "...", "cost_estimate": "$0–$10"}]}]}'
        + pref_block
    )


def planner_node(state: AgentState) -> dict:
    all_prefs = list(state["preferences"])
    seen = {p.lower() for p in all_prefs}
    for p in state.get("new_preferences", []):
        if p.lower() not in seen:
            all_prefs.append(p)
            seen.add(p.lower())
    llm = _get_llm(temperature=0.5)
    response = llm.invoke([
        {"role": "system", "content": _itinerary_system_prompt(all_prefs)},
        {"role": "user", "content": state["user_message"]},
    ])
    result = extract_json(response.content)
    if result and "itinerary" in result:
        return {
            "itinerary_result": result,
            "chat_reply": (
                "Here's your personalised itinerary! 🎒 "
                "Check the **Itinerary** and **Map** tabs above. "
                "Feel free to ask me to tweak anything."
            ),
        }
    return {
        "itinerary_result": None,
        "chat_reply": "I couldn't generate an itinerary. Could you rephrase with a destination and number of days?",
    }


# ══════════════════════════════════════════════════════════════
# NODE 4 – MODIFIER AGENT
# ══════════════════════════════════════════════════════════════
def modifier_node(state: AgentState) -> dict:
    if not state["existing_itinerary"]:
        return {
            "itinerary_result": None,
            "chat_reply": "I don't have an active itinerary to modify yet. Use **@planner** to create one first!",
        }
    all_prefs = list(state["preferences"])
    seen = {p.lower() for p in all_prefs}
    for p in state.get("new_preferences", []):
        if p.lower() not in seen:
            all_prefs.append(p)
    pref_note = ("\n\nPreferences: " + ", ".join(all_prefs)) if all_prefs else ""
    user_msg = (
        f"Current itinerary:\n{json.dumps(state['existing_itinerary'], indent=2)}\n\n"
        f"Requested change: {state['user_message']}{pref_note}"
    )
    system = (
        "You are Safarnama, an expert travel planner.\n"
        "Apply ONLY the requested changes to the itinerary. Keep everything else identical.\n"
        "CRITICAL: Every activity MUST include accurate 'latitude' and 'longitude'.\n"
        "Return ONLY the complete updated JSON (same schema) – no extra text, no markdown fences."
    )
    llm = _get_llm(temperature=0.3)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": user_msg}])
    result = extract_json(response.content)
    if result and "itinerary" in result:
        return {
            "itinerary_result": result,
            "chat_reply": "Done! ✏️ Your itinerary has been updated. Check the tabs above. You can undo from the sidebar.",
        }
    return {
        "itinerary_result": None,
        "chat_reply": "I had trouble updating the itinerary. Could you rephrase your modification?",
    }


# ══════════════════════════════════════════════════════════════
# NODE 5 – BUDGET AGENT
# ══════════════════════════════════════════════════════════════
def budget_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Budget Expert. Provide a detailed trip cost breakdown.\n"
        "Use markdown with sections: ✈️ Flights, 🏨 Accommodation, 🍽️ Food, 🎫 Activities, 🚌 Transport.\n"
        "Give realistic price ranges in USD. End with a total estimated budget range.\n"
        "Be specific to the destination and trip duration mentioned."
    )
    msg = state["user_message"]
    if state["existing_itinerary"]:
        days = len(state["existing_itinerary"].get("itinerary", []))
        msg += f"\n\n(Context: the user has a {days}-day itinerary planned)"
    llm = _get_llm(temperature=0.4)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": msg}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 6 – FOODIE AGENT
# ══════════════════════════════════════════════════════════════
def foodie_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Food & Dining Expert. Give vivid, specific recommendations.\n"
        "Include: must-try local dishes, iconic restaurants, street food, markets, "
        "vegetarian/vegan options, and price ranges.\n"
        "Use emojis and markdown to make it visually engaging."
    )
    llm = _get_llm(temperature=0.6)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 7 – HOTELS AGENT
# ══════════════════════════════════════════════════════════════
def hotels_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Accommodation Expert. Recommend hotels and stays.\n"
        "Organise by budget tier: 💎 Luxury, 🏨 Mid-range, 🎒 Budget/Hostels.\n"
        "Include neighbourhood tips and approximate nightly rates in USD.\n"
        "Mention Airbnb/homestay options if relevant. Use markdown formatting."
    )
    llm = _get_llm(temperature=0.4)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 8 – TIPS AGENT
# ══════════════════════════════════════════════════════════════
def tips_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Local Expert. Provide practical travel tips.\n"
        "Cover: 🛂 Visa, 🌦️ Best time to visit, 🔒 Safety, 🤝 Local customs, "
        "💊 Health, 📱 Useful apps & SIM cards, 💱 Currency & payments.\n"
        "Be honest about challenges. Use markdown with clear sections."
    )
    llm = _get_llm(temperature=0.4)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 9 – CHAT AGENT
# ══════════════════════════════════════════════════════════════
def chat_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama, a friendly AI travel assistant. "
        "Respond naturally and helpfully to general travel questions and conversation. "
        "Keep responses concise and engaging."
    )
    llm = _get_llm(temperature=0.6)
    response = llm.invoke([{"role": "system", "content": system}, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# ROUTING FUNCTIONS
# ══════════════════════════════════════════════════════════════
def route_after_supervisor(state: AgentState) -> str:
    agent = state["active_agent"]
    if agent in ITINERARY_AGENTS:
        return "needs_prefs"
    return agent  # budget, foodie, hotels, tips, chat


def route_after_prefs(state: AgentState) -> str:
    return state["active_agent"]  # "planner" or "modify"


# ══════════════════════════════════════════════════════════════
# GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════
graph = StateGraph(AgentState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("preference_extractor", preference_extractor_node)
graph.add_node("planner", planner_node)
graph.add_node("modifier", modifier_node)
graph.add_node("budget", budget_node)
graph.add_node("foodie", foodie_node)
graph.add_node("hotels", hotels_node)
graph.add_node("tips", tips_node)
graph.add_node("chat", chat_node)

graph.set_entry_point("supervisor")

graph.add_conditional_edges("supervisor", route_after_supervisor, {
    "needs_prefs": "preference_extractor",
    "budget": "budget",
    "foodie": "foodie",
    "hotels": "hotels",
    "tips": "tips",
    "chat": "chat",
})

graph.add_conditional_edges("preference_extractor", route_after_prefs, {
    "planner": "planner",
    "modify": "modifier",
})

for node_name in ["planner", "modifier", "budget", "foodie", "hotels", "tips", "chat"]:
    graph.add_edge(node_name, END)

travel_agent = graph.compile()


# ══════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════
def run_agent(
    user_message: str,
    preferences: list,
    existing_itinerary: dict | None,
    forced_agent: str = "",
) -> AgentState:
    """Run the travel agent graph. Pass forced_agent to bypass the supervisor."""
    initial_state: AgentState = {
        "user_message": user_message,
        "forced_agent": forced_agent,
        "active_agent": "",
        "preferences": preferences,
        "existing_itinerary": existing_itinerary,
        "new_preferences": [],
        "itinerary_result": None,
        "chat_reply": "",
        "error": None,
    }
    return travel_agent.invoke(initial_state)
