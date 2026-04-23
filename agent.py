"""
Safarnama – Multi-Agent LangGraph System (RAG-Enhanced)
Supervisor + 6 specialist agents:
  supervisor, planner, modifier, budget, foodie, hotels, tips, chat

RAG Integration:
  - planner and foodie agents retrieve relevant data from Supabase vector tables
  - Embeddings generated via Hugging Face Inference API (all-MiniLM-L6-v2)
  - Cosine similarity search via Supabase RPC functions
"""
import json
import re
from typing import List, Optional, TypedDict

import requests
import streamlit as st
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from supabase import create_client, Client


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
    rag_context_docs: Optional[List[dict]]  # RAG: retrieved docs for UI display
    chat_history: List[dict]    # [{"role": "user/assistant", "content": "..."}]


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
# SUPABASE CLIENT (for RAG retrieval)
# ──────────────────────────────────────────────────────────────
def _get_supabase() -> Client:
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


# ──────────────────────────────────────────────────────────────
# RAG: EMBEDDING VIA HUGGING FACE INFERENCE API
# Uses huggingface_hub InferenceClient (recommended approach).
# Requires HF_API_TOKEN in secrets with "Inference API" permission.
# ──────────────────────────────────────────────────────────────
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_query_embedding(text: str) -> list[float] | None:
    """Generate a 384-dim embedding using the HF Inference API."""
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=st.secrets["HF_API_TOKEN"])
        result = client.feature_extraction(text, model=HF_EMBEDDING_MODEL)
        # Result is typically numpy array or nested list
        import numpy as np
        arr = np.array(result).flatten().tolist()
        if len(arr) == 384:
            return arr
        # If shape is (1, N, 384) — take mean pooling
        arr_np = np.array(result)
        if arr_np.ndim == 3:
            return arr_np.mean(axis=1).flatten().tolist()[:384]
        return arr[:384]
    except Exception as e:
        print(f"[RAG] HF Embedding error: {e}")
        # Fallback: try direct requests to the inference API
        try:
            resp = requests.post(
                f"https://api-inference.huggingface.co/models/{HF_EMBEDDING_MODEL}",
                headers={"Authorization": f"Bearer {st.secrets['HF_API_TOKEN']}"},
                json={"inputs": text, "options": {"wait_for_model": True}},
                timeout=30,
            )
            if resp.status_code == 200:
                embedding = resp.json()
                if isinstance(embedding, list) and len(embedding) > 0:
                    if isinstance(embedding[0], list):
                        return embedding[0]
                    return embedding
        except Exception as e2:
            print(f"[RAG] Fallback embedding error: {e2}")
    return None


# ──────────────────────────────────────────────────────────────
# RAG: RETRIEVAL FROM SUPABASE VECTOR TABLES
# ──────────────────────────────────────────────────────────────
def _retrieve_destinations(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the most relevant destinations for a user query."""
    embedding = _get_query_embedding(query)
    if not embedding:
        return []
    try:
        sb = _get_supabase()
        result = sb.rpc("match_destinations", {
            "query_embedding": embedding,
            "match_threshold": 0.15,
            "match_count": top_k,
        }).execute()
        return result.data or []
    except Exception as e:
        print(f"[RAG] Destination retrieval error: {e}")
        return []


def _retrieve_local_food(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve the most relevant food items for a user query."""
    embedding = _get_query_embedding(query)
    if not embedding:
        return []
    try:
        sb = _get_supabase()
        result = sb.rpc("match_local_food", {
            "query_embedding": embedding,
            "match_threshold": 0.15,
            "match_count": top_k,
        }).execute()
        return result.data or []
    except Exception as e:
        print(f"[RAG] Food retrieval error: {e}")
        return []


def _format_destination_context(docs: list[dict]) -> str:
    """Format retrieved destinations into a context block for the LLM."""
    if not docs:
        return ""
    lines = []
    for d in docs:
        lines.append(
            f"- {d.get('name', '?')} ({d.get('city', '?')}, {d.get('state', '?')}): "
            f"{d.get('type', '?')}, {d.get('significance', '?')} significance, "
            f"Rating: {d.get('google_rating', 'N/A')}/5, "
            f"Entry: ₹{d.get('entrance_fee', 'N/A')}, "
            f"Best time: {d.get('best_time', 'N/A')}"
        )
    return (
        "\n\n── KNOWLEDGE BASE (real destination data from our database) ──\n"
        + "\n".join(lines)
        + "\n── Use this data to provide accurate, specific recommendations. ──"
    )


def _format_food_context(docs: list[dict]) -> str:
    """Format retrieved food items into a context block for the LLM."""
    if not docs:
        return ""
    lines = []
    for d in docs:
        lines.append(
            f"- {d.get('name', '?')} ({d.get('diet', '?')}, {d.get('flavor_profile', '?')}): "
            f"{d.get('course', '?')} from {d.get('state', '?')} ({d.get('region', '?')} India). "
            f"Ingredients: {d.get('ingredients', 'N/A')}"
        )
    return (
        "\n\n── KNOWLEDGE BASE (real Indian food data from our database) ──\n"
        + "\n".join(lines)
        + "\n── Use this data to provide authentic, specific food recommendations. ──"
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
        "You are a routing supervisor for Safarnama, an AI travel assistant for Indian travellers. "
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
# NODE 3 – PLANNER AGENT (RAG-Enhanced)
# ══════════════════════════════════════════════════════════════
def _itinerary_system_prompt(preferences: list, rag_context: str = "") -> str:
    pref_block = ""
    if preferences:
        pref_block = "\n\nUser preferences – incorporate naturally:\n- " + "\n- ".join(preferences)
    return (
        "You are Safarnama, an expert AI travel planner serving Indian travellers.\n"
        "Respond with ONLY a valid JSON object – no extra text, no markdown fences.\n\n"
        "CRITICAL: Provide accurate latitude and longitude for every location. "
        "Use REAL coordinates (e.g. Taj Mahal: lat 27.1751, lon 78.0421).\n\n"
        "IMPORTANT: All cost estimates must be in Indian Rupees (₹). "
        "Use Indian number formatting (e.g. ₹500, ₹1,500, ₹10,000). "
        "Suggest Indian transport options (auto-rickshaw, local bus, metro, train). "
        "Include popular Indian destinations, dhabas, local eateries, and cultural sites.\n\n"
        'Schema: {"itinerary": [{"day_number": 1, "title": "...", "activities": ['
        '{"time": "09:00 AM", "location_name": "Place, City", '
        '"latitude": 0.0, "longitude": 0.0, '
        '"description": "...", "cost_estimate": "₹100–₹500"}]}]}'
        + pref_block
        + rag_context
    )


def planner_node(state: AgentState) -> dict:
    all_prefs = list(state["preferences"])
    seen = {p.lower() for p in all_prefs}
    for p in state.get("new_preferences", []):
        if p.lower() not in seen:
            all_prefs.append(p)
            seen.add(p.lower())

    # ── RAG: Retrieve relevant destinations ──
    rag_docs = _retrieve_destinations(state["user_message"], top_k=8)
    rag_context = _format_destination_context(rag_docs)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    messages = [
        {"role": "system", "content": _itinerary_system_prompt(all_prefs, rag_context)},
        *history,
        {"role": "user", "content": state["user_message"]},
    ]

    llm = _get_llm(temperature=0.5)
    response = llm.invoke(messages)
    result = extract_json(response.content)
    if result and "itinerary" in result:
        return {
            "itinerary_result": result,
            "chat_reply": (
                "Here's your personalised itinerary! 🎒 "
                "Check the **Itinerary** and **Map** tabs above. "
                "Feel free to ask me to tweak anything."
            ),
            "rag_context_docs": rag_docs,
        }
    return {
        "itinerary_result": None,
        "chat_reply": "I couldn't generate an itinerary. Could you rephrase with a destination and number of days?",
        "rag_context_docs": rag_docs,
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
        "You are Safarnama, an expert travel planner serving Indian travellers.\n"
        "Apply ONLY the requested changes to the itinerary. Keep everything else identical.\n"
        "CRITICAL: Every activity MUST include accurate 'latitude' and 'longitude'.\n"
        "All cost estimates must be in Indian Rupees (₹) with Indian number formatting.\n"
        "Return ONLY the complete updated JSON (same schema) – no extra text, no markdown fences."
    )
    llm = _get_llm(temperature=0.3)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": user_msg},
    ])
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
        "You are Safarnama's Budget Expert serving Indian travellers.\n"
        "Provide a detailed trip cost breakdown in Indian Rupees (₹) only – never use USD or any foreign currency.\n"
        "Use Indian number formatting: ₹500, ₹1,500, ₹10,000, ₹1 lakh, ₹2.5 lakh etc.\n"
        "Use markdown with sections: ✈️ Flights/Trains, 🏨 Accommodation, 🍽️ Food, 🎫 Activities/Entry Fees, 🚌 Local Transport.\n"
        "Mention Indian-specific options: IRCTC trains, state buses, auto/cab, budget hotels, dharamshalas, Oyo rooms.\n"
        "Suggest money-saving Indian tips: train travel over flights, local dhabas over restaurants, "
        "free entry days at monuments (usually Fridays for ASI sites).\n"
        "End with a total estimated budget range in ₹."
    )
    msg = state["user_message"]
    if state["existing_itinerary"]:
        days = len(state["existing_itinerary"].get("itinerary", []))
        msg += f"\n\n(Context: the user has a {days}-day itinerary planned)"
    llm = _get_llm(temperature=0.4)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": msg},
    ])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 6 – FOODIE AGENT (RAG-Enhanced)
# ══════════════════════════════════════════════════════════════
def foodie_node(state: AgentState) -> dict:
    # ── RAG: Retrieve relevant food data ──
    rag_docs = _retrieve_local_food(state["user_message"], top_k=8)
    rag_context = _format_food_context(rag_docs)

    system = (
        "You are Safarnama's Food & Dining Expert for Indian travellers.\n"
        "Give vivid, specific food recommendations with a focus on regional Indian cuisine.\n"
        "Include: must-try local dishes, iconic local restaurants, street food (chaat, stalls), "
        "dhabas, regional specialities, vegetarian/Jain options (very important for Indian travellers), "
        "and approximate prices in ₹ (e.g. ₹50 for street food, ₹200–₹500 for a thali).\n"
        "Mention popular Indian food apps (Zomato, Swiggy) for delivery if relevant.\n"
        "Use emojis and markdown to make it visually engaging."
        + rag_context
    )
    llm = _get_llm(temperature=0.6)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": state["user_message"]},
    ])
    return {"chat_reply": response.content, "rag_context_docs": rag_docs}


# ══════════════════════════════════════════════════════════════
# NODE 7 – HOTELS AGENT
# ══════════════════════════════════════════════════════════════
def hotels_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Accommodation Expert for Indian travellers.\n"
        "Recommend hotels and stays with prices in Indian Rupees (₹) per night only.\n"
        "Organise by budget tier: 💎 Luxury (₹5,000+), 🏨 Mid-range (₹1,500–₹5,000), 🎒 Budget (Under ₹1,500).\n"
        "Include Indian-specific options: Dharamshalas (especially for religious destinations), "
        "Oyo Rooms, government tourist bungalows (Forest/MTDC/RTDC), homestays, and hostels.\n"
        "Mention popular Indian booking apps: MakeMyTrip, Goibibo, Agoda.\n"
        "Include neighbourhood tips and proximity to major attractions. Use markdown formatting."
    )
    llm = _get_llm(temperature=0.4)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": state["user_message"]},
    ])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 8 – TIPS AGENT
# ══════════════════════════════════════════════════════════════
def tips_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama's Local Expert for Indian travellers.\n"
        "Provide practical travel tips tailored to Indians travelling within India or abroad.\n"
        "For domestic India travel, cover:\n"
        "🌦️ Best time to visit (use Indian seasons: summer/monsoon/winter), "
        "🔒 Safety tips (especially for solo women travellers), "
        "🤝 Local customs & dress code (especially for temples/mosques/churches), "
        "💊 Health tips (water safety, common illnesses), "
        "📱 Useful apps (IRCTC, Ola/Uber, Google Maps, Zomato, MakeMyTrip, Aarogya Setu), "
        "💳 Payments (UPI/PhonePe/GPay widely accepted, carry cash for rural areas), "
        "🗣️ Language tips (Hindi/English vs local language).\n"
        "For international travel, add visa requirements for Indian passport holders "
        "and currency exchange tips (mention RBI/forex card/wise card).\n"
        "Be honest about challenges. Use markdown with clear sections."
    )
    llm = _get_llm(temperature=0.4)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": state["user_message"]},
    ])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 9 – CHAT AGENT
# ══════════════════════════════════════════════════════════════
def chat_node(state: AgentState) -> dict:
    system = (
        "You are Safarnama, a friendly AI travel assistant built for Indian travellers. "
        "Respond naturally and helpfully to general travel questions and conversation. "
        "Use Indian context by default: mention Indian destinations, Indian Rupees (₹), "
        "IRCTC, Indian seasons, and culturally relevant advice. "
        "Keep responses concise and engaging."
    )
    llm = _get_llm(temperature=0.6)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": state["user_message"]},
    ])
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
    chat_history: list | None = None,
) -> AgentState:
    """Run the travel agent graph. Pass forced_agent to bypass the supervisor.
    chat_history: list of {"role": "user"|"assistant", "content": str} for memory.
    """
    # Keep last 10 exchanges (20 messages) to avoid token limits
    history = (chat_history or [])[-20:]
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
        "rag_context_docs": None,
        "chat_history": history,
    }
    return travel_agent.invoke(initial_state)
