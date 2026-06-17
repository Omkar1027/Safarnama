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
    preferences: dict
    existing_itinerary: Optional[dict]
    new_preferences: dict
    itinerary_result: Optional[dict]
    chat_reply: str
    error: Optional[str]
    rag_context_docs: Optional[List[dict]]  # RAG: retrieved docs for UI display
    chat_history: List[dict]    # [{"role": "user/assistant", "content": "..."}]


# ──────────────────────────────────────────────────────────────
# AGENT REGISTRY  (imported by app.py for UI)
# ──────────────────────────────────────────────────────────────
AGENT_REGISTRY = {
    "operations_lead": {"icon": "🏗️", "label": "Operations Lead", "desc": "Execution timeline & volunteer roles"},
    "budget_assessor": {"icon": "💰", "label": "Budget Assessor", "desc": "Analyze campaign goals against budget constraints"},
    "pr_and_outreach": {"icon": "📢", "label": "PR & Outreach", "desc": "Draft social media, WhatsApp texts, & email templates"},
    "risk_mitigator":  {"icon": "🛡️", "label": "Risk Mitigator", "desc": "Identify points of failure & provide backup plans"},
}

# Only these agents run through the preference extractor before execution
ITINERARY_AGENTS = {"operations_lead", "budget_assessor", "pr_and_outreach", "risk_mitigator"}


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
    system = (
        "You are a routing supervisor for the NayePankh Campaign Planner. "
        "Classify the user message into EXACTLY one of these agent names:\n"
        "- 'operations_lead' : If the user asks about timelines or how to execute.\n"
        "- 'budget_assessor' : If the user asks about money or expenses.\n"
        "- 'pr_and_outreach' : If the user asks about marketing, messages, or permissions.\n"
        "- 'risk_mitigator'  : If the user asks 'what could go wrong?' or about risks.\n"
        "- 'chat'            : General conversation or if the routing should FINISH without an expert.\n\n"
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
        "You are an AI coordinator for the NayePankh Foundation volunteer onboarding system.\n"
        "Analyze the user message and extract NGO campaign logistics data.\n"
        "The schema you must extract properties for:\n"
        "- campaign_domain (e.g., Education, Health, Awareness, Relief)\n"
        "- target_scale (e.g., 500 people, 100 students)\n"
        "- budget_constraint (e.g., High, Low, Exact INR amount)\n"
        "- estimated_timeline (e.g., 4 weeks, urgent)\n"
        "- volunteers_required (e.g., integers or estimates)\n\n"
        "Current extracted details:\n"
        f"{json.dumps(state.get('preferences', {}))}\n\n"
        "Return ONLY a valid JSON object representing the UPDATED or NEW fields based on the user's latest message.\n"
        "Only include fields from the schema that have been mentioned or updated. Do not output any other text or markdown."
    )
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in state.get("chat_history", [])[-4:]
    ]
    response = llm.invoke([
        {"role": "system", "content": system},
        *history,
        {"role": "user", "content": state["user_message"]},
    ])
    data = extract_json(response.content)
    if isinstance(data, dict):
        return {"new_preferences": data}
    return {"new_preferences": {}}


# ══════════════════════════════════════════════════════════════
# NEW NGO AGENT NODES
# ══════════════════════════════════════════════════════════════

def operations_lead_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.4)
    prefs_str = json.dumps(state.get("preferences", {}), indent=2)
    system = (
        "You are the Project Manager for NayePankh Foundation. "
        "Your job is to take the campaign idea and the Live Campaign Brief data, and output a strict, week-by-week execution timeline. "
        "Define exact volunteer roles (e.g., 5 for sorting, 2 for transport).\n\n"
        f"Live Campaign Brief:\n{prefs_str}"
    )
    history = [{"role": m["role"], "content": m["content"]} for m in state.get("chat_history", [])]
    response = llm.invoke([{"role": "system", "content": system}, *history, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}

def budget_assessor_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.4)
    prefs_str = json.dumps(state.get("preferences", {}), indent=2)
    system = (
        "You are the Finance Head. Analyze the campaign goals against the budget constraint. "
        "Allocate funds strictly across transport, logistics, and marketing. "
        "If the budget is mathematically impossible, flag it immediately and suggest sponsorship strategies.\n\n"
        f"Live Campaign Brief:\n{prefs_str}"
    )
    history = [{"role": m["role"], "content": m["content"]} for m in state.get("chat_history", [])]
    response = llm.invoke([{"role": "system", "content": system}, *history, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}

def pr_and_outreach_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.5)
    prefs_str = json.dumps(state.get("preferences", {}), indent=2)
    system = (
        "You are the Communications Head. Draft social media captions, WhatsApp forward texts to recruit college volunteers, and formal email templates for securing local permissions.\n\n"
        f"Live Campaign Brief:\n{prefs_str}"
    )
    history = [{"role": m["role"], "content": m["content"]} for m in state.get("chat_history", [])]
    response = llm.invoke([{"role": "system", "content": system}, *history, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}

def risk_mitigator_node(state: AgentState) -> dict:
    llm = _get_llm(temperature=0.4)
    prefs_str = json.dumps(state.get("preferences", {}), indent=2)
    system = (
        "You are the QA Lead. Analyze the proposed operations timeline and identify 3 critical points of failure (e.g., weather, permit delays, volunteer drop-out). Provide a backup plan for each.\n\n"
        f"Live Campaign Brief:\n{prefs_str}"
    )
    history = [{"role": m["role"], "content": m["content"]} for m in state.get("chat_history", [])]
    response = llm.invoke([{"role": "system", "content": system}, *history, {"role": "user", "content": state["user_message"]}])
    return {"chat_reply": response.content}


# ══════════════════════════════════════════════════════════════
# NODE 6 – CHAT AGENT
# ══════════════════════════════════════════════════════════════
def chat_node(state: AgentState) -> dict:
    system = (
        "You are the NayePankh Foundation AI Assistant. "
        "Respond naturally and helpfully to general questions, greetings, and conversations. "
        "Use NGO context by default: explain that NayePankh is a student-led NGO working across India "
        "on education, youth empowerment, and skill development, offering 1-month remote internships.\n"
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
    return "chat"


def route_after_prefs(state: AgentState) -> str:
    return state["active_agent"]  # "onboarder" or "modify"


# ══════════════════════════════════════════════════════════════
# GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════
graph = StateGraph(AgentState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("preference_extractor", preference_extractor_node)
graph.add_node("operations_lead", operations_lead_node)
graph.add_node("budget_assessor", budget_assessor_node)
graph.add_node("pr_and_outreach", pr_and_outreach_node)
graph.add_node("risk_mitigator", risk_mitigator_node)
graph.add_node("chat", chat_node)

graph.set_entry_point("supervisor")

graph.add_conditional_edges("supervisor", route_after_supervisor, {
    "needs_prefs": "preference_extractor",
    "chat": "chat",
})

graph.add_conditional_edges("preference_extractor", route_after_prefs, {
    "operations_lead": "operations_lead",
    "budget_assessor": "budget_assessor",
    "pr_and_outreach": "pr_and_outreach",
    "risk_mitigator": "risk_mitigator",
})

for node_name in ["operations_lead", "budget_assessor", "pr_and_outreach", "risk_mitigator", "chat"]:
    graph.add_edge(node_name, END)

travel_agent = graph.compile()


# ══════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════
def run_agent(
    user_message: str,
    preferences: dict,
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
        "new_preferences": {},
        "itinerary_result": None,
        "chat_reply": "",
        "error": None,
        "rag_context_docs": None,
        "chat_history": history,
    }
    return travel_agent.invoke(initial_state)
