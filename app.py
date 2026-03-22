"""
Safarnama – AI-Powered Travel Planner
A single-page Streamlit app powered by Groq (llama-3.3-70b-versatile).
Features: signup/login auth, conversational itinerary generation,
silent preference learning, smart replanning, undo history, interactive map.
"""

import copy
import hashlib
import json
import re
import secrets as py_secrets
import time

import folium
import streamlit as st
from geopy.geocoders import Nominatim
from langchain_groq import ChatGroq
from streamlit.components.v1 import html as st_html

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Safarnama – AI Travel Planner",
    page_icon="🧳",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f0c29, #302b63, #24243e);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0d7ff;
    }

    .pref-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.3px;
    }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #888;
        margin-top: -6px;
        margin-bottom: 24px;
    }

    details[data-testid="stExpander"] {
        border: 1px solid rgba(102, 126, 234, 0.25);
        border-radius: 12px;
        margin-bottom: 10px;
        transition: box-shadow 0.3s ease;
    }
    details[data-testid="stExpander"]:hover {
        box-shadow: 0 0 18px rgba(102, 126, 234, 0.2);
    }

    .auth-title {
        font-size: 2.8rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }
    .auth-sub {
        text-align: center;
        color: #999;
        font-size: 0.95rem;
        margin-bottom: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ──────────────────────────────────────────────────────────────
if "users" not in st.session_state:
    st.session_state.users = {}           # {username: {hash, salt}}
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "user_data" not in st.session_state:
    st.session_state.user_data = {}       # {username: {messages, itinerary, ...}}


# ──────────────────────────────────────────────────────────────
# AUTH HELPERS
# ──────────────────────────────────────────────────────────────
def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password with SHA-256 and a random salt."""
    if salt is None:
        salt = py_secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return hashed, salt


def do_signup(username: str, password: str) -> tuple[bool, str]:
    """Register a new user. Returns (success, message)."""
    username = username.strip().lower()
    if not username or not password:
        return False, "Please fill in both fields."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    if username in st.session_state.users:
        return False, "Username already taken. Try another."
    hashed, salt = _hash_password(password)
    st.session_state.users[username] = {"hash": hashed, "salt": salt}
    return True, "✅ Account created! You can now log in."


def do_login(username: str, password: str) -> tuple[bool, str]:
    """Authenticate a user. Returns (success, message)."""
    username = username.strip().lower()
    if not username or not password:
        return False, "Please fill in both fields."
    if username not in st.session_state.users:
        return False, "User not found. Please sign up first."
    user_rec = st.session_state.users[username]
    hashed, _ = _hash_password(password, user_rec["salt"])
    if hashed == user_rec["hash"]:
        return True, "Welcome back!"
    return False, "Incorrect password."


def get_user_data() -> dict:
    """Get or initialise the data bucket for the current user."""
    user = st.session_state.current_user
    if user not in st.session_state.user_data:
        st.session_state.user_data[user] = {
            "messages": [],
            "itinerary": None,
            "preferences": [],
            "history": [],
        }
    return st.session_state.user_data[user]


# ──────────────────────────────────────────────────────────────
# AUTH PAGE (shown when not logged in)
# ──────────────────────────────────────────────────────────────
if not st.session_state.authenticated:
    st.markdown('<p class="auth-title">🧳 Safarnama</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="auth-sub">Your personal AI travel planner — sign in to get started</p>',
        unsafe_allow_html=True,
    )

    login_tab, signup_tab = st.tabs(["🔑 Log In", "✨ Sign Up"])

    with login_tab:
        with st.form("login_form"):
            l_user = st.text_input("Username", key="login_user")
            l_pass = st.text_input("Password", type="password", key="login_pass")
            submitted = st.form_submit_button("Log In", use_container_width=True)
            if submitted:
                ok, msg = do_login(l_user, l_pass)
                if ok:
                    st.session_state.authenticated = True
                    st.session_state.current_user = l_user.strip().lower()
                    st.rerun()
                else:
                    st.error(msg)

    with signup_tab:
        with st.form("signup_form"):
            s_user = st.text_input("Choose a username", key="signup_user")
            s_pass = st.text_input("Choose a password", type="password", key="signup_pass")
            s_pass2 = st.text_input(
                "Confirm password", type="password", key="signup_pass2"
            )
            submitted = st.form_submit_button(
                "Create Account", use_container_width=True
            )
            if submitted:
                if s_pass != s_pass2:
                    st.error("Passwords don't match.")
                else:
                    ok, msg = do_signup(s_user, s_pass)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    st.stop()  # ← Nothing below runs until user is authenticated

# ══════════════════════════════════════════════════════════════
# MAIN APP — only reached when authenticated
# ══════════════════════════════════════════════════════════════

ud = get_user_data()  # shorthand for the current user's data bucket

# ──────────────────────────────────────────────────────────────
# LLM CLIENT SETUP
# ──────────────────────────────────────────────────────────────
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
MODEL_NAME = "llama-3.3-70b-versatile"


def _get_llm(temperature: float = 0.4) -> ChatGroq:
    """Return a ChatGroq instance."""
    return ChatGroq(
        model=MODEL_NAME,
        api_key=GROQ_API_KEY,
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
# SYSTEM PROMPTS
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


# ──────────────────────────────────────────────────────────────
# LLM CALL HELPERS
# ──────────────────────────────────────────────────────────────
def generate_itinerary(user_prompt: str, preferences: list[str]) -> dict | None:
    llm = _get_llm(temperature=0.5)
    system = _build_itinerary_system_prompt(preferences)
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ])
    return extract_json(response.content)


def replan_itinerary(
    user_prompt: str, current_itinerary: dict, preferences: list[str]
) -> dict | None:
    llm = _get_llm(temperature=0.3)
    pref_note = ""
    if preferences:
        pref_note = "\n\nPreferences: " + ", ".join(preferences)
    user_message = (
        f"Current itinerary:\n{json.dumps(current_itinerary, indent=2)}\n\n"
        f"Requested change: {user_prompt}" + pref_note
    )
    response = llm.invoke([
        {"role": "system", "content": REPLAN_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ])
    return extract_json(response.content)


def extract_preferences(user_message: str) -> list[str]:
    llm = _get_llm(temperature=0.0)
    response = llm.invoke([
        {"role": "system", "content": PREFERENCE_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ])
    data = extract_json(response.content)
    if data and "preferences" in data:
        return [p for p in data["preferences"] if isinstance(p, str) and p.strip()]
    return []


def conversational_reply(user_message: str, chat_history: list) -> str:
    llm = _get_llm(temperature=0.6)
    messages = [{"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT}]
    for msg in chat_history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})
    return llm.invoke(messages).content


def classify_intent(user_message: str, has_itinerary: bool) -> str:
    llm = _get_llm(temperature=0.0)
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
        {"role": "user", "content": user_message},
    ])
    word = response.content.strip().lower().strip(".")
    if word in ("plan", "modify", "chat"):
        return word
    # Fallback heuristics
    msg_lower = user_message.lower()
    if has_itinerary and any(
        k in msg_lower for k in ["change", "swap", "replace", "update", "modify"]
    ):
        return "modify"
    if any(k in msg_lower for k in ["plan", "trip", "itinerary", "travel to", "days in"]):
        return "plan"
    return "chat"


# ──────────────────────────────────────────────────────────────
# GEOCODING (cached)
# ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=3600)
def geocode_location(location_name: str) -> tuple[float, float] | None:
    try:
        geolocator = Nominatim(user_agent="safarnama-travel-app")
        loc = geolocator.geocode(location_name, timeout=5)
        if loc:
            return (loc.latitude, loc.longitude)
    except Exception:
        pass
    return None


def get_itinerary_locations(itinerary: dict) -> list[dict]:
    locations: list[dict] = []
    if not itinerary or "itinerary" not in itinerary:
        return locations
    for day in itinerary["itinerary"]:
        day_num = day.get("day_number", "?")
        for act in day.get("activities", []):
            name = act.get("location_name", "")
            if not name:
                continue
            coords = geocode_location(name)
            if coords:
                locations.append({
                    "name": name,
                    "lat": coords[0],
                    "lon": coords[1],
                    "day": day_num,
                    "time": act.get("time", ""),
                })
            time.sleep(0.15)
    return locations


# ──────────────────────────────────────────────────────────────
# RENDER HELPERS
# ──────────────────────────────────────────────────────────────
def render_itinerary(itinerary: dict):
    if not itinerary or "itinerary" not in itinerary:
        return
    for day in itinerary["itinerary"]:
        day_num = day.get("day_number", "?")
        title = day.get("title", f"Day {day_num}")
        with st.expander(f"📅  Day {day_num} — {title}", expanded=(day_num == 1)):
            for act in day.get("activities", []):
                col1, col2 = st.columns([1, 4])
                with col1:
                    st.markdown(f"**🕐 {act.get('time', '')}**")
                with col2:
                    st.markdown(f"**{act.get('location_name', 'Unknown')}**")
                    if act.get("description"):
                        st.caption(act["description"])
                    if act.get("cost_estimate"):
                        st.markdown(f"💰 *{act['cost_estimate']}*")
                st.divider()


def render_map(itinerary: dict):
    """Render an interactive Folium map as raw HTML (bypasses st_folium bugs)."""
    if not itinerary:
        return
    try:
        with st.spinner("📍 Plotting locations on map…"):
            locations = get_itinerary_locations(itinerary)
        if not locations:
            st.info("Could not geocode any locations for the map.")
            return

        avg_lat = sum(loc["lat"] for loc in locations) / len(locations)
        avg_lon = sum(loc["lon"] for loc in locations) / len(locations)

        m = folium.Map(
            location=[avg_lat, avg_lon],
            zoom_start=11,
            tiles="CartoDB dark_matter",
        )

        day_colors = [
            "#667eea", "#f093fb", "#4fd1c5", "#f6ad55",
            "#fc8181", "#68d391", "#63b3ed", "#d6bcfa",
        ]

        for loc in locations:
            ci = (
                (loc["day"] - 1) % len(day_colors)
                if isinstance(loc["day"], int)
                else 0
            )
            popup_html = (
                f"<b>Day {loc['day']}</b> · {loc['time']}<br>"
                f"<span style='font-size:13px'>{loc['name']}</span>"
            )
            folium.CircleMarker(
                location=[loc["lat"], loc["lon"]],
                radius=9,
                color=day_colors[ci],
                fill=True,
                fill_color=day_colors[ci],
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=loc["name"],
            ).add_to(m)

        # Render as raw HTML — avoids st_folium serialisation issues
        st_html(m._repr_html_(), height=450)

    except Exception as e:
        st.warning(f"⚠️ Could not render the map: {e}")


# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧳 Safarnama")
    st.caption(f"Logged in as **{st.session_state.current_user}**")
    st.divider()

    # ── Learned Profile ──
    st.markdown("### 🧠 Learned Profile")
    if ud["preferences"]:
        badges = "".join(
            f'<span class="pref-badge">{p}</span>' for p in ud["preferences"]
        )
        st.markdown(badges, unsafe_allow_html=True)
    else:
        st.caption("No preferences detected yet. Start chatting!")

    st.divider()

    # ── Version History ──
    st.markdown("### ⏪ Version History")
    undo_count = len(ud["history"])
    st.caption(f"{undo_count} undo step{'s' if undo_count != 1 else ''} available")
    if undo_count > 0:
        if st.button("↩️  Undo Last Replan", use_container_width=True):
            ud["itinerary"] = ud["history"].pop()
            st.rerun()

    st.divider()

    # ── Actions ──
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️  Fresh", use_container_width=True):
            ud["messages"] = []
            ud["itinerary"] = None
            ud["preferences"] = []
            ud["history"] = []
            st.rerun()
    with col2:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.current_user = None
            st.rerun()


# ──────────────────────────────────────────────────────────────
# MAIN UI
# ──────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">Safarnama</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Plan stunning trips through conversation — powered by AI ✨</p>',
    unsafe_allow_html=True,
)

# ── Map + Itinerary tabs ──
if ud["itinerary"]:
    map_tab, plan_tab = st.tabs(["🗺️ Map", "📋 Itinerary"])
    with map_tab:
        render_map(ud["itinerary"])
    with plan_tab:
        render_itinerary(ud["itinerary"])

# ── Chat history ──
for msg in ud["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ──
if user_input := st.chat_input("Where would you like to go? ✈️"):
    # Show user message
    ud["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Background preference extraction (silent) ──
    with st.spinner(""):
        new_prefs = extract_preferences(user_input)
        if new_prefs:
            existing = set(p.lower() for p in ud["preferences"])
            for p in new_prefs:
                if p.lower() not in existing:
                    ud["preferences"].append(p)
                    existing.add(p.lower())

    # ── Classify user intent ──
    has_itinerary = ud["itinerary"] is not None
    intent = classify_intent(user_input, has_itinerary)

    # ── Handle intent ──
    if intent == "plan":
        with st.chat_message("assistant"):
            with st.spinner("✈️ Crafting your itinerary…"):
                result = generate_itinerary(user_input, ud["preferences"])

            if result and "itinerary" in result:
                if ud["itinerary"]:
                    ud["history"].append(copy.deepcopy(ud["itinerary"]))
                ud["itinerary"] = result
                reply = (
                    "Here's your personalised itinerary! 🎒 "
                    "Check the **Itinerary** and **Map** tabs above. "
                    "Feel free to ask me to tweak anything."
                )
                st.markdown(reply)
            else:
                reply = (
                    "I'm sorry, I couldn't generate a proper itinerary. "
                    "Could you rephrase your request with the destination "
                    "and number of days?"
                )
                st.warning(reply)

        ud["messages"].append({"role": "assistant", "content": reply})
        st.rerun()

    elif intent == "modify":
        if not has_itinerary:
            with st.chat_message("assistant"):
                reply = (
                    "I don't have an active itinerary to modify yet. "
                    "Tell me where you'd like to go and I'll plan one!"
                )
                st.info(reply)
            ud["messages"].append({"role": "assistant", "content": reply})
        else:
            with st.chat_message("assistant"):
                with st.spinner("🔄 Updating your itinerary…"):
                    result = replan_itinerary(
                        user_input, ud["itinerary"], ud["preferences"]
                    )

                if result and "itinerary" in result:
                    ud["history"].append(copy.deepcopy(ud["itinerary"]))
                    ud["itinerary"] = result
                    reply = (
                        "Done! I've updated your itinerary. ✏️ "
                        "Check the tabs above. You can always hit "
                        "**Undo** in the sidebar."
                    )
                    st.markdown(reply)
                else:
                    reply = (
                        "I had trouble updating the itinerary. "
                        "Could you try rephrasing your modification?"
                    )
                    st.warning(reply)

            ud["messages"].append({"role": "assistant", "content": reply})
            st.rerun()

    else:  # chat
        with st.chat_message("assistant"):
            with st.spinner("💬"):
                reply = conversational_reply(user_input, ud["messages"])
            st.markdown(reply)
        ud["messages"].append({"role": "assistant", "content": reply})
