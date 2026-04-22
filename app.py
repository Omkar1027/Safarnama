"""
Safarnama – AI-Powered Travel Planner
A single-page Streamlit app powered by Groq (llama-3.3-70b-versatile).
Features: signup/login auth, conversational itinerary generation,
silent preference learning, smart replanning, undo history, interactive map.

Core LLM reasoning runs through a LangGraph StateGraph (see agent.py).
"""

import copy
import hashlib
import json
import secrets as py_secrets
import time

import folium
import streamlit as st
from geopy.geocoders import Nominatim


from agent import run_agent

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
    """Render an interactive Folium map with numbered markers and route lines."""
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
            zoom_start=13,
        )

        # Add multiple tile layers for reliability
        folium.TileLayer(
            tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr="© OpenStreetMap contributors",
            name="OpenStreetMap",
        ).add_to(m)


        day_colors = [
            "#667eea", "#f093fb", "#4fd1c5", "#f6ad55",
            "#fc8181", "#68d391", "#63b3ed", "#d6bcfa",
        ]

        # Group locations by day for drawing route lines
        from collections import defaultdict
        days = defaultdict(list)

        stop_number = 0
        for loc in locations:
            stop_number += 1
            ci = (
                (loc["day"] - 1) % len(day_colors)
                if isinstance(loc["day"], int)
                else 0
            )
            color = day_colors[ci]
            days[loc["day"]].append(loc)

            popup_html = (
                f"<b>Stop {stop_number}</b> · Day {loc['day']} · {loc['time']}<br>"
                f"<span style='font-size:13px'>{loc['name']}</span>"
            )

            # Numbered marker icon
            icon_html = f"""
            <div style="
                background: {color};
                color: white;
                width: 28px;
                height: 28px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 700;
                font-size: 13px;
                font-family: 'Inter', sans-serif;
                border: 2.5px solid white;
                box-shadow: 0 2px 6px rgba(0,0,0,0.35);
            ">{stop_number}</div>
            """

            folium.Marker(
                location=[loc["lat"], loc["lon"]],
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"#{stop_number} {loc['name']}",
                icon=folium.DivIcon(
                    html=icon_html,
                    icon_size=(28, 28),
                    icon_anchor=(14, 14),
                ),
            ).add_to(m)

        # Draw route lines connecting stops within each day
        for day_num, day_locs in days.items():
            if len(day_locs) < 2:
                continue
            ci = (
                (day_num - 1) % len(day_colors)
                if isinstance(day_num, int)
                else 0
            )
            coords = [[loc["lat"], loc["lon"]] for loc in day_locs]

            # Route polyline
            folium.PolyLine(
                locations=coords,
                color=day_colors[ci],
                weight=3,
                opacity=0.8,
                dash_array="8 6",
            ).add_to(m)

            # Arrow markers at midpoints
            for i in range(len(coords) - 1):
                mid_lat = (coords[i][0] + coords[i + 1][0]) / 2
                mid_lon = (coords[i][1] + coords[i + 1][1]) / 2

                import math
                dlat = coords[i + 1][0] - coords[i][0]
                dlon = coords[i + 1][1] - coords[i][1]
                angle = math.degrees(math.atan2(dlon, dlat))

                arrow_html = f"""
                <div style="
                    color: {day_colors[ci]};
                    font-size: 18px;
                    font-weight: bold;
                    transform: rotate({90 - angle}deg);
                    text-shadow: 0 0 3px rgba(0,0,0,0.5);
                ">➤</div>
                """
                folium.Marker(
                    location=[mid_lat, mid_lon],
                    icon=folium.DivIcon(
                        html=arrow_html,
                        icon_size=(18, 18),
                        icon_anchor=(9, 9),
                    ),
                ).add_to(m)

        # Render as raw HTML in iframe
        import streamlit.components.v1 as components
        map_html = m.get_root().render()
        components.html(map_html, height=480)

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

    # ── Run the LangGraph agent ──
    with st.chat_message("assistant"):
        with st.spinner("🧠 Thinking…"):
            result = run_agent(user_input, ud["preferences"], ud["itinerary"])

        intent = result["intent"]
        reply = result["chat_reply"]

        # ── Update preferences silently ──
        new_prefs = result.get("new_preferences", [])
        if new_prefs:
            existing = set(p.lower() for p in ud["preferences"])
            for p in new_prefs:
                if p.lower() not in existing:
                    ud["preferences"].append(p)
                    existing.add(p.lower())

        # ── Handle itinerary results ──
        if intent == "plan":
            itinerary = result.get("itinerary_result")
            if itinerary and "itinerary" in itinerary:
                if ud["itinerary"]:
                    ud["history"].append(copy.deepcopy(ud["itinerary"]))
                ud["itinerary"] = itinerary
                st.markdown(reply)
            else:
                st.warning(reply)

        elif intent == "modify":
            itinerary = result.get("itinerary_result")
            if result.get("error") == "no_existing_itinerary":
                st.info(reply)
            elif itinerary and "itinerary" in itinerary:
                ud["history"].append(copy.deepcopy(ud["itinerary"]))
                ud["itinerary"] = itinerary
                st.markdown(reply)
            else:
                st.warning(reply)

        else:  # chat
            st.markdown(reply)

    ud["messages"].append({"role": "assistant", "content": reply})

    # Rerun for plan/modify to refresh map + itinerary tabs
    if intent in ("plan", "modify"):
        st.rerun()
