"""
NayePankh Campaign Planner
Streamlit app with Supabase persistence, chat history, and interactive maps.
"""

import copy
import hashlib
import json
import math
import secrets as py_secrets
import time
import uuid as uuid_lib
from collections import defaultdict
from datetime import datetime, timezone

import folium
import streamlit as st
from geopy.geocoders import Nominatim
from supabase import create_client, Client

from agent import run_agent, AGENT_REGISTRY, ITINERARY_AGENTS

# ── PAGE CONFIG ──
st.set_page_config(page_title="NayePankh Campaign Planner", page_icon="🌱", layout="wide")

# ── SUPABASE CLIENT ──
supabase_client: Client = create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])

# ── CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body { font-family: 'Inter', sans-serif; }
div, p, h1, h2, h3, h4, h5, h6, label, button, input, textarea, select { font-family: 'Inter', sans-serif; }
section[data-testid="stSidebar"] { background: linear-gradient(160deg, #0f0c29, #302b63, #24243e); }
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 { color: #e0d7ff; }
.pref-badge {
    display: inline-block; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white; padding: 4px 12px; border-radius: 20px; margin: 3px;
    font-size: 0.82rem; font-weight: 600; letter-spacing: 0.3px;
}
.hero-title {
    font-size: 2.6rem; font-weight: 700;
    background: linear-gradient(135deg, #667eea, #f093fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0;
}
.hero-sub { font-size: 1.05rem; color: #888; margin-top: -6px; margin-bottom: 24px; }
details[data-testid="stExpander"] {
    border: 1px solid rgba(102, 126, 234, 0.25); border-radius: 12px;
    margin-bottom: 10px; transition: box-shadow 0.3s ease;
}
details[data-testid="stExpander"]:hover { box-shadow: 0 0 18px rgba(102, 126, 234, 0.2); }
.auth-title {
    font-size: 2.8rem; font-weight: 700; text-align: center;
    background: linear-gradient(135deg, #667eea, #f093fb);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 4px;
}
.auth-sub { text-align: center; color: #999; font-size: 0.95rem; margin-bottom: 30px; }
.chat-item {
    padding: 8px 12px; border-radius: 8px; margin-bottom: 4px; cursor: pointer;
    color: #ccc; font-size: 0.85rem; border: 1px solid rgba(255,255,255,0.08);
    transition: all 0.2s ease; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.chat-item:hover { background: rgba(102, 126, 234, 0.2); color: white; }
.chat-item-active {
    background: rgba(102, 126, 234, 0.3); color: white;
    border-color: rgba(102, 126, 234, 0.5);
}
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ──
for key, default in [
    ("authenticated", False), ("current_user", None),
    ("active_convo_id", None), ("messages", []),
    ("itinerary", None), ("preferences", {}),
    ("conversations_list", []),
    ("agent_override", ""),     # set when user clicks an agent pill
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ══════════════════════════════════════════════════════════════
# SESSION MANAGEMENT
# ══════════════════════════════════════════════════════════════
def check_existing_session() -> str | None:
    token = st.query_params.get("token")
    if not token:
        return None
    try:
        now_str = datetime.now(timezone.utc).isoformat()
        result = (supabase_client.table("sessions").select("username")
                  .eq("session_token", token).gte("expires_at", now_str).execute())
        if result.data:
            return result.data[0]["username"]
    except Exception:
        pass
    return None

def create_session(username: str):
    token = str(uuid_lib.uuid4())
    supabase_client.table("sessions").insert({"session_token": token, "username": username}).execute()
    st.query_params["token"] = token

def destroy_session():
    token = st.query_params.get("token")
    if token:
        try:
            supabase_client.table("sessions").delete().eq("session_token", token).execute()
        except Exception:
            pass
    st.query_params.clear()

# Auto-login
if not st.session_state.authenticated:
    _session_user = check_existing_session()
    if _session_user:
        st.session_state.authenticated = True
        st.session_state.current_user = _session_user


# ══════════════════════════════════════════════════════════════
# AUTH HELPERS
# ══════════════════════════════════════════════════════════════
def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    if salt is None:
        salt = py_secrets.token_hex(16)
    return hashlib.sha256((salt + password).encode()).hexdigest(), salt

def do_signup(username: str, password: str) -> tuple[bool, str]:
    username = username.strip().lower()
    if not username or not password:
        return False, "Please fill in both fields."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    existing = supabase_client.table("users").select("id").eq("username", username).execute()
    if existing.data:
        return False, "Username already taken. Try another."
    hashed, salt = _hash_password(password)
    supabase_client.table("users").insert({"username": username, "password_hash": hashed, "salt": salt}).execute()
    return True, "✅ Account created! You can now log in."

def do_login(username: str, password: str) -> tuple[bool, str]:
    username = username.strip().lower()
    if not username or not password:
        return False, "Please fill in both fields."
    result = supabase_client.table("users").select("*").eq("username", username).execute()
    if not result.data:
        return False, "User not found. Please sign up first."
    user_rec = result.data[0]
    hashed, _ = _hash_password(password, user_rec["salt"])
    if hashed == user_rec["password_hash"]:
        return True, "Welcome back!"
    return False, "Incorrect password."


# ══════════════════════════════════════════════════════════════
# DATABASE HELPERS
# ══════════════════════════════════════════════════════════════
def db_load_conversations(username: str) -> list[dict]:
    result = (supabase_client.table("conversations").select("id, title, updated_at")
              .eq("username", username).order("updated_at", desc=True).execute())
    return result.data or []

def db_create_conversation(username: str, title: str) -> int:
    result = supabase_client.table("conversations").insert({"username": username, "title": title}).execute()
    return result.data[0]["id"]

def db_update_conversation(convo_id: int, title: str | None = None):
    updates = {"updated_at": datetime.now(timezone.utc).isoformat()}
    if title:
        updates["title"] = title
    supabase_client.table("conversations").update(updates).eq("id", convo_id).execute()

def db_delete_conversation(convo_id: int):
    supabase_client.table("conversations").delete().eq("id", convo_id).execute()

def db_load_messages(convo_id: int) -> list[dict]:
    result = (supabase_client.table("chat_messages").select("role, content")
              .eq("conversation_id", convo_id).order("created_at").execute())
    return result.data or []

def db_save_message(convo_id: int, role: str, content: str):
    supabase_client.table("chat_messages").insert({"conversation_id": convo_id, "role": role, "content": content}).execute()

def db_load_current_itinerary(convo_id: int) -> dict | None:
    result = (supabase_client.table("itineraries").select("itinerary_data")
              .eq("conversation_id", convo_id).eq("is_current", True)
              .order("created_at", desc=True).limit(1).execute())
    if result.data:
        return result.data[0]["itinerary_data"]
    return None

def db_save_itinerary(convo_id: int, data: dict):
    supabase_client.table("itineraries").update({"is_current": False}).eq("conversation_id", convo_id).eq("is_current", True).execute()
    supabase_client.table("itineraries").insert({"conversation_id": convo_id, "itinerary_data": json.dumps(data) if isinstance(data, dict) else data, "is_current": True}).execute()

def db_undo_itinerary(convo_id: int) -> dict | None:
    current = (supabase_client.table("itineraries").select("id")
               .eq("conversation_id", convo_id).eq("is_current", True)
               .order("created_at", desc=True).limit(1).execute())
    if not current.data:
        return None
    supabase_client.table("itineraries").delete().eq("id", current.data[0]["id"]).execute()
    prev = (supabase_client.table("itineraries").select("id, itinerary_data")
            .eq("conversation_id", convo_id).order("created_at", desc=True).limit(1).execute())
    if prev.data:
        supabase_client.table("itineraries").update({"is_current": True}).eq("id", prev.data[0]["id"]).execute()
        return prev.data[0]["itinerary_data"]
    return None

def db_get_undo_count(convo_id: int) -> int:
    result = (supabase_client.table("itineraries").select("id")
              .eq("conversation_id", convo_id).execute())
    return max(0, len(result.data) - 1) if result.data else 0

def db_load_preferences(username: str) -> list[str]:
    result = supabase_client.table("preferences").select("preference").eq("username", username).execute()
    return [p["preference"] for p in (result.data or [])]

def db_save_preference(username: str, pref: str):
    try:
        supabase_client.table("preferences").upsert(
            {"username": username, "preference": pref},
            on_conflict="username,preference"
        ).execute()
    except Exception:
        pass


def load_conversation_data(convo_id: int):
    """Load messages and itinerary for a conversation into session state."""
    st.session_state.active_convo_id = convo_id
    st.session_state.messages = db_load_messages(convo_id)
    itinerary = db_load_current_itinerary(convo_id)
    if isinstance(itinerary, str):
        try:
            itinerary = json.loads(itinerary)
        except Exception:
            itinerary = None
    st.session_state.itinerary = itinerary


# ══════════════════════════════════════════════════════════════
# AUTH PAGE
# ══════════════════════════════════════════════════════════════
if not st.session_state.authenticated:
    st.markdown('<p class="auth-title">🌱 NayePankh Hub</p>', unsafe_allow_html=True)
    st.markdown('<p class="auth-sub">Your NGO onboarding & operations coordinator — sign in to get started</p>', unsafe_allow_html=True)
    login_tab, signup_tab = st.tabs(["🔑 Log In", "✨ Sign Up"])
    with login_tab:
        with st.form("login_form"):
            l_user = st.text_input("Username", key="login_user")
            l_pass = st.text_input("Password", type="password", key="login_pass")
            if st.form_submit_button("Log In", use_container_width=True):
                ok, msg = do_login(l_user, l_pass)
                if ok:
                    uname = l_user.strip().lower()
                    st.session_state.authenticated = True
                    st.session_state.current_user = uname
                    create_session(uname)
                    st.rerun()
                else:
                    st.error(msg)
    with signup_tab:
        with st.form("signup_form"):
            s_user = st.text_input("Choose a username", key="signup_user")
            s_pass = st.text_input("Choose a password", type="password", key="signup_pass")
            s_pass2 = st.text_input("Confirm password", type="password", key="signup_pass2")
            if st.form_submit_button("Create Account", use_container_width=True):
                if s_pass != s_pass2:
                    st.error("Passwords don't match.")
                else:
                    ok, msg = do_signup(s_user, s_pass)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
    st.stop()

# ══════════════════════════════════════════════════════════════
# MAIN APP (authenticated)
# ══════════════════════════════════════════════════════════════
username = st.session_state.current_user

# Load preferences from DB
raw_prefs = db_load_preferences(username)
latest_ts = 0
prefs_dict = {}
for p in raw_prefs:
    try:
        obj = json.loads(p)
        if isinstance(obj, dict) and obj.get("_ts", 0) >= latest_ts:
            latest_ts = obj.get("_ts", 0)
            prefs_dict = {k: v for k, v in obj.items() if k != "_ts"}
    except:
        pass
st.session_state.preferences = prefs_dict

# Load conversations list
st.session_state.conversations_list = db_load_conversations(username)

# If active convo but no messages loaded, load them
if st.session_state.active_convo_id and not st.session_state.messages:
    load_conversation_data(st.session_state.active_convo_id)


# ── GEOCODING ──
@st.cache_data(show_spinner=False, ttl=3600)
def geocode_location(location_name: str) -> tuple[float, float] | None:
    try:
        geolocator = Nominatim(user_agent="nayepankh-campaign-planner")
        loc = geolocator.geocode(location_name, timeout=5)
        if loc:
            return (loc.latitude, loc.longitude)
    except Exception:
        pass
    return None


def get_itinerary_locations(itinerary: dict) -> list[dict]:
    locations = []
    if not itinerary or "itinerary" not in itinerary:
        return locations
    for day in itinerary["itinerary"]:
        day_num = day.get("day_number", "?")
        for act in day.get("activities", []):
            name = act.get("location_name", "")
            if not name:
                continue
            lat, lon = act.get("latitude"), act.get("longitude")
            if lat is not None and lon is not None:
                try:
                    lat, lon = float(lat), float(lon)
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        locations.append({"name": name, "lat": lat, "lon": lon, "day": day_num, "time": act.get("time", "")})
                        continue
                except (ValueError, TypeError):
                    pass
            coords = geocode_location(name)
            if coords:
                locations.append({"name": name, "lat": coords[0], "lon": coords[1], "day": day_num, "time": act.get("time", "")})
            time.sleep(0.15)
    return locations


# ── RENDER HELPERS ──
def render_itinerary(itinerary: dict):
    if not itinerary or "itinerary" not in itinerary:
        return
    for day in itinerary["itinerary"]:
        day_num = day.get("day_number", "?")
        title = day.get("title", f"Week {day_num}")
        with st.expander(f"📅  {title}", expanded=(day_num == 1)):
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
    if not itinerary:
        return
    try:
        with st.spinner("📍 Plotting locations on map…"):
            locations = get_itinerary_locations(itinerary)
        if not locations:
            st.info("Could not geocode any locations for the map.")
            return
        avg_lat = sum(l["lat"] for l in locations) / len(locations)
        avg_lon = sum(l["lon"] for l in locations) / len(locations)
        m = folium.Map(location=[avg_lat, avg_lon], zoom_start=13)
        folium.TileLayer(tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
                         attr="© OpenStreetMap contributors", name="OpenStreetMap").add_to(m)
        day_colors = ["#667eea", "#f093fb", "#4fd1c5", "#f6ad55", "#fc8181", "#68d391", "#63b3ed", "#d6bcfa"]
        days = defaultdict(list)
        stop_number = 0
        for loc in locations:
            stop_number += 1
            ci = (loc["day"] - 1) % len(day_colors) if isinstance(loc["day"], int) else 0
            color = day_colors[ci]
            days[loc["day"]].append(loc)
            popup_html = f"<b>Milestone {stop_number}</b> · Week {loc['day']} · {loc['time']}<br><span style='font-size:13px'>{loc['name']}</span>"
            icon_html = f"""<div style="background:{color};color:white;width:28px;height:28px;border-radius:50%;
                display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;
                font-family:'Inter',sans-serif;border:2.5px solid white;box-shadow:0 2px 6px rgba(0,0,0,0.35);
            ">{stop_number}</div>"""
            folium.Marker(location=[loc["lat"], loc["lon"]], popup=folium.Popup(popup_html, max_width=260),
                          tooltip=f"#{stop_number} {loc['name']}",
                          icon=folium.DivIcon(html=icon_html, icon_size=(28, 28), icon_anchor=(14, 14))).add_to(m)
        for day_num, day_locs in days.items():
            if len(day_locs) < 2:
                continue
            ci = (day_num - 1) % len(day_colors) if isinstance(day_num, int) else 0
            coords = [[l["lat"], l["lon"]] for l in day_locs]
            folium.PolyLine(locations=coords, color=day_colors[ci], weight=3, opacity=0.8, dash_array="8 6").add_to(m)
            for i in range(len(coords) - 1):
                mid = [(coords[i][0] + coords[i+1][0])/2, (coords[i][1] + coords[i+1][1])/2]
                angle = math.degrees(math.atan2(coords[i+1][1]-coords[i][1], coords[i+1][0]-coords[i][0]))
                arrow = f'<div style="color:{day_colors[ci]};font-size:18px;font-weight:bold;transform:rotate({90-angle}deg);text-shadow:0 0 3px rgba(0,0,0,0.5);">➤</div>'
                folium.Marker(location=mid, icon=folium.DivIcon(html=arrow, icon_size=(18,18), icon_anchor=(9,9))).add_to(m)
        import streamlit.components.v1 as components
        components.html(m.get_root().render(), height=480)
    except Exception as e:
        st.warning(f"⚠️ Could not render the map: {e}")


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌱 NayePankh Campaign Planner")
    st.caption(f"Logged in as **{username}**")
    st.divider()

    # ── New Chat ──
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.active_convo_id = None
        st.session_state.messages = []
        st.session_state.itinerary = None
        st.rerun()

    # ── Chat History ──
    st.markdown("### 💬 Chat History")
    convos = st.session_state.conversations_list
    if convos:
        for convo in convos:
            is_active = st.session_state.active_convo_id == convo["id"]
            css_class = "chat-item chat-item-active" if is_active else "chat-item"
            col_btn, col_del = st.columns([5, 1])
            with col_btn:
                if st.button(f"📝 {convo['title'][:30]}", key=f"convo_{convo['id']}", use_container_width=True):
                    load_conversation_data(convo["id"])
                    st.rerun()
            with col_del:
                if st.button("🗑", key=f"del_{convo['id']}"):
                    db_delete_conversation(convo["id"])
                    if st.session_state.active_convo_id == convo["id"]:
                        st.session_state.active_convo_id = None
                        st.session_state.messages = []
                        st.session_state.itinerary = None
                    st.rerun()
    else:
        st.caption("No chats yet. Start a conversation!")

    st.divider()

    # ── Live Campaign Brief ──
    st.markdown("### 🧠 Live Campaign Brief")
    if st.session_state.preferences:
        badges = "".join(f'<span class="pref-badge"><b>{k.replace("_", " ").title()}</b>: {v}</span>' for k, v in st.session_state.preferences.items())
        st.markdown(badges, unsafe_allow_html=True)
    else:
        st.caption("No campaign details detected yet. Start chatting!")

    st.divider()

    # ── Version History ──
    st.markdown("### ⏪ Version History")
    undo_count = db_get_undo_count(st.session_state.active_convo_id) if st.session_state.active_convo_id else 0
    st.caption(f"{undo_count} undo step{'s' if undo_count != 1 else ''} available")
    if undo_count > 0:
        if st.button("↩️  Undo Last Replan", use_container_width=True):
            prev = db_undo_itinerary(st.session_state.active_convo_id)
            if prev:
                if isinstance(prev, str):
                    prev = json.loads(prev)
                st.session_state.itinerary = prev
            else:
                st.session_state.itinerary = None
            st.rerun()

    st.divider()

    # ── Logout ──
    if st.button("🚪 Logout", use_container_width=True):
        destroy_session()
        for key in ["authenticated", "current_user", "active_convo_id", "messages", "itinerary", "preferences", "conversations_list"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()


# ══════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════
st.markdown('<p class="hero-title">NayePankh Campaign Planner</p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Welcome team, plan campaigns, and coordinate NGO operations</p>', unsafe_allow_html=True)

# Map + Itinerary tabs
if st.session_state.itinerary:
    map_tab, plan_tab = st.tabs(["📍 Campaign Map", "📋 Campaign Playbook"])
    with map_tab:
        render_map(st.session_state.itinerary)
    with plan_tab:
        render_itinerary(st.session_state.itinerary)

# Chat messages
if not st.session_state.messages:
    welcome_msg = (
        "Hello! Welcome to the **NayePankh Campaign Planner**!\n\n"
        "I am your AI Co-pilot for NGO management. Share your raw ideas for social awareness or education drives.\n\n"
        "To get started, describe your campaign idea (e.g., 'We want to do a winter clothes drive for 500 people with a ₹2000 budget in 4 weeks')."
    )
    with st.chat_message("assistant"):
        st.markdown(welcome_msg)
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ── Agent Picker (@ menu) ──────────────────────────────────────
with st.container():
    st.markdown(
        "<p style='color:#888;font-size:0.78rem;margin-bottom:4px;'>" 
        "🤖 <b>Invoke an agent</b> — click to activate, then send your message</p>",
        unsafe_allow_html=True,
    )
    agent_cols = st.columns(len(AGENT_REGISTRY) + 1)
    for i, (key, meta) in enumerate(AGENT_REGISTRY.items()):
        is_active = st.session_state.agent_override == key
        label = f"{meta['icon']} @{key}" + (" ✓" if is_active else "")
        if agent_cols[i].button(label, key=f"agentbtn_{key}", use_container_width=True,
                                help=meta["desc"], type="primary" if is_active else "secondary"):
            st.session_state.agent_override = "" if is_active else key
            st.rerun()
    if st.session_state.agent_override:
        if agent_cols[-1].button("✕ Clear", key="clear_agent", use_container_width=True):
            st.session_state.agent_override = ""
            st.rerun()

# ── Chat input ────────────────────────────────────────────────
if user_input := st.chat_input("Describe your campaign idea (e.g., Winter clothes drive for 500 kids, ₹2000 budget)... or type @agentname"):

    # Detect @mention at the start of message (overrides button selection)
    forced_agent = st.session_state.agent_override
    stripped = user_input.strip()
    if stripped.startswith("@"):
        parts = stripped.split(None, 1)
        mention = parts[0][1:].lower()  # strip the @
        if mention in AGENT_REGISTRY:
            forced_agent = mention
            user_input = parts[1] if len(parts) > 1 else stripped  # remove @tag from message

    # Create conversation if needed
    convo_id = st.session_state.active_convo_id
    if not convo_id:
        title = user_input[:50].strip() or "New Chat"
        convo_id = db_create_conversation(username, title)
        st.session_state.active_convo_id = convo_id

    # Show which agent is responding
    agent_label = ""
    if forced_agent and forced_agent in AGENT_REGISTRY:
        meta = AGENT_REGISTRY[forced_agent]
        agent_label = f"{meta['icon']} **@{forced_agent}** · {meta['desc']}\n\n"

    # Save & show user message (show @tag if used)
    display_input = f"`@{forced_agent}` {user_input}" if forced_agent else user_input
    st.session_state.messages.append({"role": "user", "content": display_input})
    db_save_message(convo_id, "user", display_input)
    with st.chat_message("user"):
        st.markdown(display_input)

    # Run agent
    with st.chat_message("assistant"):
        spinner_label = f"🤖 {AGENT_REGISTRY[forced_agent]['label']} agent thinking…" if forced_agent and forced_agent in AGENT_REGISTRY else "🧠 Thinking…"
        with st.spinner(spinner_label):
            # Build clean history: exclude the message we just appended (last one)
            history_for_agent = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]  # all but current user msg
                if m["role"] in ("user", "assistant")
            ]
            result = run_agent(
                user_input,
                st.session_state.preferences,
                st.session_state.itinerary,
                forced_agent=forced_agent,
                chat_history=history_for_agent,
            )

        active_agent = result.get("active_agent", "")
        reply = result["chat_reply"]
        full_reply = agent_label + reply

        # Update preferences silently
        new_prefs = result.get("new_preferences", {})
        if new_prefs and isinstance(new_prefs, dict):
            st.session_state.preferences.update(new_prefs)
            save_dict = st.session_state.preferences.copy()
            import time
            save_dict["_ts"] = time.time()
            db_save_preference(username, json.dumps(save_dict))

        # Only update itinerary/map if an itinerary agent ran
        if active_agent in ITINERARY_AGENTS:
            itinerary = result.get("itinerary_result")
            if itinerary and "itinerary" in itinerary:
                db_save_itinerary(convo_id, itinerary)
                st.session_state.itinerary = itinerary

        st.markdown(full_reply)

        # ── RAG: Show retrieved context for demo/transparency ──
        rag_docs = result.get("rag_context_docs") or []
        if rag_docs:
            is_food = all("city" not in doc for doc in rag_docs)
            table_name = "local_food" if is_food else "destinations"
            with st.expander(f"🔍 **RAG: Retrieved from `{table_name}` table** ({len(rag_docs)} docs · pgvector cosine search)", expanded=False):

                # Pipeline explanation banner
                st.markdown("""
<div style='background:linear-gradient(135deg,#1a1a2e,#16213e);border-radius:10px;padding:12px 16px;margin-bottom:12px;border:1px solid #0f3460;font-size:0.82rem;color:#a0aec0;'>
<b style='color:#e2e8f0;'>&#9881; How this works:</b><br>
<span style='color:#68d391;'>&#9312; Your query</span>
&#8594; <span style='color:#63b3ed;'>HuggingFace <code>all-MiniLM-L6-v2</code></span> converts to <b>384-dim vector</b>
&#8594; <span style='color:#f6ad55;'>Supabase <code>pgvector</code></span> computes <b>cosine similarity</b> vs every stored embedding
&#8594; Top matches injected into LLM prompt
</div>
""", unsafe_allow_html=True)

                for i, doc in enumerate(rag_docs):
                    sim = doc.get("similarity", 0)
                    name = doc.get("name", "Unknown")

                    # Color-code by similarity strength
                    if sim >= 0.45:
                        bar_color = "#68d391"
                        badge = "🟢 Strong match"
                    elif sim >= 0.30:
                        bar_color = "#f6ad55"
                        badge = "🟡 Moderate match"
                    else:
                        bar_color = "#fc8181"
                        badge = "🔴 Weak match"

                    pct = int(sim * 100)

                    if "city" in doc:
                        meta_line = (
                            f"📍 `{doc.get('type','N/A')}` · "
                            f"⭐ `{doc.get('google_rating','N/A')}` · "
                            f"🎟️ Entry `₹{doc.get('entrance_fee','N/A')}` · "
                            f"{doc.get('city','')}, {doc.get('state','')}"
                        )
                        ingredients = None
                    else:
                        meta_line = (
                            f"🍽️ `{doc.get('diet','N/A')}` · "
                            f"Course `{doc.get('course','N/A')}` · "
                            f"Flavor `{doc.get('flavor_profile','N/A')}` · "
                            f"{doc.get('state','')}, {doc.get('region','')} India"
                        )
                        ingredients = doc.get("ingredients", "")

                    st.markdown(f"**{i+1}. {name}** &nbsp;&nbsp; {badge}", unsafe_allow_html=True)
                    st.markdown(meta_line)

                    # Visual progress bar for similarity
                    st.markdown(f"""
<div style='margin:4px 0 2px 0;font-size:0.78rem;color:#a0aec0;'>
  Cosine Similarity &nbsp;
  <span style='color:{bar_color};font-weight:700;font-size:0.9rem;'>{sim:.3f}</span>
  &nbsp;({pct}%)
</div>
<div style='background:#2d3748;border-radius:6px;height:10px;width:100%;'>
  <div style='background:{bar_color};width:{pct}%;height:10px;border-radius:6px;'></div>
</div>
""", unsafe_allow_html=True)

                    if ingredients:
                        st.caption(f"🧾 {ingredients}")

                    if i < len(rag_docs) - 1:
                        st.divider()


    # Clear agent override after use
    st.session_state.agent_override = ""

    # Save assistant message
    st.session_state.messages.append({"role": "assistant", "content": full_reply})
    db_save_message(convo_id, "assistant", full_reply)
    db_update_conversation(convo_id)

    if active_agent in ITINERARY_AGENTS:
        st.rerun()
