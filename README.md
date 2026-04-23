# 🧳 Safarnama — AI-Powered Travel Planner (RAG-Enhanced)

> *Safarnama* (सफ़रनामा) — Urdu/Hindi for "travel journal" or "travelogue".  
> Plan stunning trips through conversation, powered by a multi-agent AI system with **Retrieval-Augmented Generation (RAG)**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-green)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Llama%203.3%2070B%20via%20Groq-orange)](https://groq.com/)
[![Supabase](https://img.shields.io/badge/Database-Supabase-3ECF8E?logo=supabase)](https://supabase.com/)
[![pgvector](https://img.shields.io/badge/Vector%20DB-pgvector-4169E1?logo=postgresql)](https://github.com/pgvector/pgvector)
[![HuggingFace](https://img.shields.io/badge/Embeddings-HuggingFace-FFD21E?logo=huggingface)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [Architecture](#-architecture)
- [Features](#-features)
- [RAG System](#-rag-system)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Environment Setup](#environment-setup)
  - [Database Setup](#database-setup)
  - [Vector Database & Data Ingestion](#vector-database--data-ingestion)
  - [Running the App](#running-the-app)
- [Configuration](#-configuration)
- [Agent System Deep Dive](#-agent-system-deep-dive)
- [Database Schema](#-database-schema)
- [Deployment](#-deployment)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌍 Overview

**Safarnama** is a full-stack, conversational AI travel planner built with **Streamlit** and a **LangGraph multi-agent system**, enhanced with **Retrieval-Augmented Generation (RAG)**. It allows users to plan complete trips simply by chatting — the app understands their intent, routes the request to the correct specialist AI agent, retrieves relevant real-world data from a **pgvector** database, and generates a grounded, structured itinerary visualised on an interactive map.

Designed specifically for **Indian travellers**, it uses Indian Rupees (₹), recommends IRCTC trains, local dhabas, auto-rickshaws, and culturally relevant destinations throughout all responses. The RAG pipeline ensures responses are grounded in **real destination data** (325 places) and **regional food data** (255 dishes).

---

## 🎯 Live Demo

> Deploy to Streamlit Community Cloud following the [Deployment](#-deployment) section.  
> Runs entirely on the free tier of Groq + Supabase.

---

## 🏗️ Architecture

```
User (Browser)
     │
     ▼
┌─────────────────────────────────────────────────┐
│              Streamlit Frontend (app.py)         │
│  Auth │ Chat UI │ Itinerary Viewer │ Folium Map  │
│  RAG Context Viewer (Retrieved from Vector DB)  │
└────────────────────┬────────────────────────────┘
                     │ run_agent()
                     ▼
┌─────────────────────────────────────────────────┐
│         LangGraph Multi-Agent System (agent.py) │
│                                                 │
│  ┌──────────┐    ┌──────────────────────────┐   │
│  │Supervisor│───▶│  Preference Extractor    │   │
│  └──────────┘    └──────────┬───────────────┘   │
│       │                     │                   │
│       ▼                     ▼                   │
│  ┌─────────────────────────────────────────┐    │
│  │         Specialist Agents               │    │
│  │  🗺️ Planner │ ✏️ Modify │ 💰 Budget     │    │
│  │  🍜 Foodie  │ 🏨 Hotels │ 💡 Tips       │    │
│  └──────┬──────────────┬──────────────────┘    │
│         │              │                       │
│         ▼              ▼                       │
│  ┌─────────────────────────────────────────┐   │
│  │     RAG Retrieval Pipeline              │   │
│  │  HF Inference API → query embedding     │   │
│  │  Supabase RPC → cosine similarity search│   │
│  │  Context injection → LLM system prompt  │   │
│  └─────────────────────────────────────────┘   │
└────────────────────┬────────────────────────────┘
                     │
        ┌────────────┼────────────────┐
        │            │                │
        ▼            ▼                ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ Groq Cloud   │ │ Supabase PG  │ │ HuggingFace  │
│ Llama-3.3-70b│ │ pgvector     │ │ Inference API│
└──────────────┘ │ destinations │ │ all-MiniLM   │
                 │ local_food   │ │ -L6-v2       │
                 │ users, etc.  │ └──────────────┘
                 └──────────────┘
```

---

## ✨ Features

### 🔐 Authentication & Sessions
- **Sign Up / Log In** with username + password (SHA-256 + salt hashing — no plain-text passwords stored).
- **Persistent sessions** via UUID tokens stored in Supabase. Users stay logged in across browser refreshes via URL query params.
- **Secure logout** that invalidates the session token from the database.

### 🤖 Multi-Agent AI System (LangGraph)
| Agent | Trigger | Capability |
|---|---|---|
| 🗺️ **Planner** | `@planner` or "plan a trip to…" | **RAG-enhanced** — retrieves real destination data (ratings, fees, best times) then generates a full multi-day JSON itinerary with accurate GPS coordinates and cost estimates in ₹ |
| ✏️ **Modify** | `@modify` or "change the itinerary…" | Surgically edits the existing itinerary while preserving unchanged days |
| 💰 **Budget** | `@budget` or "how much will it cost?" | Detailed cost breakdown: flights, trains, hotels, food, transport — all in ₹ |
| 🍜 **Foodie** | `@foodie` or "what should I eat in…" | **RAG-enhanced** — retrieves real Indian food data (ingredients, regions, diet type) for authentic cuisine recommendations |
| 🏨 **Hotels** | `@hotels` or "where should I stay?" | Tiered hotel picks (Luxury / Mid-range / Budget) with Indian-specific options (OYO, dharamshalas, govt bungalows) |
| 💡 **Tips** | `@tips` or "what should I know about…" | Visa, safety, weather, local customs, UPI payments, useful Indian apps |
| 💬 **Chat** | Anything else | Friendly general travel conversation with Indian context |

**Supervisor** auto-routes every message to the correct agent using zero-shot LLM classification — no manual routing needed.

### 🧠 Learned User Profile
- A **background preference extraction** LLM call silently reads every user message and extracts travel preferences (budget level, dietary preferences, activity types, pace, etc.).
- Preferences are saved to Supabase and displayed as colourful **badges** in the sidebar.
- Future itinerary generations automatically incorporate the learned profile.

### 🗺️ Interactive Map Visualisation
- Every generated itinerary is plotted on a **Folium/OpenStreetMap** interactive map.
- Each stop is numbered and colour-coded by day.
- **Dashed polylines with directional arrows** connect stops within each day showing the route.
- Accurate GPS coordinates come directly from the LLM; fallback geocoding via **Nominatim** (geopy) for any unprovided locations.
- Map is cached for 1 hour (`@st.cache_data`) to avoid redundant geocoding calls.

### 📋 Structured Itinerary View
- Click the **Itinerary** tab to see a day-by-day breakdown with expandable accordions.
- Each activity shows: 🕐 time, 📍 location name, description, and 💰 cost estimate in ₹.
- Day 1 is auto-expanded; all other days are collapsed.

### 💬 Persistent Chat History
- All conversations are saved to Supabase and listed in the sidebar.
- Click any past conversation to reload its full message history, last itinerary, and map.
- Delete individual conversations with the 🗑 button.
- Start a fresh chat anytime with **➕ New Chat**.

### ⏪ Itinerary Version History (Undo)
- Every itinerary modification creates a new version in the database; the old one is preserved.
- The **↩️ Undo Last Replan** button reverts to the previous itinerary state — unlimited undos.
- The sidebar shows how many undo steps are available.

### 🎯 Agent Picker (@-mention system)
- A row of **agent pill buttons** above the chat input lets users one-click activate any specialist agent.
- Users can also type `@planner`, `@budget`, etc. directly in the chat box to invoke an agent without clicking.
- The active agent is highlighted with a ✓ indicator; sending the message auto-clears the override.

### 🔍 RAG Context Viewer
- After every RAG-enhanced response (planner/foodie), a collapsible **"🔍 Retrieved from Vector Database"** panel shows exactly which documents were retrieved.
- Each document displays: name, metadata, and **cosine similarity score** — making the pipeline fully transparent.

---

## 🧠 RAG System

Safarnama uses **Retrieval-Augmented Generation** to ground LLM responses in real-world data:

```
User Query
    │
    ▼
┌──────────────────────────┐
│ HuggingFace Inference API│  ← Generates 384-dim embedding
│ all-MiniLM-L6-v2         │     from user's natural language query
└────────────┬─────────────┘
             │ query vector
             ▼
┌──────────────────────────┐
│ Supabase pgvector        │  ← Cosine similarity search
│ match_destinations() RPC │     returns top-K nearest documents
│ match_local_food() RPC   │
└────────────┬─────────────┘
             │ retrieved docs
             ▼
┌──────────────────────────┐
│ LLM System Prompt        │  ← Retrieved data injected as
│ + KNOWLEDGE BASE context │     "KNOWLEDGE BASE" block
│ Llama 3.3 70B (Groq)     │
└────────────┬─────────────┘
             │
             ▼
        Grounded Response
```

### Datasets

| Dataset | Table | Rows | Source |
|---|---|---|---|
| `Top Indian Places to Visit.csv` | `destinations` | **325** | Indian tourist destinations with ratings, fees, types, zones |
| `Ifood_new.csv` | `local_food` | **255** | Indian dishes with ingredients, diet type, region, flavor profile |

### Embedding Model

- **Model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Dimension:** 384
- **Ingestion:** Local via `sentence-transformers` (one-time)
- **Runtime:** HuggingFace Inference API (lightweight, no local model needed)

### Vector Search

- **Extension:** pgvector (Supabase)
- **Index:** IVFFlat with `vector_cosine_ops`
- **RPC Functions:** `match_destinations()` and `match_local_food()` — configurable threshold and result count

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | [Streamlit](https://streamlit.io/) |
| **LLM** | [Llama 3.3 70B Versatile](https://groq.com/) via Groq Cloud |
| **Agent Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) + [LangChain-Groq](https://github.com/langchain-ai/langchain) |
| **Database** | [Supabase](https://supabase.com/) (PostgreSQL) |
| **Vector DB** | [pgvector](https://github.com/pgvector/pgvector) on Supabase — cosine similarity search |
| **Embeddings** | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (384-dim) via HuggingFace Inference API |
| **Maps** | [Folium](https://python-visualization.github.io/folium/) + [OpenStreetMap](https://www.openstreetmap.org/) |
| **Geocoding** | [Geopy / Nominatim](https://geopy.readthedocs.io/) |
| **Styling** | Custom CSS with Inter font, gradient UI, glassmorphism sidebar |
| **Auth** | Custom SHA-256 + salt hashing; session tokens in Supabase |

---

## 📁 Project Structure

```
Safarnama/
├── app.py                  # Main Streamlit application
│   ├── Auth pages          # Login / Sign-up UI
│   ├── Sidebar             # Chat history, preferences, undo, logout
│   ├── Main UI             # Hero section, map/itinerary tabs, chat interface
│   ├── Agent picker        # @mention buttons + chat input
│   ├── RAG Context Viewer  # "Retrieved from Vector Database" expander
│   └── DB helpers          # All Supabase CRUD functions
│
├── agent.py                # LangGraph multi-agent system (RAG-enhanced)
│   ├── AgentState          # TypedDict shared state (includes rag_context_docs)
│   ├── AGENT_REGISTRY      # Agent metadata (icon, label, desc)
│   ├── _get_query_embedding    # HF Inference API → 384-dim vector
│   ├── _retrieve_destinations  # Supabase RPC cosine search
│   ├── _retrieve_local_food    # Supabase RPC cosine search
│   ├── supervisor_node     # Routes messages to the right agent
│   ├── preference_extractor_node  # Silent background preference mining
│   ├── planner_node        # Creates itineraries (RAG-enhanced)
│   ├── modifier_node       # Edits existing itineraries
│   ├── budget_node         # Cost breakdowns in ₹
│   ├── foodie_node         # Food recommendations (RAG-enhanced)
│   ├── hotels_node         # Accommodation picks
│   ├── tips_node           # Visa, safety, customs, weather
│   ├── chat_node           # General travel conversation
│   └── travel_agent        # Compiled LangGraph StateGraph
│
├── ingest_data.py          # One-time RAG data ingestion script
├── vector_tables.sql       # pgvector tables & RPC functions
├── phase2_tables.sql       # Core DB tables (users, sessions, etc.)
├── requirements.txt        # Python dependencies
│
├── Top Indian Places to Visit.csv  # Destination dataset (325 rows)
├── Ifood_new.csv                   # Food dataset (255 rows)
│
└── .streamlit/
    └── secrets.toml        # API keys and credentials (never commit!)
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- A **[Groq Cloud](https://console.groq.com/)** account (free tier available) — for the LLM API key
- A **[Supabase](https://supabase.com/)** project (free tier available) — for the database

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Safarnama.git
cd Safarnama

# 2. Create and activate a virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Environment Setup

Create the secrets file for Streamlit:

```bash
mkdir -p .streamlit
```

Create `.streamlit/secrets.toml` with the following content:

```toml
GROQ_API_KEY    = "gsk_your_groq_api_key_here"
SUPABASE_URL    = "https://your-project-ref.supabase.co"
SUPABASE_KEY    = "your_supabase_anon_key_here"
HF_API_TOKEN    = "hf_your_huggingface_token_here"
```

> ⚠️ **Never commit `secrets.toml` to version control.** It is already covered by `.gitignore` if configured correctly. Add it manually if needed: `echo ".streamlit/secrets.toml" >> .gitignore`

| Key | Where to find it |
|---|---|
| `GROQ_API_KEY` | [Groq Console](https://console.groq.com/) → API Keys |
| `SUPABASE_URL` | Supabase Dashboard → Project Settings → API → Project URL |
| `SUPABASE_KEY` | Supabase Dashboard → Project Settings → API → `anon` public key |
| `HF_API_TOKEN` | [HuggingFace](https://huggingface.co/settings/tokens) → Access Tokens → Fine-grained with "Inference API" permission |

### Database Setup

Run the SQL migration in your Supabase project's **SQL Editor**:

1. Open your [Supabase Dashboard](https://supabase.com/dashboard).
2. Go to **SQL Editor** → **New Query**.
3. First, create the `users` and `sessions` tables:

```sql
-- Users table (run this first)
CREATE TABLE users (
    id        BIGSERIAL PRIMARY KEY,
    username  TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    salt      TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Sessions table
CREATE TABLE sessions (
    id            BIGSERIAL PRIMARY KEY,
    session_token TEXT UNIQUE NOT NULL,
    username      TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    expires_at    TIMESTAMPTZ DEFAULT (NOW() + INTERVAL '30 days')
);

ALTER TABLE users    DISABLE ROW LEVEL SECURITY;
ALTER TABLE sessions DISABLE ROW LEVEL SECURITY;
```

4. Then run the contents of **`phase2_tables.sql`** (conversations, messages, itineraries, preferences tables).

### Vector Database & Data Ingestion

1. Enable the **pgvector** extension in your Supabase project (Dashboard → Database → Extensions → search "vector" → Enable).

2. Run the contents of **`vector_tables.sql`** in the SQL Editor. This creates:
   - `destinations` table with `embedding VECTOR(384)`
   - `local_food` table with `embedding VECTOR(384)`
   - `match_destinations()` and `match_local_food()` RPC functions
   - IVFFlat indexes for fast cosine similarity search

3. Run the data ingestion script (one-time):

```bash
# This downloads the all-MiniLM-L6-v2 model (~90MB) on first run
python ingest_data.py
```

This will:
- Read `Top Indian Places to Visit.csv` (325 destinations) and `Ifood_new.csv` (255 food items)
- Generate 384-dimensional embeddings for each row using `sentence-transformers`
- Upload all data + embeddings to Supabase in batches

> 💡 The ingestion script is a **one-time operation**. Re-run only if you update the CSV datasets.

### Running the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## ⚙️ Configuration

All configuration is done via `.streamlit/secrets.toml`. No `.env` file is required — Streamlit's secrets management handles everything.

| Secret Key | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | Groq API key for LLM inference |
| `SUPABASE_URL` | ✅ Yes | Supabase project REST API URL |
| `SUPABASE_KEY` | ✅ Yes | Supabase anon/public key |
| `HF_API_TOKEN` | ✅ Yes | HuggingFace token with Inference API permissions (for RAG embeddings) |
| `GOOGLE_MAPS_API_KEY` | ⚠️ Optional | Placeholder for future Google Maps integration |

**LLM Model:** The app uses `llama-3.3-70b-versatile` via Groq. To switch models, change the `model` parameter in `agent.py → _get_llm()`.

---

## 🔬 Agent System Deep Dive

The agent system is built with **LangGraph's `StateGraph`**. Every user message flows through the following pipeline:

```
User Message
     │
     ▼
[Supervisor] ──── Classifies intent ──── forced_agent (@mention) bypasses this
     │
     ├─── planner / modify ──▶ [Preference Extractor] ──▶ [Planner / Modifier]
     │
     ├─── budget   ──▶ [Budget Agent]
     ├─── foodie   ──▶ [Foodie Agent]
     ├─── hotels   ──▶ [Hotels Agent]
     ├─── tips     ──▶ [Tips Agent]
     └─── chat     ──▶ [Chat Agent]
                              │
                              ▼
                            END
```

**Key Design Decisions:**
- **`forced_agent`**: If the user uses `@agentname` (via button or text), the Supervisor is bypassed entirely, ensuring deterministic routing.
- **Preference extraction** only runs for `planner` and `modify` agents (the ones that write itineraries) to save LLM calls.
- **`ITINERARY_AGENTS = {"planner", "modify"}`**: Only these agents can overwrite the map and itinerary state. Other agents (budget, tips, etc.) only produce chat replies even if the user mentions itinerary context.
- Each agent has a tuned `temperature`: `0.0` for deterministic routing, `0.3-0.5` for structured output, `0.6` for creative responses.

---

## 🗄️ Database Schema

```
── Core Tables ──

users
├── id (PK)
├── username (UNIQUE)
├── password_hash
└── salt

sessions
├── id (PK)
├── session_token (UNIQUE)
├── username (FK → users)
└── expires_at

conversations
├── id (PK)
├── username (FK → users)
├── title
└── updated_at

chat_messages
├── id (PK)
├── conversation_id (FK → conversations)
├── role  ("user" | "assistant")
└── content

itineraries
├── id (PK)
├── conversation_id (FK → conversations)
├── itinerary_data (JSONB)
├── is_current (BOOLEAN)   ← Only one TRUE per conversation = current version
└── created_at

preferences
├── id (PK)
├── username (FK → users)
├── preference (TEXT)
└── UNIQUE(username, preference)  ← No duplicate preferences per user

── Vector Tables (RAG) ──

destinations                    ← 325 Indian tourist destinations
├── id (PK)
├── name, city, state, zone
├── type, significance
├── google_rating (REAL)
├── entrance_fee, best_time
├── content (TEXT)              ← Rich text chunk for embedding
└── embedding VECTOR(384)       ← all-MiniLM-L6-v2 embedding

local_food                      ← 255 Indian dishes
├── id (PK)
├── name, diet, flavor_profile
├── course, state, region
├── ingredients (TEXT)
├── content (TEXT)              ← Rich text chunk for embedding
└── embedding VECTOR(384)       ← all-MiniLM-L6-v2 embedding

── RPC Functions ──

match_destinations(query_embedding, match_threshold, match_count)
  → Returns closest destinations by cosine similarity

match_local_food(query_embedding, match_threshold, match_count)
  → Returns closest food items by cosine similarity
```

---

## ☁️ Deployment

### Streamlit Community Cloud (Recommended — Free)

1. Push your code to a **public or private GitHub repository**.
2. Make sure `.streamlit/secrets.toml` is **NOT committed** (add it to `.gitignore`).
3. Go to [share.streamlit.io](https://share.streamlit.io/) and click **"New app"**.
4. Select your repository, branch (`main`), and set the main file to `app.py`.
5. Under **"Advanced settings"**, add all your secrets from `secrets.toml`.
6. Click **Deploy**.

> The app runs on Streamlit's servers with a public URL at `https://<your-app>.streamlit.app`.

### Local / Self-hosted

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository.
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Make your changes and commit: `git commit -m "feat: add your feature"`
4. Push to your fork: `git push origin feature/your-feature-name`
5. Open a Pull Request against the `main` branch.

**Ideas for contribution:**
- Add a `@packing` agent for packing list generation.
- Add a `@weather` agent integrating a real weather API.
- Export itinerary as PDF.
- Add image search for destinations.
- Add multi-language support.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

Built with ❤️ as a GenAI Micro-Project.

> *"Not all those who wander are lost."* — J.R.R. Tolkien
