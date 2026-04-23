"""
Safarnama – RAG Data Ingestion Script
Loads CSV datasets, generates embeddings with all-MiniLM-L6-v2,
and uploads them to Supabase vector tables.
"""

import os
import sys
import math
import pandas as pd
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client

# ── Try loading secrets from Streamlit's secrets.toml ──
SUPABASE_URL = None
SUPABASE_KEY = None

secrets_path = os.path.join(os.path.dirname(__file__), ".streamlit", "secrets.toml")
if os.path.exists(secrets_path):
    with open(secrets_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("SUPABASE_URL"):
                SUPABASE_URL = line.split("=", 1)[1].strip().strip('"').strip("'")
            elif line.startswith("SUPABASE_KEY"):
                SUPABASE_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")

if not SUPABASE_URL or not SUPABASE_KEY:
    print("❌ Could not load SUPABASE_URL/SUPABASE_KEY from .streamlit/secrets.toml")
    sys.exit(1)

# ── Initialize ──
print("🔌 Connecting to Supabase...")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

print("🤖 Loading all-MiniLM-L6-v2 model (this may download ~90MB on first run)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Model loaded.\n")

BATCH_SIZE = 50


def clean_val(val, default="not specified"):
    """Clean a CSV value: treat NaN, -1, empty strings as default."""
    if pd.isna(val):
        return default
    val_str = str(val).strip()
    if val_str in ("-1", "", "-1.0"):
        return default
    return val_str


# ══════════════════════════════════════════════════════════════
# DESTINATIONS
# ══════════════════════════════════════════════════════════════
def ingest_destinations():
    csv_path = os.path.join(os.path.dirname(__file__), "Top Indian Places to Visit.csv")
    print(f"📂 Reading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"   Found {len(df)} rows.\n")

    rows_to_insert = []

    for _, row in df.iterrows():
        name = clean_val(row.get("Name", ""))
        city = clean_val(row.get("City", ""))
        state = clean_val(row.get("State", ""))
        zone = clean_val(row.get("Zone", ""))
        place_type = clean_val(row.get("Type", ""))
        significance = clean_val(row.get("Significance", ""))
        rating = clean_val(row.get("Google review rating", ""))
        entrance = clean_val(row.get("Entrance Fee in INR", ""))
        best_time = clean_val(row.get("Best Time to visit", ""))
        time_needed = clean_val(row.get("time needed to visit in hrs", ""))
        weekly_off = clean_val(row.get("Weekly Off", ""))
        dslr = clean_val(row.get("DSLR Allowed", ""))

        # Build rich text chunk for embedding
        content = (
            f"{name} is a {place_type} in {city}, {state} ({zone} zone). "
            f"Significance: {significance}. Google rating: {rating}. "
            f"Entrance fee: ₹{entrance}. Best time to visit: {best_time}. "
            f"Time needed: {time_needed} hrs. Weekly off: {weekly_off}. "
            f"DSLR allowed: {dslr}."
        )

        rows_to_insert.append({
            "name": name,
            "city": city,
            "state": state,
            "zone": zone,
            "type": place_type,
            "significance": significance,
            "google_rating": float(rating) if rating != "not specified" else None,
            "entrance_fee": entrance,
            "best_time": best_time,
            "time_needed": time_needed,
            "weekly_off": weekly_off,
            "dslr_allowed": dslr,
            "content": content,
        })

    # Generate embeddings in bulk
    print("🧠 Generating destination embeddings...")
    contents = [r["content"] for r in rows_to_insert]
    embeddings = model.encode(contents, show_progress_bar=True, batch_size=64)

    for i, emb in enumerate(embeddings):
        rows_to_insert[i]["embedding"] = emb.tolist()

    # Upload in batches
    total_batches = math.ceil(len(rows_to_insert) / BATCH_SIZE)
    print(f"\n📤 Uploading {len(rows_to_insert)} destinations in {total_batches} batches...")

    for batch_num in range(total_batches):
        start = batch_num * BATCH_SIZE
        end = start + BATCH_SIZE
        batch = rows_to_insert[start:end]
        supabase.table("destinations").insert(batch).execute()
        print(f"   ✅ Batch {batch_num + 1}/{total_batches} uploaded ({len(batch)} rows)")

    print(f"🎉 Destinations ingestion complete: {len(rows_to_insert)} rows.\n")


# ══════════════════════════════════════════════════════════════
# LOCAL FOOD
# ══════════════════════════════════════════════════════════════
def ingest_local_food():
    csv_path = os.path.join(os.path.dirname(__file__), "Ifood_new.csv")
    print(f"📂 Reading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"   Found {len(df)} rows.\n")

    rows_to_insert = []

    for _, row in df.iterrows():
        name = clean_val(row.get("name", ""))
        diet = clean_val(row.get("diet", ""))
        flavor = clean_val(row.get("flavor_profile", ""))
        course = clean_val(row.get("course", ""))
        state = clean_val(row.get("state", ""))
        region = clean_val(row.get("region", ""))
        ingredients = clean_val(row.get("ingredients", ""))
        prep_time = clean_val(row.get("prep_time", ""))
        cook_time = clean_val(row.get("cook_time", ""))

        # Build rich text chunk for embedding
        content = (
            f"{name}: A {diet}, {flavor} {course} from {state} ({region} India). "
            f"Ingredients: {ingredients}. "
            f"Prep time: {prep_time} min, Cook time: {cook_time} min."
        )

        rows_to_insert.append({
            "name": name,
            "diet": diet,
            "flavor_profile": flavor,
            "course": course,
            "state": state,
            "region": region,
            "ingredients": ingredients,
            "content": content,
        })

    # Generate embeddings in bulk
    print("🧠 Generating food embeddings...")
    contents = [r["content"] for r in rows_to_insert]
    embeddings = model.encode(contents, show_progress_bar=True, batch_size=64)

    for i, emb in enumerate(embeddings):
        rows_to_insert[i]["embedding"] = emb.tolist()

    # Upload in batches
    total_batches = math.ceil(len(rows_to_insert) / BATCH_SIZE)
    print(f"\n📤 Uploading {len(rows_to_insert)} food items in {total_batches} batches...")

    for batch_num in range(total_batches):
        start = batch_num * BATCH_SIZE
        end = start + BATCH_SIZE
        batch = rows_to_insert[start:end]
        supabase.table("local_food").insert(batch).execute()
        print(f"   ✅ Batch {batch_num + 1}/{total_batches} uploaded ({len(batch)} rows)")

    print(f"🎉 Local food ingestion complete: {len(rows_to_insert)} rows.\n")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Safarnama – RAG Data Ingestion")
    print("=" * 60 + "\n")

    ingest_destinations()
    ingest_local_food()

    print("=" * 60)
    print("  ✅ All data ingested successfully!")
    print("=" * 60)
