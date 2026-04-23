-- ══════════════════════════════════════════════════════════════
-- Safarnama RAG: Vector Tables & RPC Functions
-- Already applied via Supabase MCP migration on 2026-04-23
-- ══════════════════════════════════════════════════════════════

-- Ensure pgvector extension is available
CREATE EXTENSION IF NOT EXISTS vector;

-- ──────────────────────────────────────────────────────────────
-- TABLE: destinations
-- ──────────────────────────────────────────────────────────────
CREATE TABLE destinations (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT,
    state TEXT,
    zone TEXT,
    type TEXT,
    significance TEXT,
    google_rating REAL,
    entrance_fee TEXT,
    best_time TEXT,
    time_needed TEXT,
    weekly_off TEXT,
    dslr_allowed TEXT,
    content TEXT NOT NULL,
    embedding VECTOR(384)
);

-- ──────────────────────────────────────────────────────────────
-- TABLE: local_food
-- ──────────────────────────────────────────────────────────────
CREATE TABLE local_food (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    diet TEXT,
    flavor_profile TEXT,
    course TEXT,
    state TEXT,
    region TEXT,
    ingredients TEXT,
    content TEXT NOT NULL,
    embedding VECTOR(384)
);

-- ──────────────────────────────────────────────────────────────
-- RPC: match_destinations
-- ──────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION match_destinations(
    query_embedding VECTOR(384),
    match_threshold FLOAT DEFAULT 0.5,
    match_count INT DEFAULT 5
)
RETURNS TABLE (
    id BIGINT,
    name TEXT,
    city TEXT,
    state TEXT,
    zone TEXT,
    type TEXT,
    significance TEXT,
    google_rating REAL,
    entrance_fee TEXT,
    best_time TEXT,
    content TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        d.id, d.name, d.city, d.state, d.zone, d.type,
        d.significance, d.google_rating, d.entrance_fee, d.best_time,
        d.content,
        1 - (d.embedding <=> query_embedding)::FLOAT AS similarity
    FROM destinations d
    WHERE 1 - (d.embedding <=> query_embedding) > match_threshold
    ORDER BY d.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- ──────────────────────────────────────────────────────────────
-- RPC: match_local_food
-- ──────────────────────────────────────────────────────────────
CREATE OR REPLACE FUNCTION match_local_food(
    query_embedding VECTOR(384),
    match_threshold FLOAT DEFAULT 0.5,
    match_count INT DEFAULT 5
)
RETURNS TABLE (
    id BIGINT,
    name TEXT,
    diet TEXT,
    flavor_profile TEXT,
    course TEXT,
    state TEXT,
    region TEXT,
    ingredients TEXT,
    content TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        f.id, f.name, f.diet, f.flavor_profile, f.course,
        f.state, f.region, f.ingredients, f.content,
        1 - (f.embedding <=> query_embedding)::FLOAT AS similarity
    FROM local_food f
    WHERE 1 - (f.embedding <=> query_embedding) > match_threshold
    ORDER BY f.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- ──────────────────────────────────────────────────────────────
-- Indexes for fast vector search
-- ──────────────────────────────────────────────────────────────
CREATE INDEX ON destinations USING ivfflat (embedding vector_cosine_ops) WITH (lists = 20);
CREATE INDEX ON local_food USING ivfflat (embedding vector_cosine_ops) WITH (lists = 20);

-- Disable RLS (matching project convention)
ALTER TABLE destinations DISABLE ROW LEVEL SECURITY;
ALTER TABLE local_food DISABLE ROW LEVEL SECURITY;
