"""SQLite access + schema. One small file DB keeps `docker compose up` zero-ops."""
from __future__ import annotations

import sqlite3

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS ads (
    ad_id        TEXT PRIMARY KEY,
    ad_name      TEXT NOT NULL,
    campaign     TEXT NOT NULL,
    format       TEXT NOT NULL CHECK (format IN ('video', 'image')),
    duration_s   INTEGER,                       -- videos only
    hook         TEXT NOT NULL,                 -- first line spoken or shown
    cta          TEXT NOT NULL,
    launched_on  TEXT NOT NULL,                 -- ISO date YYYY-MM-DD
    spend        INTEGER NOT NULL CHECK (spend >= 0),        -- PKR
    impressions  INTEGER NOT NULL CHECK (impressions >= 0),
    clicks       INTEGER NOT NULL CHECK (clicks >= 0 AND clicks <= impressions),
    purchases    INTEGER NOT NULL CHECK (purchases >= 0 AND purchases <= clicks),
    revenue      INTEGER NOT NULL CHECK (revenue >= 0),      -- PKR
    CHECK ((format = 'video' AND duration_s IS NOT NULL)
        OR (format = 'image' AND duration_s IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_ads_launched ON ads (launched_on);

CREATE TABLE IF NOT EXISTS uploads (
    upload_id    TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL DEFAULT 'demo',
    filename     TEXT NOT NULL,
    stored_path  TEXT NOT NULL,
    content_type TEXT NOT NULL CHECK (content_type IN ('pdf', 'text')),
    size_bytes   INTEGER NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    stage        TEXT,                 -- extracting | chunking | embedding | indexing | done
    n_pages      INTEGER,
    n_chunks     INTEGER,
    error        TEXT,
    warning      TEXT,                 -- e.g. embeddings unavailable -> keyword search only
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_uploads_user ON uploads (user_id, created_at);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id   TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    ordinal     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    page        INTEGER,               -- PDFs
    line_start  INTEGER,               -- text files (and line within page for PDFs)
    line_end    INTEGER,
    section     TEXT,
    embedding   BLOB                   -- float32, L2-normalised; NULL if embeddings were unavailable
);
CREATE INDEX IF NOT EXISTS idx_chunks_upload ON chunks (upload_id);
CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks (user_id);
-- keyword index; rowid = chunks.chunk_id. Porter stemming so "discounts" matches "discount".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize = 'porter unicode61');

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL DEFAULT 'demo',
    title           TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def connect(db_path: str | None = None, *, readonly: bool = False) -> sqlite3.Connection:
    path = db_path or get_settings().app_db_path
    if readonly:
        # The agent's SQL tool only ever gets a read-only handle: defence in depth.
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
