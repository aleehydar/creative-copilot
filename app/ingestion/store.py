"""Persistence helpers for uploads and chunks."""
from __future__ import annotations

import sqlite3

import numpy as np

from .chunker import Chunk


def delete_chunks(conn: sqlite3.Connection, upload_id: str) -> None:
    ids = [r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE upload_id = ?", (upload_id,))]
    conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
    conn.execute("DELETE FROM chunks WHERE upload_id = ?", (upload_id,))
    conn.commit()


def save_chunks(conn: sqlite3.Connection, upload_id: str, user_id: str, chunks: list[Chunk],
                embeddings: np.ndarray | None) -> None:
    for i, ch in enumerate(chunks):
        emb = embeddings[i].astype(np.float32).tobytes() if embeddings is not None else None
        cur = conn.execute(
            "INSERT INTO chunks (upload_id, user_id, ordinal, text, page, line_start, line_end, section, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (upload_id, user_id, i, ch.text, ch.page, ch.line_start, ch.line_end, ch.section, emb))
        conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cur.lastrowid, ch.text))
    conn.commit()


def update_upload(conn: sqlite3.Connection, upload_id: str, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE uploads SET {cols}, updated_at = datetime('now') WHERE upload_id = ?",
                 [*fields.values(), upload_id])
    conn.commit()
