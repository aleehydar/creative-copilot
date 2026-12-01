"""Hybrid retrieval over uploaded chunks: keyword (SQLite FTS5/BM25) + semantic (cosine), fused by RRF.

Why hybrid: rules in a brand guide are often matched by exact words ("exclamation", "CTA"), while questions
are phrased loosely ("how should hooks sound?"). Either alone misses cases; fusing ranks is robust and
needs no score calibration between the two.

Relevance gate (needed for "what does the guide say about discounts?" -> "nothing"): a passage is returned
only if it has a keyword hit on a *distinctive* query term, or its cosine similarity clears
MIN_SEMANTIC_SCORE. Otherwise the tool says nothing relevant was found instead of returning the
"nearest" unrelated chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .config import get_settings
from .db import connect

STOPWORDS = set("""a an and are as at be by can do does for from has have how i in is it its of on or our
that the their there these this to was we what when where which who why will with you your about say says said
guide document documents file files uploaded upload brand rules rule main please tell me""".split())
RRF_K = 60
MAX_CONTEXT_CHARS = 9000


@dataclass
class Passage:
    chunk_id: int
    upload_id: str
    filename: str
    text: str
    page: int | None
    line_start: int | None
    line_end: int | None
    section: str | None
    score: float = 0.0
    cosine: float | None = None
    keyword_hit: bool = False
    matched_terms: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        if self.page is not None:
            c = f"{self.filename}, p.{self.page}"
            return f"{c} ({self.section})" if self.section else c
        c = f"{self.filename}, lines {self.line_start}-{self.line_end}"
        return f"{c} (section: {self.section})" if self.section else c


def citation_for(filename, page, line_start, line_end, section) -> str:
    return Passage(0, "", filename, "", page, line_start, line_end, section).citation


def _terms(query: str) -> list[str]:
    toks = re.findall(r"[a-z0-9']+", query.lower())
    seen: list[str] = []
    for t in toks:
        t = t.strip("'")
        if len(t) >= 3 and t not in STOPWORDS and t not in seen:
            seen.append(t)
    return seen[:12]


def _row_to_passage(r) -> Passage:
    return Passage(r["chunk_id"], r["upload_id"], r["filename"], r["text"], r["page"],
                   r["line_start"], r["line_end"], r["section"])


def search(query: str, user_id: str, embedder, *, top_k: int = 6, filename: str | None = None,
           min_semantic: float | None = None, db_path: str | None = None) -> dict:
    """Returns {"passages": [Passage...], "notes": [str...], "searched_chunks": int}."""
    min_semantic = get_settings().min_semantic_score if min_semantic is None else min_semantic
    conn = connect(db_path, readonly=True)
    notes: list[str] = []
    try:
        scope = "c.user_id = ? AND u.status = 'ready'"
        scope_args: list = [user_id]
        if filename:
            scope += " AND lower(u.filename) = ?"
            scope_args.append(filename.lower())
        base = ("SELECT c.chunk_id, c.upload_id, u.filename, c.text, c.page, c.line_start, c.line_end, "
                "c.section FROM chunks c JOIN uploads u ON u.upload_id = c.upload_id WHERE " + scope)
        rows = {r["chunk_id"]: r for r in conn.execute(base, scope_args)}
        total = len(rows)
        if not total:
            return {"passages": [], "notes": ["No processed documents available."], "searched_chunks": 0}

        # ---- keyword leg -------------------------------------------------------------------------
        terms = _terms(query)
        if total >= 6:  # drop terms that appear in most chunks: they carry no signal
            distinctive = []
            for t in terms:
                df = conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (f'"{t}"',)).fetchone()[0]
                if df <= 0.5 * total:
                    distinctive.append(t)
            terms = distinctive
        kw_rank: dict[int, int] = {}
        matched: dict[int, list[str]] = {}
        if terms:
            fts_q = " OR ".join(f'"{t}"' for t in terms)
            hits = conn.execute(
                "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT 40",
                (fts_q,)).fetchall()
            hits = [h for h in hits if h["rowid"] in rows]
            kw_rank = {h["rowid"]: i for i, h in enumerate(hits)}
            for cid in kw_rank:
                low = rows[cid]["text"].lower()
                matched[cid] = [t for t in terms if t[:max(4, len(t) - 2)] in low]

        # ---- semantic leg ------------------------------------------------------------------------
        cos: dict[int, float] = {}
        sem_rank: dict[int, int] = {}
        if embedder is not None:
            try:
                qv = embedder.embed_query(query)
                emb_rows = conn.execute(
                    "SELECT c.chunk_id, c.embedding FROM chunks c JOIN uploads u ON u.upload_id = c.upload_id "
                    "WHERE " + scope + " AND c.embedding IS NOT NULL", scope_args).fetchall()
                ids, vecs = [], []
                for r in emb_rows:
                    v = np.frombuffer(r["embedding"], dtype=np.float32)
                    if v.shape[0] == qv.shape[0]:
                        ids.append(r["chunk_id"]); vecs.append(v)
                if vecs:
                    sims = np.stack(vecs) @ qv
                    order = np.argsort(-sims)[:40]
                    for rank, idx in enumerate(order):
                        cos[ids[idx]] = float(sims[idx]); sem_rank[ids[idx]] = rank
            except Exception as e:  # noqa: BLE001 - degrade to keyword-only, say so
                notes.append(f"Semantic search unavailable ({type(e).__name__}); used keyword search only.")
        else:
            notes.append("Semantic search unavailable (no embeddings); used keyword search only.")

        # ---- fuse + gate ------------------------------------------------------------------------
        candidates = set(kw_rank) | set(sem_rank)
        passages: list[Passage] = []
        for cid in candidates:
            kw_hit = cid in kw_rank
            sem_ok = cos.get(cid, -1.0) >= min_semantic
            if not (kw_hit or sem_ok):
                continue
            p = _row_to_passage(rows[cid])
            p.keyword_hit, p.cosine = kw_hit, cos.get(cid)
            p.matched_terms = matched.get(cid, [])
            p.score = (1 / (RRF_K + kw_rank[cid]) if kw_hit else 0) + (1 / (RRF_K + sem_rank[cid]) if cid in sem_rank else 0)
            passages.append(p)
        passages.sort(key=lambda p: (-p.score, p.chunk_id))

        out, used = [], 0
        for p in passages[:top_k]:
            if used + len(p.text) > MAX_CONTEXT_CHARS and out:
                break
            out.append(p); used += len(p.text)
        return {"passages": out, "notes": notes, "searched_chunks": total}
    finally:
        conn.close()
