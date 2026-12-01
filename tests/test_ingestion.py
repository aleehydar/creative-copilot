"""Chunking, pipeline and retrieval, offline (HashEmbedder stands in for Gemini)."""
import shutil
import uuid
from pathlib import Path

import pytest

from app.config import get_settings
from app.db import connect, init_db
from app.ingestion.chunker import MAX_CHARS, chunk_pdf_pages, chunk_text
from app.ingestion.embeddings import EmbeddingError, HashEmbedder
from app.ingestion.extract import extract
from app.ingestion.pipeline import process_upload
from app.retrieval import search

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"
GUIDE, BRIEF = SAMPLES / "brand_guide.pdf", SAMPLES / "campaign_brief.txt"


def register(path: Path, user: str = "demo", kind: str = "pdf") -> str:
    """Insert an upload row the way the API would (without HTTP) and return its id."""
    init_db()
    uid = uuid.uuid4().hex[:12]
    dest = get_settings().uploads_dir / uid / path.name
    dest.parent.mkdir(parents=True)
    shutil.copy(path, dest)
    conn = connect()
    conn.execute("INSERT INTO uploads (upload_id, user_id, filename, stored_path, content_type, size_bytes, status) "
                 "VALUES (?, ?, ?, ?, ?, ?, 'queued')", (uid, user, path.name, str(dest), kind, dest.stat().st_size))
    conn.commit(); conn.close()
    return uid


def status(uid):
    conn = connect()
    try:
        return dict(conn.execute("SELECT * FROM uploads WHERE upload_id = ?", (uid,)).fetchone())
    finally:
        conn.close()


# ------------------------------------------------------------------ chunking
def test_text_chunks_carry_line_ranges_and_sections():
    chunks = chunk_text(BRIEF.read_text())
    audience = next(c for c in chunks if c.section == "Audience")
    assert "Karachi" in audience.text and audience.line_start == 8 and audience.line_end == 9
    assert all(len(c.text) <= MAX_CHARS for c in chunks)


def test_oversized_paragraph_is_split_with_overlap():
    text = " ".join(f"This is sentence number {i} about nothing in particular." for i in range(60))
    chunks = chunk_text(text)
    assert len(chunks) > 3 and all(len(c.text) <= MAX_CHARS + 150 for c in chunks)
    assert chunks[0].text.split()[-1] in chunks[1].text           # overlap carries context across the cut


def test_brand_guide_each_rule_is_its_own_chunk_with_page():
    ex = extract(str(GUIDE), "pdf")
    assert len(ex.pages) == 3
    chunks = chunk_pdf_pages(ex.pages)
    rule4 = next(c for c in chunks if c.section and c.section.startswith("Rule 4"))
    assert rule4.page == 2 and "shame" in rule4.text
    assert sum(1 for c in chunks if c.section and c.section.startswith("Rule")) == 10


def test_sample_guide_says_nothing_about_discounts():
    text = " ".join(extract(str(GUIDE), "pdf").pages).lower()
    for word in ("discount", "sale", "price", "offer", "deal", "promo", "coupon", "%"):
        assert word not in text


# ------------------------------------------------------------------ pipeline + retrieval
@pytest.fixture()
def indexed():
    uid = register(GUIDE)
    process_upload(uid, HashEmbedder())
    return uid


def test_pipeline_marks_ready_with_counts(indexed):
    row = status(indexed)
    assert row["status"] == "ready" and row["stage"] == "done" and row["n_pages"] == 3 and row["n_chunks"] >= 10
    assert row["warning"] is None


def test_search_returns_page_citations(indexed):
    res = search("exclamation marks in hooks", "demo", HashEmbedder(), top_k=3)
    assert res["passages"][0].citation.startswith("brand_guide.pdf, p.1 (Rule 3")
    res = search("competitors", "demo", HashEmbedder(), top_k=3)
    assert res["passages"][0].citation.startswith("brand_guide.pdf, p.2 (Rule 6")


def test_topic_the_guide_does_not_cover_returns_nothing(indexed):
    for q in ("discounts", "what is the discount policy", "promotional pricing and offers"):
        assert search(q, "demo", HashEmbedder())["passages"] == [], q


def test_filename_filter(indexed):
    assert search("competitors", "demo", HashEmbedder(), filename="nope.pdf")["passages"] == []
    assert search("competitors", "demo", HashEmbedder(), filename="BRAND_GUIDE.pdf")["passages"]


def test_text_upload_citation_uses_lines_and_section():
    uid = register(BRIEF, kind="text")
    process_upload(uid, HashEmbedder())
    p = search("review results every Monday", "demo", HashEmbedder())["passages"][0]
    assert p.citation == "campaign_brief.txt, lines 20-22 (section: Budget And Timing)"


def test_users_cannot_see_each_others_documents():
    process_upload(register(GUIDE, user="alice"), HashEmbedder())
    assert search("competitors", "alice", HashEmbedder())["passages"]
    assert search("competitors", "bob", HashEmbedder())["passages"] == []


def test_embedding_failure_degrades_to_keyword_search():
    class Broken(HashEmbedder):
        def embed_documents(self, texts):
            raise EmbeddingError("quota exhausted")

    uid = register(GUIDE)
    process_upload(uid, Broken())
    row = status(uid)
    assert row["status"] == "ready" and "keyword search only" in row["warning"]
    assert search("competitors", "demo", None)["passages"][0].citation.startswith("brand_guide.pdf, p.2")


def test_query_embedding_failure_is_reported_not_fatal(indexed):
    class BrokenQuery(HashEmbedder):
        def embed_query(self, text):
            raise RuntimeError("boom")

    res = search("competitors", "demo", BrokenQuery())
    assert res["passages"] and any("keyword" in n for n in res["notes"])


def test_corrupt_pdf_fails_cleanly(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not really a pdf")
    uid = register(bad)
    process_upload(uid, HashEmbedder())
    row = status(uid)
    assert row["status"] == "failed" and row["error"]


def test_reprocessing_is_idempotent(indexed):
    process_upload(indexed, HashEmbedder())
    conn = connect()
    n = conn.execute("SELECT COUNT(*) FROM chunks WHERE upload_id = ?", (indexed,)).fetchone()[0]
    n_fts = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    assert n == status(indexed)["n_chunks"] == n_fts
