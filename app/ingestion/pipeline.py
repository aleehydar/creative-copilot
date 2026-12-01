"""Background processing of one upload: extract -> chunk -> embed -> index.

Status is written to the uploads table after every stage, so the client can poll
GET /api/uploads/{id} and see exactly where it is (or why it failed)."""
from __future__ import annotations

import logging

from ..db import connect
from ..observability import span
from .chunker import chunk_pdf_pages, chunk_text
from .embeddings import EmbeddingError
from .extract import ExtractionError, extract
from .store import delete_chunks, save_chunks, update_upload

log = logging.getLogger("copilot.ingestion")


def process_upload(upload_id: str, embedder, db_path: str | None = None) -> None:
    conn = connect(db_path)
    stage = "extracting"
    try:
        row = conn.execute("SELECT * FROM uploads WHERE upload_id = ?", (upload_id,)).fetchone()
        if row is None:
            return
        with span("ingest.upload", upload_id=upload_id, filename=row["filename"], user_id=row["user_id"]):
            update_upload(conn, upload_id, status="processing", stage=stage, error=None, warning=None)
            delete_chunks(conn, upload_id)              # makes re-processing (e.g. after a restart) idempotent

            with span("ingest.extract"):
                ex = extract(row["stored_path"], row["content_type"])
            stage = "chunking"
            update_upload(conn, upload_id, stage=stage, n_pages=len(ex.pages) if ex.pages else None)
            with span("ingest.chunk"):
                chunks = chunk_pdf_pages(ex.pages) if ex.kind == "pdf" else chunk_text(ex.text)
            if not chunks:
                raise ExtractionError("No text could be split into passages.")

            stage = "embedding"
            update_upload(conn, upload_id, stage=stage, n_chunks=len(chunks))
            embeddings, warning = None, None
            if embedder is None:
                warning = "No embedding provider configured: keyword search only."
            else:
                try:
                    with span("ingest.embed", n_chunks=len(chunks)):
                        embeddings = embedder.embed_documents([c.text for c in chunks])
                except EmbeddingError as e:             # non-fatal: still searchable by keywords
                    warning = f"Embeddings unavailable ({e}); keyword search only."
                    log.warning("upload %s: %s", upload_id, warning)

            stage = "indexing"
            update_upload(conn, upload_id, stage=stage)
            with span("ingest.index"):
                save_chunks(conn, upload_id, row["user_id"], chunks, embeddings)
            update_upload(conn, upload_id, status="ready", stage="done", warning=warning)
    except ExtractionError as e:
        update_upload(conn, upload_id, status="failed", stage=stage, error=str(e))
    except Exception as e:  # noqa: BLE001 - never let one bad file kill the worker
        log.exception("processing upload %s failed", upload_id)
        update_upload(conn, upload_id, status="failed", stage=stage, error=f"Unexpected error: {type(e).__name__}")
    finally:
        conn.close()
