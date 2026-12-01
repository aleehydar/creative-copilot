"""A single background worker fed by an asyncio queue.

Deliberately not Celery/Redis: one process, one queue, status in SQLite. Concurrency is 1 on purpose
(free-tier embedding rate limits). On startup, anything left 'queued' or 'processing' by a previous
process is re-queued, so a restart never strands an upload."""
from __future__ import annotations

import asyncio
import logging

from ..db import connect
from .pipeline import process_upload

log = logging.getLogger("copilot.worker")


class IngestionWorker:
    def __init__(self, embedder):
        self.embedder = embedder
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        conn = connect()
        try:
            stranded = [r[0] for r in conn.execute(
                "SELECT upload_id FROM uploads WHERE status IN ('queued', 'processing') ORDER BY created_at")]
        finally:
            conn.close()
        for uid in stranded:
            log.info("re-queueing unfinished upload %s", uid)
            self.queue.put_nowait(uid)
        self._task = asyncio.create_task(self._run(), name="ingestion-worker")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def enqueue(self, upload_id: str) -> None:
        self.queue.put_nowait(upload_id)

    async def _run(self) -> None:
        while True:
            upload_id = await self.queue.get()
            try:
                await asyncio.to_thread(process_upload, upload_id, self.embedder)
            except Exception:  # noqa: BLE001 - process_upload already handles errors; belt and braces
                log.exception("worker crashed on %s", upload_id)
            finally:
                self.queue.task_done()
