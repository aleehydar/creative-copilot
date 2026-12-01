# Decisions log (feeds the README; written as we go so the reasoning is fresh)

## D1. One provider (Gemini) behind a factory
Free tier, one key covers chat + embeddings + native video. Provider is an env var, so a rate-limited or
unavailable free tier is a config change, not a rewrite. Trade-off: free-tier data may be used by Google,
so only synthetic / own material is ever used.

## D2. SQLite for everything (ads, uploads, chunks, checkpoints)
Zero-ops, one Docker volume, trivially restart-safe. Checkpoints live in a separate file so they never
contend with app writes. Upgrade path: Postgres + pgvector once there is more than one writer or real scale.

## D3. Structured `query_ads` tool, not free-form text-to-SQL
Numbers must be computed from data (req. 3). A whitelisted, parameterised tool with a read-only connection
means: no injection surface, metric definitions live in one place, group metrics are ratio-of-sums (not the
average of per-ad ratios), and results are unit-testable against a Python reference. Cost: less flexible
than raw SQL; adding a filter is a few lines.

## D4. "Last month" = ads launched in the previous calendar month
The brief gives one row per ad with lifetime totals and a single launch date, so this is the only
interpretation the schema supports. The system prompt carries concrete date ranges and the agent states its
interpretation in answers. Seed data is dated relative to the run date so the month is never empty.

## D5. Explicit LangGraph (agent <-> tools) instead of a prebuilt helper
Named nodes show up in traces; "which tool(s) to use" is visibly the model's decision. System prompt is
rebuilt each call (fresh dates) and is not persisted in state.

## D6. One in-flight turn per conversation (asyncio lock)
Two concurrent turns on one thread would interleave messages in the checkpoint.

## D7. Rule-breaking hooks get high CTR, low conversion (seed design)
Makes "do the top-CTR hooks follow the brand guide?" a real question: clickbait earns clicks, not buyers.

## D8. Uploads: 202 + background worker + pollable status (no Celery/Redis)
One asyncio queue, one worker, concurrency 1 (free-tier rate limits). Status (queued -> processing -> ready/failed,
with the current stage) lives in SQLite. On startup, uploads left queued/processing by a dead process are
re-queued and re-processed idempotently, so a restart never strands a file. Trade-off: single process; the
upgrade path is a real queue (RQ/Celery) once there is more than one app instance.

## D9. Provenance-preserving chunking
Chunks never cross a PDF page and remember page (PDF) or line range + nearest heading (text). Lines that look
like "Rule 4. ..." / numbered items / headings start new chunks, so each rule is its own passage and the
citation is exact: `brand_guide.pdf, p.2 (Rule 4. No fear or shame openers)`. Scanned PDFs are rejected with a
clear message (no OCR) rather than silently indexed as empty.

## D10. Hybrid retrieval (FTS5/BM25 + Gemini embeddings, RRF) with a relevance gate
Keyword search catches exact rule terms; embeddings catch paraphrases; Reciprocal Rank Fusion merges the two
without calibrating scores against each other. A passage is returned only if it has a keyword hit on a
distinctive term OR clears a cosine threshold; otherwise the tool returns "nothing relevant" so the agent can
say "the guide doesn't mention discounts". If embeddings fail, retrieval degrades to keyword-only and says so.
Trade-off: brute-force cosine in numpy is fine to ~100k chunks; beyond that use sqlite-vec / pgvector.

## D11. User scoping comes from the run config, never from model arguments
`user_id` travels in LangGraph's `configurable`, so the model cannot ask for another user's documents. Tested
end-to-end through the graph, and mutation-checked (tests fail if scoping is removed).
