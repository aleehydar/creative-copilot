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
