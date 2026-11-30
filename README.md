# Creative Copilot

Chat agent (LangGraph) that answers questions about stored ad performance and uploaded documents.
**Status: step 1 of 6** (data, SQL tool, agent, persistence, API). Uploads, tracing, evals, UI come next.
The full README (architecture, trade-offs, costs) is written at the end.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # then put your GEMINI_API_KEY in .env
python scripts/list_models.py                          # optional: confirm GEMINI_MODEL works for your key
python -m pytest -q                                    # 19 tests, no API key needed
uvicorn app.api.main:app --reload --port 8000
```

Windows PowerShell: load `.env` with your tool of choice, or just export the variables
(`$env:GEMINI_API_KEY="..."`). The app also reads real environment variables.

Try it:

```bash
curl -s localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"message":"Which five ads had the best ROAS last month?"}'
```

## Docker

```bash
cp .env.example .env   # add your key
docker compose up --build
```

## API (step 1)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | `{message, conversation_id?}` -> `{conversation_id, answer, steps, usage}` |
| GET | `/api/conversations` | list conversations |
| GET | `/api/conversations/{id}/messages` | full history (survives restarts) |
| GET | `/healthz` | liveness |
