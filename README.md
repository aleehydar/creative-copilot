# Creative Copilot

Chat agent (LangGraph) that answers questions about stored ad performance and uploaded documents.
**Status: step 2 of 6** (data, SQL tool, agent, persistence, uploads, retrieval + citations).
Tracing, evals, UI come next. The full README (architecture, trade-offs, costs) is written at the end.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # then put your GEMINI_API_KEY in .env
python scripts/list_models.py                          # optional: confirm model names for your key
python -m pytest -q                                    # 42 tests, no API key needed
uvicorn app.api.main:app --reload --port 8000
```

## Try it

```bash
# upload the sample brand guide (own material), then poll until status is "ready"
curl -s -F "file=@sample_docs/brand_guide.pdf" localhost:8000/api/uploads
curl -s localhost:8000/api/uploads/<upload_id>

# ask about it
curl -s localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"message":"What are the main rules in the brand guide I uploaded?"}'

# see raw retrieval scores (to calibrate MIN_SEMANTIC_SCORE)
curl -s "localhost:8000/api/debug/search?q=discounts"
```

## Docker

```bash
cp .env.example .env   # add your key
docker compose up --build
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | `{message, conversation_id?, user_id?}` -> `{conversation_id, answer, steps, usage}` |
| GET | `/api/conversations` | list conversations |
| GET | `/api/conversations/{id}/messages` | full history (survives restarts) |
| POST | `/api/uploads` | multipart `file` (PDF/.txt/.md) -> 202 + `upload_id`; processed in the background |
| GET | `/api/uploads`, `/api/uploads/{id}` | status: queued / processing (stage) / ready / failed (error) |
| GET | `/api/debug/search?q=` | retrieval with scores |
| GET | `/healthz` | liveness |

`sample_docs/` holds our own brand guide (it deliberately says nothing about discounts) and a campaign brief.
