.PHONY: run dev test seed models
run:            ## everything, in Docker
	docker compose up --build
dev:            ## API only, no Docker (needs .env and a venv)
	uvicorn app.api.main:app --reload --port 8000
test:
	python -m pytest -q
seed:
	python -m app.seed --reset
models:
	python scripts/list_models.py
