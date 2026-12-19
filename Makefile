# PaperScout. Run `make help` for the list.
.PHONY: help install corpus eval eval-free test lint backend frontend dev docker

help:
	@grep -E '^[a-z-]+:.*## ' Makefile | awk -F':.*## ' '{printf "  %-11s %s\n", $$1, $$2}'

install: ## Install backend (uv) and frontend (npm) dependencies
	cd backend && uv sync
	cd frontend && npm install

corpus: ## Download the frozen arXiv corpus (about 5 minutes)
	cd backend && uv run python -m eval.build_corpus

eval: ## Score every method on the test set and update the README table
	cd backend && uv run python -m eval.run_eval

eval-free: ## Score only the methods that need no LLM
	cd backend && uv run python -m eval.run_eval --methods bm25,dense,hybrid

test: ## Run the backend tests (no network, no API key)
	cd backend && uv run pytest -q

lint: ## Lint and type-check
	cd backend && uv run ruff check . && uv run ruff format --check .
	cd frontend && npm run typecheck

backend: ## Start the API on :8000
	cd backend && uv run fastapi dev app/main.py --port 8000

frontend: ## Start the web app on :5173
	cd frontend && npm run dev

dev: ## Start both
	$(MAKE) -j2 backend frontend

docker: ## Run the whole app with Docker Compose
	docker compose up --build
