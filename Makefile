DEMO := docker compose -f docker-compose.yml -f docker-compose.demo.yml

.PHONY: setup lint test api chat up down demo demo-down smoke

setup:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy .

test:
	uv run pytest

api:
	uv run uvicorn app.main:create_app --factory --reload --reload-dir app --no-access-log

chat:
	uv run chainlit run chainlit_app.py --port 8080

up:
	docker compose up --build --wait

down:
	docker compose down

demo:
	$(DEMO) up --build --wait

demo-down:
	$(DEMO) down --volumes

# Needs a running stack: make up or make demo
smoke:
	uv run pytest tests/smoke.py
