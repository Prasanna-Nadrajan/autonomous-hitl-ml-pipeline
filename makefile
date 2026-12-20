.PHONY: setup sync up down logs train serve drift test clean

setup:
	mkdir -p dags data/raw data/incoming docker src tests
	touch src/__init__.py tests/__init__.py

sync:
	uv sync

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

train:
	uv run python src/train.py

serve:
	uv run uvicorn src.app:app --host 0.0.0.0 --port 8001 --reload

drift:
	uv run python src/simulate_traffic.py --inject-drift

test:
	uv run pytest && uv run ruff check .

clean:
	docker compose down -v
