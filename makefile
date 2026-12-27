.PHONY: up down ps logs train reload health traffic drift concept-drift check-drift test-flow dashboard lint test

up:
	docker compose up -d --build

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f api prefect-worker dashboard

train:
	uv run python -m src.train

reload:
	curl -X POST http://localhost:8001/reload-model && echo ""

health:
	curl -s http://localhost:8001/health && echo ""

traffic:
	uv run python -m src.simulate_traffic --n 100

drift:
	uv run python -m src.simulate_traffic --n 150 --mode covariate-drift

concept-drift:
	uv run python -m src.simulate_traffic --n 60 --mode concept-drift --auto-label-rate 0.8

check-drift:
	uv run python -m src.drift

dashboard:
	uv run streamlit run src/dashboard.py

lint:
	uv run ruff check src flows tests

test:
	uv run pytest -v

test-flow:
	docker exec mlops_prefect_worker uv run --no-sync python -c "from flows.retrain_flow import self_healing_flow; self_healing_flow(require_human_approval=False)"
