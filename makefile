.PHONY: up down ps logs train reload health traffic drift check-drift test-flow

up:
	docker compose up -d --build

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f api prefect-worker

train:
	uv run python -m src.train

reload:
	curl -X POST http://localhost:8001/reload-model && echo ""

health:
	curl -s http://localhost:8001/health && echo ""

traffic:
	uv run python -m src.simulate_traffic --n 100

drift:
	uv run python -m src.simulate_traffic --n 150 --inject-drift

check-drift:
	uv run python -m src.drift

test-flow:
	docker exec mlops_prefect_worker uv run --no-sync python -c "from flows.retrain_flow import self_healing_flow; self_healing_flow(require_human_approval=False)"
