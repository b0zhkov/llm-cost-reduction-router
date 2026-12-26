.PHONY: install lint format typecheck test check docker-build compose-up compose-down run

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

install:
	$(PIP) install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

test:
	pytest --cov=llm_router --cov-report=term-missing

check: lint typecheck test

docker-build:
	docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:local .

compose-up:
	docker compose up --build

compose-down:
	docker compose down

run:
	uvicorn llm_router.gateway.app:app --host 0.0.0.0 --port 8000 --reload
