.PHONY: install install-train install-serve lint format typecheck typecheck-train test test-train train eval check docker-build docker-train docker-router compose-up compose-down compose-observability run helm-lint kind-smoke terraform-validate qlora-dry-run loadtest

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

install:
	$(PIP) install -e ".[dev]"

install-train:
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -e ".[dev,train,serve]"

install-serve:
	$(PIP) install -e ".[dev,serve]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src --exclude src/llm_router/training

typecheck-train:
	mypy src

test:
	pytest --cov=llm_router --cov-report=term-missing

test-train:
	pytest tests/test_training_pipeline.py --cov=llm_router.training --cov-config=.coveragerc-train --cov-report=term-missing

train:
	llm-router-train --mode tiny --output-dir models/tiny-router --epochs 12 --seed 13

eval:
	llm-router-eval --artifacts models/tiny-router --report-dir eval/reports --gate --min-quality-retention 0.95

check: lint typecheck test

docker-build:
	docker build -f docker/gateway.Dockerfile -t llm-cost-reduction-router:local .

docker-train:
	docker build -f docker/training.Dockerfile --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu -t llm-cost-reduction-router-train:local .

docker-router:
	docker build -f docker/router.Dockerfile -t llm-cost-reduction-router-scorer:local .

compose-up:
	docker compose up --build

compose-down:
	docker compose down

compose-observability:
	docker compose --profile observability up --build

qlora-dry-run:
	llm-router-qlora --config configs/qlora_8gb.yaml --dry-run

loadtest:
	./scripts/run-loadtest.sh

run:
	uvicorn llm_router.gateway.app:app --host 0.0.0.0 --port 8000 --reload

helm-lint:
	helm lint charts/llm-cost-router
	helm template llm-cost-router charts/llm-cost-router --values charts/llm-cost-router/values.yaml >/dev/null
	helm template llm-cost-router charts/llm-cost-router --values charts/llm-cost-router/values-kind.yaml >/dev/null
	helm template llm-cost-router charts/llm-cost-router --values charts/llm-cost-router/values-prod.yaml >/dev/null

kind-smoke:
	./scripts/kind-smoke-test.sh

terraform-validate:
	terraform fmt -check -recursive infra/terraform
	terraform -chdir=infra/terraform/modules/helm-release init -backend=false
	terraform -chdir=infra/terraform/modules/helm-release validate
	terraform -chdir=infra/terraform/environments/local-kind init -backend=false
	terraform -chdir=infra/terraform/environments/local-kind validate
	terraform -chdir=infra/terraform/environments/aws-eks init -backend=false
	terraform -chdir=infra/terraform/environments/aws-eks validate
