PYTHON ?= python3.12
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help install install-runtime lint format test train serve demo docker-build clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(BIN)/python  ## Create .venv with everything (training, tests, linting)
	$(BIN)/pip install -r requirements-dev.txt
	$(BIN)/pip install --no-deps -e .
	$(BIN)/pre-commit install

install-runtime: $(BIN)/python  ## Create .venv with only what the API needs
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install --no-deps -e .

lint:  ## Lint and check formatting
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:  ## Auto-fix lint issues and format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:  ## Run the test suite
	$(BIN)/pytest

train:  ## Train on MovieLens 100k and export to models/
	$(BIN)/python -m movierec.train

serve:  ## Run the API on http://localhost:8000
	$(BIN)/python -m movierec.api

demo:  ## Call the running API with the example client
	$(BIN)/python scripts/demo_client.py

docker-build:  ## Build the production image
	docker build -t movierec .

clean:  ## Remove caches
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
