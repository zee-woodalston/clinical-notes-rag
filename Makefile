.DEFAULT_GOAL := help
PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
IMAGE ?= clinical-notes-rag

.PHONY: help
help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(BIN)/activate:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

.PHONY: install
install: $(BIN)/activate ## Create a virtualenv and install the package with dev tools
	$(BIN)/pip install -e ".[dev,llm]"
	$(BIN)/pre-commit install

.PHONY: lint
lint: ## Lint and check formatting
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

.PHONY: format
format: ## Auto-format and fix lint issues
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

.PHONY: typecheck
typecheck: ## Static type checking
	$(BIN)/mypy

.PHONY: test
test: ## Run the test suite with coverage
	$(BIN)/pytest --cov --cov-report=term-missing

.PHONY: check
check: lint typecheck test ## Everything CI runs

.PHONY: run
run: ## Run the full pipeline (generate -> deid -> index -> evaluate)
	$(BIN)/cnrag run

.PHONY: demo
demo: ## Ask a few questions about the first patient in the index
	@patient=$$($(BIN)/cnrag patients --limit 1); \
	for question in "Who does the patient live with?" "What is the smoking history?" \
		"When is the follow-up after discharge?" "What is the patient's blood type?"; do \
		printf "\n> %s\n" "$$question"; \
		CNR_LOG_LEVEL=WARNING $(BIN)/cnrag ask --patient $$patient "$$question"; \
	done

.PHONY: serve
serve: ## Start the API on http://127.0.0.1:8000 (interactive docs at /docs)
	$(BIN)/cnrag serve

.PHONY: evaluate-llm
evaluate-llm: ## Score the LLM answerer on 100 test questions (needs ANTHROPIC_API_KEY, costs money)
	CNR_ANSWER_PROVIDER=claude $(BIN)/cnrag evaluate --limit 100

.PHONY: docker-build
docker-build: ## Build the container image
	docker build -t $(IMAGE):latest .

.PHONY: docker-run
docker-run: ## Run the pipeline in Docker, persisting outputs to ./data and ./artifacts
	docker run --rm -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/artifacts:/app/artifacts" \
		$(IMAGE):latest run

.PHONY: docker-serve
docker-serve: ## Serve the API from Docker, using the outputs of docker-run
	docker run --rm -p 127.0.0.1:8000:8000 -v "$(CURDIR)/data:/app/data" \
		-v "$(CURDIR)/artifacts:/app/artifacts" $(IMAGE):latest serve --host 0.0.0.0

.PHONY: clean
clean: ## Remove generated data, artifacts and caches
	rm -rf data/raw data/deid data/audit artifacts/* .pytest_cache .mypy_cache .ruff_cache .coverage
