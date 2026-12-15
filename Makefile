# Developer entry points. Docker is the reference environment (acados lives there);
# the host venv (uv) runs everything except acados-marked tests.

IMAGE      ?= safefilter:dev
ROS_IMAGE  ?= safefilter:jazzy
DOCKERFILE := docker/Dockerfile
WORKDIR    := /ws/safefilter
AS_USER    := --user $(shell id -u):$(shell id -g)
DOCKER_RUN := docker run --rm $(AS_USER) -v "$(CURDIR)":$(WORKDIR) -w $(WORKDIR) $(IMAGE)
TTY        := $(shell [ -t 0 ] && echo -it)

.DEFAULT_GOAL := help
.PHONY: help docker-build docker-build-ros shell verify verify-host test test-host bench lint fmt typecheck m0-check docs clean

help: ## Show targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n", $$1, $$2}'

# ------------------------------------------------------------------ Docker (reference)
docker-build: ## Build the dev image (Ubuntu 24.04 + acados v0.6.1 + safefilter[dev,bench])
	docker build -f $(DOCKERFILE) --target dev -t $(IMAGE) .

docker-build-ros: ## Build the ROS 2 Jazzy variant (needed from M11)
	docker build -f $(DOCKERFILE) --target dev --build-arg BASE=ros:jazzy-ros-base -t $(ROS_IMAGE) .

shell: ## Interactive shell in the dev container with the repo mounted
	docker run --rm $(TTY) $(AS_USER) -v "$(CURDIR)":$(WORKDIR) -w $(WORKDIR) $(IMAGE) bash

verify: ## FULL gate in Docker: ruff + format check + mypy + all tests incl. acados
	$(DOCKER_RUN) bash -lc 'ruff check . && ruff format --check . && mypy && pytest -q'

test: ## All tests in Docker (pass ARGS="-k name" to filter)
	$(DOCKER_RUN) bash -lc 'pytest -q $(ARGS)'

bench: ## Run a Python entry point in Docker, ARGS=...
	$(DOCKER_RUN) bash -lc 'python $(ARGS)'

m0-check: ## M0 agent gate: acados minimal example + acados integration test in Docker
	$(DOCKER_RUN) bash -lc 'cd $$ACADOS_SOURCE_DIR/examples/acados_python/getting_started && \
	  cp -r . /tmp/m0 && cd /tmp/m0 && python minimal_example_ocp.py && \
	  cd $(WORKDIR) && pytest -q -m acados'

# ------------------------------------------------------------------ Host (fast loop)
verify-host: ## Fast host gate (no acados): ruff + format check + mypy + tests
	uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q

test-host: ## Host tests only
	uv run pytest -q $(ARGS)

lint: ## ruff lint (host)
	uv run ruff check .

fmt: ## Auto-format + autofix (host)
	uv run ruff format . && uv run ruff check --fix .

typecheck: ## mypy strict on src/ (host)
	uv run mypy

docs: ## Build the docs site with Zensical (host, needs extra: docs)
	uv run --extra docs zensical build

clean: ## Remove caches and generated code
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis site build dist c_generated_code
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
