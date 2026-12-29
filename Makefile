# Reproducibility + checks for the Kadane pulse-detection workspace.
#
# The interpreter is ./.venv (plain venv + pip; requirements.lock pins it exactly). `make env`
# creates/syncs it and every target below runs through it, so nothing needs to be activated.
# One-off override:  make PY=/some/other/python test
ENV_PY := .venv/bin/python
PY ?= $(if $(wildcard $(ENV_PY)),$(ENV_PY),python)

.PHONY: help env env-check env-lock env-upgrade env-remove env-ready rust test figures paper lint typecheck clean

help:  ## list targets
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-14s %s\n", $$1, $$2}'

env:  ## create ./.venv if missing, install requirements.lock when it changed, editable-install kadane_core
	@tools/env.sh sync

env-check:  ## doctor: interpreter, imports, editable install, version drift vs requirements.lock
	@tools/env.sh check

env-lock:  ## rewrite requirements.lock from ./.venv
	@tools/env.sh lock

env-upgrade:  ## move to the newest versions pyproject.toml allows and rewrite requirements.lock
	@tools/env.sh sync --upgrade

env-remove:  ## delete ./.venv (asks first)
	@tools/env.sh remove

env-ready:  # guard: a clear message instead of ModuleNotFoundError when the env is missing
	@$(PY) -c 'import kadane_core' 2>/dev/null || { \
	  echo "kadane_core is not importable with PY=$(PY). Run 'make env' (or pass PY=<interpreter>)."; exit 1; }

CARGO ?= $(if $(shell command -v cargo),cargo,$(HOME)/.cargo/bin/cargo)

rust:  ## build the Rust kernels (kadane_rs/, for this machine's CPU); tests/test_rust.py skips without them
	cd kadane_rs && $(CARGO) build --release

test: env-ready  ## correctness + reproducibility suite
	$(PY) -m pytest -q

figures: env-ready  ## regenerate every area's figures and tables from seed, then assemble the paper's copies
	$(PY) 01_context/src/make_figures.py
	$(PY) 02_statistics/src/make_figures.py
	$(PY) 03_timing/src/make_figures.py
	$(PY) 04_publication/src/make_schematics.py
	$(PY) 04_publication/src/make_cost_recovery.py
	$(PY) 04_publication/src/make_comparator_appendix_figure.py
	$(PY) 04_publication/src/assemble_figures.py

paper:  ## build the manuscript (04_publication/src/main.tex) into 04_publication/results/main.pdf; run `make figures` first for fresh figures
	cd 04_publication/src && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../results main.tex

lint: env-ready  ## ruff over every Python source
	$(PY) -m ruff check kadane_core 01_context/src 02_statistics/src 03_timing/src 04_publication/src tests tools

typecheck: env-ready  ## optional type checks on the engine
	$(PY) -m mypy kadane_core

clean:  ## remove caches and build metadata (the env itself: make env-remove)
	rm -rf .pytest_cache .ruff_cache 04_publication/src/.ruff_cache kadane_core.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
