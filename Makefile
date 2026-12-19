# Uses .venv/bin/python when present (main checkout), else the active `python` (worktrees, CI).
PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python)
PYTEST = $(PYTHON) -m pytest
RUFF = $(PYTHON) -m ruff
FAST = -m "not reference and not slow and not network"

.PHONY: install lint format check ref slow all-tests cov

install:
	$(PYTHON) -m pip install -e ".[dev,viz,bench]"

lint:
	$(RUFF) check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

check:
	$(RUFF) check .
	$(RUFF) format --check .
	$(PYTEST) $(FAST)

ref:
	$(PYTEST) -m reference

# pytest exit code 5 means no test carries the marker; that counts as success for this target only.
slow:
	$(PYTEST) -m slow; status=$$?; [ $$status -eq 0 ] || [ $$status -eq 5 ]

all-tests:
	$(PYTEST)

cov:
	$(PYTEST) $(FAST) --cov=diffcore --cov-report=term-missing
