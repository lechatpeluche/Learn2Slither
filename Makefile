PYTHON ?= $(shell if [ -x .venv/bin/python ]; then printf '.venv/bin/python'; else printf 'python3'; fi)
ARGS ?=
MODEL ?= models/final.json

.DEFAULT_GOAL := help
.PHONY: help run smoke require-dev lint test check-models verify verify-release

help:
	@printf '%s\n' \
	  'make run ARGS="-session 1"   Run the game (session count is required)' \
	  'make run ARGS="--help"      Show all game options and defaults' \
	  'make smoke                  Check CLI help and runtime imports' \
	  '' \
	  'LOCAL checks require dev/ and its development dependencies:' \
	  'make verify                 Run smoke, lint, tests and model checks' \
	  'make lint | test | check-models' \
	  'make verify-release MODEL=models/final.json' \
	  '' \
	  'Python: .venv/bin/python when executable, otherwise python3.' \
	  'Override with PYTHON=/path/to/python. No dependencies are installed.'

run:
	$(PYTHON) -m learn2slither.main $(ARGS)

smoke:
	$(PYTHON) -m learn2slither.main --help
	$(PYTHON) -c "import learn2slither.agent, learn2slither.environment, learn2slither.display"

require-dev:
	@for path in dev/tests dev/pytest.ini dev/tools/evaluate.py dev/seeds; do \
	  if [ ! -e "$$path" ]; then \
	    printf '%s\n' "Error: local dev/ inputs are required for this check (missing $$path)." >&2; \
	    exit 1; \
	  fi; \
	done

lint: require-dev
	$(PYTHON) -m flake8 learn2slither dev/tools dev/tests

test: require-dev
	PYTHONPATH=. $(PYTHON) -m pytest -c dev/pytest.ini dev/tests

check-models: require-dev
	$(PYTHON) dev/tools/evaluate.py --check-models

verify: require-dev smoke lint test check-models

verify-release: require-dev
	$(PYTHON) dev/tools/evaluate.py --load "$(MODEL)" --release
