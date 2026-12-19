PYTHON ?= python

.PHONY: install lint tests validate gate ci freeze compare

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

lint:
	$(PYTHON) -m ruff check --select E9,F63,F7,F82 src tests

tests:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) -m review_intel.entry2 validate

gate:
	$(PYTHON) -m review_intel.entry2 evaluate --mode forward

ci:
	$(MAKE) lint
	$(MAKE) tests
	$(MAKE) validate
	$(MAKE) gate

freeze:
	$(PYTHON) -m review_intel.entry2 freeze

compare:
	$(PYTHON) -m review_intel.entry2 compare
