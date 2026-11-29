PY := .venv/bin/python

.PHONY: help test lint data baseline

help:
	@echo "Targets: test lint data baseline"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

data:
	@echo "TODO weekend 1: convert CSVs to Parquet and run the schema check"

baseline:
	@echo "TODO weekend 1: train and evaluate the baseline"