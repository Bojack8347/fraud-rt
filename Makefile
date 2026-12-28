PY := .venv/bin/python

.PHONY: help test lint data baseline mlflow replay features online-features parity train-features train serve pipeline

help:
	@echo "Targets: test lint data baseline mlflow replay features online-features parity train-features train serve pipeline"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

data:
	$(PY) -m fraudrt.data.convert

baseline:
	$(PY) -m fraudrt.training.baseline


mlflow:
	.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db \
		--artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000


replay:
	docker compose up -d redis
	$(PY) -m fraudrt.stream.publisher
	$(PY) -m fraudrt.stream.consumer

features:
	$(PY) -m fraudrt.features.offline

online-features:
	docker compose up -d redis
	$(PY) -m fraudrt.stream.publisher
	$(PY) -m fraudrt.features.consumer

parity:
	docker compose up -d redis
	$(PY) -m fraudrt.features.parity

train-features:
	$(PY) -m fraudrt.training.train_features

train:
	$(PY) -m fraudrt.training.train

serve:
	$(PY) -m uvicorn fraudrt.serving.app:app --host 127.0.0.1 --port 8000

pipeline:
	$(PY) -m fraudrt.training.pipeline