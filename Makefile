.PHONY: up down seed_data features train serve batch_score monitor test load_test clean

PYTHON ?= python3

up:
	docker compose up -d --build

down:
	docker compose down -v

seed_data:
	$(PYTHON) -m pipelines.seed_data

features:
	$(PYTHON) -m pipelines.features

train:
	$(PYTHON) -m pipelines.train

serve:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

batch_score:
	$(PYTHON) -m pipelines.batch_score --start $(START) --end $(END)

monitor:
	$(PYTHON) -m pipelines.monitor

test:
	pytest tests/ -v

load_test:
	$(PYTHON) tests/load_test.py

clean:
	rm -rf artifacts/* reports/* monitoring/* out/*
