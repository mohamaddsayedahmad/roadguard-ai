.PHONY: install install-all lint test test-integration db-up db-down db-schema api dashboard inventory

install:
	pip install -e ".[dev,api]"

install-all:
	pip install -e ".[dev,api,geo,db,ml,dashboard,weather]"

lint:
	ruff check src api dashboard pipelines tests

test:
	pytest -m "not integration"

test-integration:
	pytest -m integration

db-up:
	docker compose up -d db

db-down:
	docker compose down

db-schema:
	psql "$$DATABASE_URL" -v ON_ERROR_STOP=1 -f database/schema.sql

api:
	uvicorn api.main:app --reload

dashboard:
	streamlit run dashboard/app.py

inventory:
	python pipelines/ingest.py --list
