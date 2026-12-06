.PHONY: install install-all lint test test-integration db-up db-down db-schema api dashboard inventory \
	profile-locr district-week load-db train-baselines context-features train-context \
	train-severity analytics fetch-ems response export-models layers spatial-holdout \
	report-figures report-pdf

install:
	pip install -e ".[dev,api]"

install-all:
	pip install -e ".[dev,api,geo,db,ml,dashboard,weather]"

lint:
	ruff check src api dashboard pipelines tests

test:
	python -m pytest -m "not integration"

test-integration:
	python -m pytest -m integration

db-up:
	docker compose up -d db

db-down:
	docker compose down

db-schema:
	psql "$$DATABASE_URL" -v ON_ERROR_STOP=1 -f database/schema.sql

api:
	python -m uvicorn api.main:app --reload

dashboard:
	python -m streamlit run dashboard/app.py

inventory:
	python pipelines/ingest.py --list

profile-locr:
	python pipelines/profile_locr.py

district-week:
	python pipelines/build_district_week.py

load-db:
	python pipelines/load_db.py

train-baselines:
	python pipelines/train_risk_baselines.py

context-features:
	python pipelines/build_context_features.py

train-context:
	python pipelines/train_risk_context.py

train-severity:
	python pipelines/train_severity.py

analytics:
	python pipelines/analytics_districts.py

fetch-ems:
	python pipelines/ingest.py --source osm_lebanon_2026
	python pipelines/fetch_ems_stations.py

response:
	python pipelines/optimize_response.py

export-models:
	python pipelines/export_models.py

layers:
	python pipelines/export_dashboard_layers.py

spatial-holdout:
	python pipelines/evaluate_spatial_holdout.py

report-figures:
	python pipelines/report_figures.py

report-pdf:
	python pipelines/build_report_pdf.py
