"""Model serving: load exported artifacts and answer prediction requests.

Shared by the FastAPI app (``api/``) and the Streamlit dashboard (``dashboard/``), so both
return identical numbers. Artifacts are produced by ``pipelines/export_models.py`` and
``pipelines/optimize_response.py`` under ``models/`` (not committed; derived from data).
"""
