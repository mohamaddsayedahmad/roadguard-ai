"""Smoke tests: every dashboard page renders without an exception.

With no model artifacts, each page must stop with instructions, not a traceback. With the
real artifacts on this machine (models/), each page must render fully; that test is
skipped where they have not been built, for example in CI.
"""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from roadguard.config import REPO_ROOT  # noqa: E402
from roadguard.serving.store import MODELS, ArtifactStore, models_dir  # noqa: E402

APP = REPO_ROOT / "dashboard" / "app.py"
PAGES = ["overview", "assistant", "risk", "hotspots", "severity", "dispatch", "response",
         "models"]


def render(page: str) -> AppTest:
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    at.switch_page(f"views/{page}.py")
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_without_artifacts_explains_what_to_run(page, tmp_path, monkeypatch):
    monkeypatch.setenv("ROADGUARD_MODELS_DIR", str(tmp_path))
    at = render(page)
    assert not at.exception
    if page != "models":
        assert any("export_models.py" in c.value for c in at.code)


def _built() -> bool:
    s = ArtifactStore(models_dir())
    return all(s.available().values()) and s.has_layers()


@pytest.mark.skipif(not _built(), reason="model artifacts not built on this machine")
@pytest.mark.parametrize("page", PAGES)
def test_page_with_real_artifacts(page, monkeypatch):
    monkeypatch.setenv("ROADGUARD_MODELS_DIR", str(models_dir()))
    at = render(page)
    assert not at.exception
    assert not at.error
    assert set(ArtifactStore(models_dir()).available()) == set(MODELS)
