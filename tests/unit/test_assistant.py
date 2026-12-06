"""Ask RoadGuard: questions are routed to the right analysis, and answers are complete."""

import sys

import pytest

pytest.importorskip("streamlit")
from roadguard.config import REPO_ROOT  # noqa: E402
from roadguard.serving.store import ArtifactStore, models_dir  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "dashboard"))
from components.assistant import SUGGESTED, answer, find_caza, route  # noqa: E402


@pytest.mark.parametrize("question,key", [
    ("Where are crashes most deadly?", "fatal"),
    ("Which district has the highest crash rate per km of road?", "rate"),
    ("What is the forecast for next week?", "forecast"),
    ("Which areas can an ambulance not reach in 15 min?", "coverage"),
    ("Why are some crashes fatal? Which factor matters?", "drivers"),
    ("Would relocating bases improve things?", "relocate"),
    ("Which towns had the most reports?", "places"),
    ("Tell me about Akkar", "district"),
    ("What's the weather like?", "help"),
])
def test_routing(question, key):
    assert route(question) == key


def test_suggestions_route_to_themselves():
    for key, text in SUGGESTED.items():
        assert route(text) == key


def test_district_names_are_found_whole_word():
    assert find_caza("tell me about baalbek please") is not None
    assert find_caza("Matn and Beirut") is not None
    assert find_caza("nothing here") is None


@pytest.mark.skipif(not (all(ArtifactStore(models_dir()).available().values())
                         and ArtifactStore(models_dir()).has_layers()),
                    reason="model artifacts not built on this machine")
@pytest.mark.parametrize("question", [*SUGGESTED.values(), "Tell me about Akkar",
                                      "forecast for Beirut", "hello"])
def test_answers_with_real_artifacts(question):
    a = answer(ArtifactStore(models_dir()), question)
    assert a.title and a.text
    assert a.table is not None and len(a.table) > 0
    assert "nan" not in a.text.lower()
