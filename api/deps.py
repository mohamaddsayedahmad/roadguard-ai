"""Shared dependencies: the artifact store, overridable in tests."""

from roadguard.serving.store import ArtifactStore, get_store


def store() -> ArtifactStore:
    return get_store()
