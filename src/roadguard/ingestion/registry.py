"""Typed view of the data source registry in ``configs/data.yaml``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from roadguard.config import data_config

Status = Literal[
    "verified_public", "gated_public", "public_unverified_download", "request_needed", "planned"
]


class DataSource(BaseModel):
    model_config = ConfigDict(extra="allow")

    key: str
    title: str
    priority: Literal["P0", "P1", "P2"]
    owner: str
    role: str
    status: Status
    url: str | None = None
    license: str | None = None
    granularity: str | None = None
    coverage: str | None = None
    verified_on: str | None = None
    notes: str | None = None

    @property
    def is_individual_accident_records(self) -> bool:
        """Only event-level sources may populate the ``accidents`` table."""
        return self.role == "accident_events"


def load_sources(config: dict | None = None) -> dict[str, DataSource]:
    cfg = config if config is not None else data_config()
    return {k: DataSource(key=k, **{kk: str(vv) if kk == "verified_on" and vv else vv
                                    for kk, vv in v.items()})
            for k, v in cfg["sources"].items()}
