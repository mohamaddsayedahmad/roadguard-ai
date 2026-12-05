"""Inspection helpers for CAS Excel files from Open Data Lebanon.

CAS car-accident data are national monthly/yearly aggregates. They must never be
loaded into the ``accidents`` table, which holds individual events only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def describe_workbook(path: Path) -> dict[str, dict]:
    """Return shape and first rows of every sheet, for the data quality report."""
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    return {
        name: {"shape": df.shape, "head": df.head(8).fillna("").astype(str).values.tolist()}
        for name, df in sheets.items()
    }
