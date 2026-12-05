"""Inspection helpers for CAS Excel files from Open Data Lebanon.

CAS car-accident data are national monthly/yearly aggregates. They must never be
loaded into the ``accidents`` table, which holds individual events only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MONTHLY_SHEET = "Accidents-Injuries-Fatalities"
_ROW_KEYS = {
    "car accidents number": "accidents",
    "injuries number": "injuries",
    "fatalities number": "fatalities",
}


def tidy_monthly(path: Path, sheet: str = MONTHLY_SHEET) -> pd.DataFrame:
    """Reshape the CAS monthly sheet (years across, 13 columns each) to long form.

    Returns one row per month with ``period_start`` and whichever of ``accidents``,
    ``injuries`` and ``fatalities`` the sheet holds. Yearly "Total" columns and
    empty months are dropped; values are kept exactly as published.
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    year_row = next(i for i in range(len(raw)) if str(raw.iat[i, 1]).strip().isdigit())
    month_row = year_row + 1
    years = raw.iloc[year_row, 1:].replace("", pd.NA).ffill()
    labels = raw.iloc[month_row, 1:].astype(str)

    records: dict[pd.Timestamp, dict[str, float]] = {}
    for r in range(month_row + 1, len(raw)):
        label = str(raw.iat[r, 0]).lower()
        key = next((v for k, v in _ROW_KEYS.items() if k in label), None)
        if key is None:
            continue
        month_no = 0
        prev_year = None
        for c, year, lab in zip(range(1, raw.shape[1]), years, labels, strict=True):
            if pd.isna(year):
                continue
            if year != prev_year:
                month_no, prev_year = 0, year
            if "total" in lab.lower():
                continue
            month_no += 1
            value = pd.to_numeric(raw.iat[r, c], errors="coerce")
            if pd.isna(value):
                continue
            ts = pd.Timestamp(year=int(year), month=month_no, day=1)
            records.setdefault(ts, {})[key] = float(value)
    out = pd.DataFrame.from_dict(records, orient="index").sort_index()
    out.index.name = "period_start"
    return out.reset_index()


def describe_workbook(path: Path) -> dict[str, dict]:
    """Return shape and first rows of every sheet, for the data quality report."""
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    return {
        name: {"shape": df.shape, "head": df.head(8).fillna("").astype(str).values.tolist()}
        for name, df in sheets.items()
    }
