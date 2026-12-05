"""Parsing helpers for LOCR text and the CAS monthly sheet.

Inputs here are small hand-written strings and a toy workbook that mimic the
published layouts; they test parsing only and are never used as data.
"""

import pandas as pd

from roadguard.ingestion.cas import tidy_monthly
from roadguard.ingestion.locr import (
    caza_code,
    extract_clock,
    mentions_highway,
    mentions_road,
    normalize_digits,
)


def test_normalize_arabic_digits():
    assert normalize_digits("٢٠٢٤/٠٧/٢٠") == "2024/07/20"


def test_extract_clock_arabic_and_ascii():
    assert extract_clock("نقل عناصر في تمام الساعة ١١:٥٠ من تاريخ اليوم") == "11:50"
    assert extract_clock("الساعة 3.05 فجرا") == "03:05"
    assert extract_clock("حادث سير على طريق عام") is None
    assert extract_clock("الساعة 27:99") is None
    assert extract_clock(None) is None


def test_road_mentions():
    assert mentions_road("حادث على طريق عام بريتال")
    assert mentions_highway("تصادم على اوتوستراد جونية")
    assert not mentions_highway("حادث على طريق عام بريتال")


def test_caza_code():
    assert caza_code(22262) == "22"
    assert caza_code(10210.0) == "10"
    assert caza_code(4321) is None
    assert caza_code(99999) is None
    assert caza_code(float("nan")) is None


def test_tidy_monthly(tmp_path):
    months = [f"M{i}" for i in range(1, 13)]
    header_years = ["", "2018"] + [""] * 12 + ["2019"] + [""] * 12
    header_months = ["Mois / Month"] + months + [" Total 2018"] + months + [" Total 2019"]
    acc = ["Car accidents number"] + list(range(1, 13)) + [78] + [5, 6, 7] + [""] * 9 + [18]
    fat = ["Fatalities number / عدد القتلى"] + [1] * 12 + [12] + [2, 2, 2] + [""] * 9 + [6]
    rows = [["title"] + [""] * 26, [""] * 27, header_years, header_months, acc, fat]
    path = tmp_path / "cas.xlsx"
    pd.DataFrame(rows).to_excel(path, sheet_name="Accidents-Injuries-Fatalities",
                                header=False, index=False)

    out = tidy_monthly(path)
    assert len(out) == 15  # 12 months of 2018 + Jan-Mar 2019; totals and blanks dropped
    assert out["period_start"].iloc[0] == pd.Timestamp("2018-01-01")
    assert out["period_start"].iloc[-1] == pd.Timestamp("2019-03-01")
    assert out.loc[out["period_start"].dt.year == 2018, "accidents"].sum() == 78
    assert out["fatalities"].iloc[-1] == 2
