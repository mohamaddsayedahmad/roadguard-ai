"""Loader and profiling helpers for the LOCR dataset (GEOAI group, CNRS Lebanon).

The published zip holds two legacy Excel files:

* ``Accidents-*.xls``: one row per social-media report of a crash
  (``id_acc, id_loc, text_acc, date_acc, source_acc, victimnb_acc, injurednb_acc,
  type_acc, category_acc, imagesurl_acc``).
* ``Locations-*.xls``: the gazetteer the reports were geocoded to
  (``id_loc, id_mun, id_cf, id_cfarabic, lat_loc, lon_loc, name_loc``).

Two facts drive how the data can be used, and both are measured by
``pipelines/profile_locr.py``:

* ``date_acc`` is the time the report was **posted**, not the time of the crash.
  The crash time appears only inside the Arabic text, for part of the reports.
* ``lat_loc``/``lon_loc`` is the centroid of a named place (village, neighbourhood
  or landmark), not the crash point. The first two digits of ``id_cf`` give the
  caza (district), which is the finest administrative unit available for every row.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

# Lebanon's 26 cazas by their two-digit administrative code (governorate digit +
# caza digit). Checked against LOCR itself: the most frequent place names under
# each prefix belong to that caza (see reports/research/locr_profile.md).
CAZA_CODES: dict[str, str] = {
    "10": "Beirut",
    "21": "Baabda", "22": "Matn", "23": "Chouf", "24": "Aley", "25": "Keserwan", "26": "Jbeil",
    "31": "Tripoli", "32": "Koura", "33": "Zgharta", "34": "Batroun", "35": "Akkar",
    "36": "Bcharre", "37": "Minieh-Danniyeh",
    "51": "Zahle", "52": "West Bekaa", "53": "Baalbek", "54": "Hermel", "55": "Rashaya",
    "61": "Saida", "62": "Tyre", "63": "Jezzine",
    "71": "Nabatieh", "72": "Bint Jbeil", "73": "Marjayoun", "74": "Hasbaya",
}

# geoBoundaries LBN ADM2 ``shapeName`` -> caza code.
GEOBOUNDARIES_TO_CAZA: dict[str, str] = {
    "Beirut": "10",
    "Baabda": "21", "El Metn": "22", "Chouf": "23", "Aley": "24", "Kesrouan": "25", "Jbail": "26",
    "Tripoli": "31", "Koura": "32", "Zgharta": "33", "Batroun": "34", "Akkar": "35",
    "Bcharre": "36", "Minieh-Dinnieh": "37",
    "Zahle": "51", "West Bekaa": "52", "Baalbek": "53", "Hermel": "54", "Rachaya": "55",
    "Saida": "61", "Sour": "62", "Jezzine": "63",
    "Nabatiye": "71", "Bent Jbail": "72", "Marjaayoun": "73", "Hasbaya": "74",
}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# "الساعة 11:50" / "ساعة ٠٣:٣٠" (also with Arabic decimal separator or a dot).
_CLOCK = re.compile(r"(?:الساعة|ساعة)\s*(\d{1,2})\s*[:٫.]\s*(\d{2})")
_ROAD_WORDS = re.compile(r"طريق|اوتوستراد|أوتوستراد|أتوستراد|اتوستراد|جسر|نفق|مستديرة")
_HIGHWAY_WORDS = re.compile(r"اوتوستراد|أوتوستراد|أتوستراد|اتوستراد")


def normalize_digits(text: str) -> str:
    """Map Arabic-Indic and Persian digits to ASCII digits."""
    return text.translate(_ARABIC_DIGITS)


def extract_clock(text: str | None) -> str | None:
    """Return the first ``HH:MM`` stated after "الساعة" in a report, or None."""
    if not isinstance(text, str):
        return None
    m = _CLOCK.search(normalize_digits(text))
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if hh > 23 or mm > 59:
        return None
    return f"{hh:02d}:{mm:02d}"


def mentions_road(text: str | None) -> bool:
    return isinstance(text, str) and bool(_ROAD_WORDS.search(text))


def mentions_highway(text: str | None) -> bool:
    return isinstance(text, str) and bool(_HIGHWAY_WORDS.search(text))


def caza_code(id_cf: int | float | None) -> str | None:
    """Two-digit caza code from the LOCR ``id_cf`` (5-digit cadastral code)."""
    if id_cf is None or pd.isna(id_cf):
        return None
    s = str(int(id_cf))
    if len(s) != 5 or s[:2] not in CAZA_CODES:
        return None
    return s[:2]


def read_locr_zip(zip_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read (accidents, locations) straight from the immutable raw zip."""
    frames: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            key = Path(name).name.split("-")[0].lower()
            if key in {"accidents", "locations"} and name.lower().endswith(".xls"):
                frames[key] = pd.read_excel(io.BytesIO(zf.read(name)), engine="xlrd")
    missing = {"accidents", "locations"} - frames.keys()
    if missing:
        raise ValueError(f"{zip_path} lacks {sorted(missing)} workbook(s)")
    return frames["accidents"], frames["locations"]


def enrich(accidents: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    """Join reports to the gazetteer and add the derived profiling columns."""
    loc = locations.copy()
    loc["caza_code"] = loc["id_cf"].map(caza_code)
    loc["caza"] = loc["caza_code"].map(CAZA_CODES)
    df = accidents.merge(loc, on="id_loc", how="left", validate="many_to_one")
    df["posted_at"] = pd.to_datetime(df["date_acc"], errors="coerce")
    df["text_clock"] = df["text_acc"].map(extract_clock)
    df["mentions_road"] = df["text_acc"].map(mentions_road)
    df["mentions_highway"] = df["text_acc"].map(mentions_highway)
    return df
