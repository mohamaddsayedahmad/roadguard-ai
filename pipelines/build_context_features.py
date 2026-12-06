"""Weather (ERA5-Land) and traffic (Tari'ak) features per caza and week.

    python pipelines/build_context_features.py

Writes to data/processed/:

* caza_week_weather.parquet      same-week and previous-week weather per caza-week
* caza_traffic_static.csv        caza speed profile from Tari'ak points before 2018
* caza_week_traffic_prev.parquet previous-week Tari'ak speeds per caza-week
* tariak_coverage.csv            moving QC-passed points per caza and year
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roadguard.config import REPO_ROOT, data_config
from roadguard.features.traffic import points_by_caza, static_profile, weekly_prev
from roadguard.features.weather import daily_by_caza, weekly_weather
from roadguard.geospatial.districts import load_districts
from roadguard.ingestion.download import latest_download
from roadguard.ingestion.tariak import load_velocities, qc_summary

PROFILE_END = "2018-01-01"  # traffic profile uses training-period points only


def era5_files() -> list[Path]:
    manifest = REPO_ROOT / data_config()["paths"]["manifest"]
    entries = [e for e in json.loads(manifest.read_text()) if e["source"] == "era5_land"]
    if not entries:
        raise SystemExit("No ERA5-Land files. Run: python pipelines/fetch_era5.py")
    return sorted({Path(e["path"]) for e in entries if Path(e["path"]).name.startswith("caza_")})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-traffic", action="store_true")
    ap.add_argument("--skip-weather", action="store_true")
    args = ap.parse_args(argv)
    out = REPO_ROOT / data_config()["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))

    if not args.skip_weather:
        daily = daily_by_caza(era5_files())
        weekly = weekly_weather(daily)
        weekly.to_parquet(out / "caza_week_weather.parquet", index=False)
        print(f"weather: {len(daily):,} caza-days, {weekly['week'].nunique()} weeks")

    if not args.skip_traffic:
        path = Path(latest_download("tariak", filename="velocities.csv")["path"])
        points = load_velocities(path)
        print("tariak QC:", qc_summary(points))
        pts = points_by_caza(points, districts)
        static = static_profile(pts, PROFILE_END)
        static.to_csv(out / "caza_traffic_static.csv", index=False)
        weekly_prev(pts, static).to_parquet(out / "caza_week_traffic_prev.parquet", index=False)
        cov = pts.groupby(["caza_code", pts["observed_at"].dt.year]).size().unstack(fill_value=0)
        cov.to_csv(out / "tariak_coverage.csv")
        print(f"traffic: {len(pts):,} moving points in Lebanon; years {list(cov.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
