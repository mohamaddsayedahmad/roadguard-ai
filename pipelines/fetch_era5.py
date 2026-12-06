"""Download ERA5-Land hourly time series for one land grid point per caza.

    python pipelines/fetch_era5.py                       # 2016-01-01 to 2019-12-31

Uses the CDS dataset ``reanalysis-era5-land-timeseries`` (CSV, hourly 2 m temperature
and hourly precipitation). CSV avoids binary netCDF readers, which Windows Application
Control blocks on this machine.

Needs a CDS account, the ERA5-Land licence accepted, and the API key in
``%USERPROFILE%\\.cdsapirc`` (read by ``cdsapi`` itself; never read or printed here).

Point per caza: the 0.1-degree ERA5-Land grid point inside the caza closest to the
caza's representative point. ERA5-Land has no values over sea, so a point that comes back
empty (coastal Beirut, for example) is replaced by the next closest grid point, checked
with a one-day request first. The chosen points are saved with each file name and in
``data/raw/era5_land/points.csv``.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from roadguard.config import REPO_ROOT, data_config
from roadguard.geospatial.districts import load_districts
from roadguard.ingestion.download import latest_download, record_in_manifest

DATASET = "reanalysis-era5-land-timeseries"
VARIABLES = ["2m_temperature", "total_precipitation"]
GRID = 0.1
MAX_CANDIDATES = 8


def candidates(geom, n: int = MAX_CANDIDATES) -> list[tuple[float, float]]:
    """Grid points ordered: inside the caza first, then by distance to its centre."""
    rp = geom.representative_point()
    minx, miny, maxx, maxy = geom.bounds
    lons = np.round(np.arange(np.floor(minx / GRID) - 1, np.ceil(maxx / GRID) + 2) * GRID, 1)
    lats = np.round(np.arange(np.floor(miny / GRID) - 1, np.ceil(maxy / GRID) + 2) * GRID, 1)
    pts = gpd.GeoDataFrame(
        [(la, lo) for la in lats for lo in lons], columns=["lat", "lon"],
        geometry=gpd.points_from_xy([lo for la in lats for lo in lons],
                                    [la for la in lats for lo in lons]), crs=4326)
    pts["inside"] = pts.within(geom)
    pts["dist"] = pts.to_crs(32636).distance(
        gpd.GeoSeries([rp], crs=4326).to_crs(32636).iloc[0])
    pts = pts.sort_values(["inside", "dist"], ascending=[False, True])
    return list(zip(pts["lat"], pts["lon"], strict=True))[:n]


def retrieve(client, lat: float, lon: float, dates: str, dest: Path) -> None:
    client.retrieve(DATASET, {
        "variable": VARIABLES,
        "location": {"longitude": float(lon), "latitude": float(lat)},
        "date": [dates],
        "data_format": "csv",
    }).download(str(dest))


def has_land_values(zip_path: Path) -> bool:
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if "temperature" in name:
                df = pd.read_csv(io.BytesIO(zf.read(name)))
                return bool(df["t2m"].notna().any())
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2019-12-31")
    args = ap.parse_args(argv)

    import cdsapi

    raw_dir = REPO_ROOT / data_config()["paths"]["raw"] / "era5_land"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = REPO_ROOT / data_config()["paths"]["manifest"]
    districts = load_districts(Path(latest_download("geoboundaries_lbn_adm2")["path"]))
    client = cdsapi.Client(quiet=True, progress=False)
    probe = raw_dir / "_probe.zip.part"
    chosen = []
    for row in districts.sort_values("caza_code").itertuples():
        done = sorted(raw_dir.glob(f"caza_{row.caza_code}_*_{args.start}_{args.end}.zip"))
        if done:
            lat, lon = (float(x) for x in done[0].stem.split("_")[2:4])
            chosen.append((row.caza_code, row.caza, lat, lon))
            continue
        for lat, lon in candidates(row.geometry):
            retrieve(client, lat, lon, f"{args.start}/{args.start}", probe)
            ok = has_land_values(probe)
            probe.unlink()
            if ok:
                break
        else:
            raise SystemExit(f"No land grid point found for caza {row.caza}")
        dest = raw_dir / f"caza_{row.caza_code}_{lat:.1f}_{lon:.1f}_{args.start}_{args.end}.zip"
        tmp = dest.with_suffix(".zip.part")
        retrieve(client, lat, lon, f"{args.start}/{args.end}", tmp)
        tmp.rename(dest)
        record_in_manifest(manifest, "era5_land", dest,
                           f"cds://{DATASET}?lat={lat:.1f}&lon={lon:.1f}&date={args.start}/{args.end}")
        chosen.append((row.caza_code, row.caza, lat, lon))
        print(f"{row.caza:<16} {lat:.1f}, {lon:.1f}")
    with (raw_dir / "points.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["caza_code", "caza", "lat", "lon"])
        w.writerows(chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
