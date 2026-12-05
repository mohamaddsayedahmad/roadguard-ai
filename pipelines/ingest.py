"""Ingestion CLI.

    python pipelines/ingest.py --list
    python pipelines/ingest.py --source osm_lebanon
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from roadguard.config import REPO_ROOT, data_config
from roadguard.ingestion.download import download, record_in_manifest
from roadguard.ingestion.registry import load_sources

# Sources a plain HTTP GET can fetch. Others need a token, a licence click, or a manual step.
DIRECT = {"osm_lebanon", "locr"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--source")
    args = p.parse_args(argv)
    sources = load_sources()

    if args.list or not args.source:
        for s in sources.values():
            print(f"{s.priority}  {s.key:<26} {s.status:<28} {s.title}")
        return 0

    src = sources[args.source]
    if args.source not in DIRECT:
        print(f"{src.key}: manual or authenticated step needed. See docs/data_inventory.md.")
        return 2
    raw_dir = REPO_ROOT / data_config()["paths"]["raw"] / src.key
    dest = raw_dir / Path(src.url).name
    download(src.url, dest)
    manifest = REPO_ROOT / data_config()["paths"]["manifest"]
    entry = record_in_manifest(manifest, src.key, dest, src.url)
    print(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
