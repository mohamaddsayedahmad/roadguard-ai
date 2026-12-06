"""Immutable raw downloads with a SHA-256 manifest.

Raw files are written once to ``data/raw/<source>/`` and never modified. Each download
is recorded in ``data/raw/MANIFEST.json`` with its URL, size, checksum and time.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def record_in_manifest(manifest: Path, source: str, path: Path, url: str) -> dict:
    entries = json.loads(manifest.read_text()) if manifest.exists() else []
    entry = {
        "source": source,
        "path": path.as_posix(),
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    entries.append(entry)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(entries, indent=2))
    return entry


def download(url: str, dest: Path, *, headers: dict | None = None, timeout: int = 120) -> Path:
    """Stream ``url`` to ``dest``. Refuses to overwrite: raw data is immutable."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; raw data is immutable. Use a new filename.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers=headers or {}) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    tmp.rename(dest)
    return dest


def latest_download(source: str, manifest: Path | None = None,
                    filename: str | None = None) -> dict:
    """Most recent manifest entry for ``source`` (and ``filename``, for multi-file sources)."""
    from roadguard.config import REPO_ROOT, data_config

    manifest = manifest or REPO_ROOT / data_config()["paths"]["manifest"]
    entries = [e for e in json.loads(manifest.read_text()) if e["source"] == source
               and (filename is None or Path(e["path"]).name == filename)]
    if not entries:
        raise FileNotFoundError(
            f"No {source} download in {manifest}. "
            f"Run: python pipelines/ingest.py --source {source}")
    return entries[-1]
