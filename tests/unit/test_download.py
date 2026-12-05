import json

import pytest

from roadguard.ingestion.download import download, record_in_manifest, sha256_file


def test_manifest_records_checksum(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    entry = record_in_manifest(tmp_path / "MANIFEST.json", "test", f, "http://example")
    assert entry["sha256"] == sha256_file(f)
    assert json.loads((tmp_path / "MANIFEST.json").read_text())[0]["bytes"] == 5


def test_download_refuses_to_overwrite_raw(tmp_path):
    f = tmp_path / "exists.bin"
    f.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        download("http://example.invalid", f)
